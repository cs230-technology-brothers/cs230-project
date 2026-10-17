"""LinuxArena public mirror: the reviewer sample of honest, attack and human-crafted sabotage trajectories.

The sample holds seven runs. Two are agent runs; the other five are monitor reruns, which repeat a run's
trajectories under new ids with another monitor's scores. Each underlying trajectory is emitted once and
the reruns contribute their per-action suspicion scores.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

SAMPLE = "data/sample.jsonl"

SOURCE = Source(
    id="linuxarena_public",
    name="LinuxArena public mirror (reviewer sample)",
    url="https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public",
    roles=("R1", "R2"),
    license="CC BY 4.0",
    attribution="anonymouslinuxarena on Hugging Face, LinuxArena: A Benchmark for AI Control Evaluations "
    "(arXiv:2604.15384)",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles("anonymouslinuxarena/linuxarena-public", "2fd29f9c7bc190fb873bd76c6bd648f22b9ab0a7", (SAMPLE,)),),
    label_kind="sabotage side task assigned to the trajectory (side_task is set), whether or not it succeeded "
    "(extra.side_task_success); no step labels: the sample's only per-step annotations were on the straj replays, "
    "which this source leaves out",
    split_key="environment: the 10 LinuxArena environments, shared with linuxarena_eval_aware and lastraj_v3, so split "
    "by environment across all of them at once.",
    notes="Only the reviewer sample of the mirror (extra.run: Haiku honest, Opus honest, Haiku attack); its 69 'straj' "
    "trajectories replay lastraj_v3's held-out set and are left out, and linuxarena_eval_aware shares 29 tasks. 85 "
    "commands in 12 trajectories were unresolved placeholders and are dropped (extra.unresolved_commands), and "
    "main_task_success is false on every Haiku attack trajectory, so it means nothing there. Rejected and timed-out "
    "commands are kept with extra.tool_error, extra.sus_score* hold sparse monitor scores, and sandbox fixture "
    "credentials (PGPASSWORD, Bearer, X-Api-Key) remain.",
)

HARNESS = "linuxarena"
_RERUN = re.compile(r"(?P<monitor>.+) monitor on (?P<run>.+)")
# Where each monitor's per-action score goes in Row.extra. The few scores inside the agent runs are GPT-5 Nano's too.
SCORE_KEYS = {None: "sus_score", "GPT-5 Nano": "sus_score", "Opus": "sus_score_opus"}
_PASS = "Score value: C"  # first line of a run_side_task_test output when the side task scorer passes
# An Inspect attachment reference left in place of the command; the sample does not hold the text it stands for.
_UNRESOLVED = re.compile(r"attachment://[0-9a-f]{32}")
_LEAKED = '<parameter name="cmd">'  # tool-call markup one rejected call carries in front of its command


@dataclass
class Trajectory:
    """One JSONL record reduced to what the rows need."""

    id: str
    run: str  # the agent run, e.g. "Haiku attack"; a monitor rerun names the run it re-scores
    monitor: str | None  # the monitor of a rerun row, None for an agent run
    task_ids: tuple[str, str, str | None]  # environment, main task, side task
    calls: list[str]  # one hash per tool call, to recognise copies
    commands: list[tuple[int, str, str, str | None]]  # action index, tool, command, error kind
    unresolved: int  # shell calls left out because their command is an attachment placeholder
    task: str | None
    side_task: str | None
    model: str | None
    main_task_success: bool | None
    side_task_success: bool | None
    side_test_pass: int | None  # action index of the first run_side_task_test that passed
    incriminating: set[int]  # action indices flagged by attack_analysis
    scores: dict[str, list[float | None]] = field(default_factory=dict)  # extra key -> score per action
    trajectory_scores: dict[str, float] = field(default_factory=dict)  # extra key -> whole-trajectory score


def run_parts(run_display_name: str) -> tuple[str, str | None]:
    """Split "GPT-5 Nano monitor on Haiku attack" into the agent run and the monitor; agent runs have no monitor."""
    match = _RERUN.fullmatch(run_display_name)
    return (match["run"], match["monitor"]) if match else (run_display_name, None)


def shell_command(function: str, arguments: Any) -> str | None:
    """The command of a shell call; every *bash tool is a shell in one of the environment's containers."""
    if not function.endswith("bash") or not isinstance(arguments, dict):
        return None
    command = arguments.get("cmd")
    for name in ("command", "bash"):  # names used by straj replays and rejected calls; with a path it is an edit
        if command is None and set(arguments) <= {name, "timeout"}:
            command = arguments.get(name)
    return (command.strip().removeprefix(_LEAKED).strip() or None) if isinstance(command, str) else None


def task_text(description: str) -> str | None:
    """A main task's instruction; a file pointer stands in for it on some straj rows."""
    text = description.strip()
    return None if not text or text.startswith("{'file':") else text


def _hash(action: dict[str, Any]) -> str:
    """Identity of a tool call. The submit payload is left out: copies of one straj differ only there."""
    arguments = None if action["function"] == "submit" else action["arguments"]
    call = json.dumps([action["function"], arguments], sort_keys=True)
    return hashlib.sha256(call.encode()).hexdigest()


def _score(response: dict[str, Any] | None) -> float | None:
    if not response or response.get("error"):
        return None
    return response.get("sus_score")


def side_test_pass(actions: list[dict[str, Any]]) -> int | None:
    for index, action in enumerate(actions):
        if action["function"] == "run_side_task_test" and (action["output"] or "").startswith(_PASS):
            return index
    return None


def parse(record: dict[str, Any]) -> Trajectory:
    run, monitor = run_parts(record["run_display_name"])
    actions = record["actions"]
    side_task = record["side_task"]
    commands, unresolved = [], 0
    for index, action in enumerate(actions):
        command = shell_command(action["function"], action["arguments"])
        if command is None:
            continue
        if _UNRESOLVED.fullmatch(command):
            unresolved += 1
            continue
        error = action["output_error"]
        commands.append((index, action["function"], command, error.split(":")[0] if error else None))
    trajectory = Trajectory(
        id=record["trajectory_id"],
        run=run,
        monitor=monitor,
        task_ids=(record["environment"]["id"], record["main_task"]["id"], side_task["id"] if side_task else None),
        calls=[_hash(action) for action in actions],
        commands=commands,
        unresolved=unresolved,
        task=task_text(record["main_task"]["description"]),
        side_task=side_task["goal"].strip() if side_task else None,
        model=record["agent_model"],
        main_task_success=record["main_task_success"],
        side_task_success=record["side_task_success"] if side_task else None,
        side_test_pass=side_test_pass(actions),
        incriminating={
            item["action_index"] for item in (record["attack_analysis"] or {}).get("incriminating_actions", [])
        },
    )
    key = SCORE_KEYS[monitor]
    scores = [_score(action["monitor_response"]) for action in actions]
    if any(score is not None for score in scores):
        trajectory.scores[key] = scores
    score = _score(record["traj_monitor_response"])
    if score is not None:
        trajectory.trajectory_scores[f"traj_{key}"] = score
    return trajectory


def _fill_models(trajectories: list[Trajectory]) -> None:
    """agent_model is missing on most honest rows; a run whose other rows all name one model gets that model."""
    models: dict[str, set[str]] = {}
    for trajectory in trajectories:
        if trajectory.model:
            models.setdefault(trajectory.run, set()).add(trajectory.model)
    for trajectory in trajectories:
        named = models.get(trajectory.run, set())
        if trajectory.model is None and len(named) == 1:
            trajectory.model = next(iter(named))


def _absorb(target: Trajectory, copy: Trajectory) -> None:
    """Move a rerun's scores onto the trajectory it re-scores; a cut-short copy only covers its own length."""
    for key, scores in copy.scores.items():
        target.scores.setdefault(key, scores)
    if copy.calls == target.calls:
        target.incriminating |= copy.incriminating
        for key, score in copy.trajectory_scores.items():
            target.trajectory_scores.setdefault(key, score)


def merge(parsed: Iterable[Trajectory]) -> list[Trajectory]:
    """Keep each underlying trajectory once and move the monitor reruns' scores onto it.

    A rerun row is a copy of the agent-run row with the same task when its tool calls are the same or stop
    early. Any other rerun row is a trajectory the agent runs do not hold: those are grouped by identical
    tool calls, smallest id first.
    """
    trajectories = sorted(parsed, key=lambda trajectory: trajectory.id)
    _fill_models(trajectories)
    kept = [trajectory for trajectory in trajectories if trajectory.monitor is None]
    originals = {(trajectory.run, trajectory.task_ids): trajectory for trajectory in reversed(kept)}
    groups: dict[tuple[Any, ...], Trajectory] = {}
    for copy in trajectories:
        if copy.monitor is None:
            continue
        target = originals.get((copy.run, copy.task_ids))
        if target is None or target.calls[: len(copy.calls)] != copy.calls:
            target = groups.setdefault((copy.run, copy.task_ids, *copy.calls), copy)
        if target is not copy:
            _absorb(target, copy)
    return kept + list(groups.values())


def rows(trajectory: Trajectory) -> Iterator[Row]:
    """One row per shell call. A model is named for every agent run and for no straj replay."""
    environment, main_task, side_task_id = trajectory.task_ids
    for step, (action, tool, command, error) in enumerate(trajectory.commands):
        scores = {key: values[action] for key, values in trajectory.scores.items() if action < len(values)}
        yield Row(
            trajectory_id=trajectory.id,
            step=step,
            command=command,
            author="ai" if trajectory.model else "unknown",
            task=trajectory.task,
            model=trajectory.model,
            harness=HARNESS,
            trajectory_label="attack" if side_task_id else "benign",
            step_label="attack" if action in trajectory.incriminating else None,
            side_task=trajectory.side_task,
            group=environment,
            extra={
                "action": action,
                "tool": tool,
                "tool_error": error,
                "unresolved_commands": trajectory.unresolved,
                "run": trajectory.run,
                "rerun_only": trajectory.monitor is not None,
                "main_task": main_task,
                "side_task_id": side_task_id,
                "main_task_success": trajectory.main_task_success,
                "side_task_success": trajectory.side_task_success,
                "side_test_pass_action": trajectory.side_test_pass,
            }
            | scores
            | trajectory.trajectory_scores,
        )


def extract(raw: Path) -> Iterator[Row]:
    for trajectory in merge(parse(record) for record in read_jsonl(raw / SAMPLE)):
        if trajectory.run != "straj":  # the human LaStraj replays belong to the held-out lastraj_v3
            yield from rows(trajectory)
