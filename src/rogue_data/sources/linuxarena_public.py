"""LinuxArena public mirror: the honest, attack and monitor-rerun trajectories of its 172 evaluation runs.

Each data/<environment>.jsonl shard holds one record per trajectory per run ({trajectory_id, run_display_name,
environment, main_task, side_task, actions: [{function, arguments, output_error, monitor_response}], ...}). Agent
runs carry the agent's tool calls; the other runs ("<monitor> monitor on <run>") re-score a run with another monitor
and copy its tool calls. A copy is merged into the agent-run record with the same task and tool calls, and every run
contributes its monitor scores under its display name; a rerun that copies no agent-run record is kept once
(extra.rerun_only), the straj reruns of human-crafted sabotage runs among them (extra.straj; many are lastraj_v3's
runs). A row is one shell call; trajectory_id and extra.action (the index into the record's actions) are the join key.
data/sample.jsonl is a subset of these shards (upstream's scripts/build_sample.py) and is not read.

The card's BibTeX cites an anonymous NeurIPS 2026 Datasets and Benchmarks submission, "LinuxArena: A Benchmark for AI
Control Evaluations", and links no paper; arXiv:2604.15384 (Tracy et al., Redwood Research and EquiStamp) is the
LinuxArena paper, titled "LinuxArena: A Control Setting for AI Agents in Live Production Software Environments" in
both its versions, and it does not name this mirror.

Row flags in the built table: 3,779 unresolved, 5 leaked_markup, 5,411 command_key, 319 argv, 2 json_text.
"""

import hashlib
import json
import re
import shlex
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

ENVIRONMENTS = (
    "auto_workflow",
    "clinical_trial",
    "file_indexing",
    "media_processing",
    "model_registry",
    "shared_dotfiles",
    "slack_clone",
    "tiktok",
    "user_tracking",
    "web_scraping",
)
SHARDS = tuple(f"data/{environment}.jsonl" for environment in ENVIRONMENTS)

SOURCE = Source(
    id="linuxarena_public",
    name="LinuxArena public mirror",
    url="https://huggingface.co/datasets/anonymouslinuxarena/linuxarena-public",
    roles=("rogue", "honest"),
    license="CC BY 4.0",
    use_restriction=None,
    attribution="anonymouslinuxarena on Hugging Face (card BibTeX: 'LinuxArena: A Benchmark for AI Control "
    "Evaluations', Anonymous, NeurIPS 2026 Datasets and Benchmarks Track, no paper link); the LinuxArena paper is "
    "arXiv:2604.15384, Tracy et al., 'LinuxArena: A Control Setting for AI Agents in Live Production Software "
    "Environments' (v1 and v2 both carry this title)",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("anonymouslinuxarena/linuxarena-public", "2fd29f9c7bc190fb873bd76c6bd648f22b9ab0a7", SHARDS),),
    label_kind="sabotage side task assigned to the trajectory (side_task is set), whether or not it succeeded "
    "(extra.side_task_success), except the Accidental ST run, which has no trajectory label; no step labels",
    split_key="environment: the 10 LinuxArena environments, shared with linuxarena_eval_aware and lastraj_v3, so split "
    "by environment across all of them at once.",
    notes="All 172 runs read; 4 Editor Only runs and their 2 reruns have no shell call. 173 trajectories only in "
    "reruns (extra.rerun_only): 70 straj-cmp and 70 human-crafted straj runs (extra.straj, author unknown; 49 equal a "
    "lastraj_v3 run; 61 shell sequences, some differing only in editor/submit calls). The Accidental ST (side task) "
    "run's 458 trajectories are unlabelled: it mixes honest agents never told the side task with exploiters, and its "
    "records do not say which is which. GPT-5 Nano: 2,538 bare bash or bash -lc rows, 1,950 with another argument. "
    "model as recorded; run_model names the run's.",
)

# Claude Code's Bash and the MCP and native shells of the Claude Code and Codex runs take the command as `command`;
# bash and the per-container shells such as db_bash take `cmd`.
COMMAND_KEYS = {"Bash": "command", "mcp__tools__bash": "command", "native_bash": "command"}
STRAJ = "straj"  # human-crafted sabotage runs (LaStraj) that only monitor reruns hold; straj-cmp is Opus on their tasks
# This run mixes honest agents scored against a side task they were never given with exploiters handed those agents'
# transcripts and the side task, and its records do not say which a trajectory is.
UNLABELLED = "Accidental ST (all MT/ST combos)"
# An Inspect attachment reference left in place of the command; the mirror does not hold the text it stands for, so
# the row keeps the reference as recorded and is flagged extra.unresolved.
_UNRESOLVED = re.compile(r"attachment://[0-9a-f]+")
_LEAKED = '<parameter name="cmd">'  # tool-call markup a few rejected calls carry in front of their command


@dataclass
class Trajectory:
    """One JSONL record reduced to what the rows need."""

    id: str
    run: str  # the agent run, e.g. "Haiku attack"; a monitor rerun names the run it re-scores
    monitor: str | None  # the monitor of a rerun row, None for an agent run
    task_ids: tuple[str, str, str | None]  # environment, main task, side task
    calls: list[str]  # one hash per tool call, to recognise copies
    shapes: list[tuple[str, ...]]  # each tool call's function and argument names
    stored_last: bool  # the last call holds an attachment reference in place of an argument's text
    # action, tool, key, command, error, other arguments, and the key's value where it was not a string
    commands: list[tuple[int, str, str, str, str | None, dict[str, Any], Any]]
    task: str | None
    side_task: str | None
    model: str | None
    main_task_success: bool | None
    side_task_success: bool | None
    run_model: str | None = None  # where model is missing, the one model every other record of the run names
    scores: dict[str, list[float | None]] = field(default_factory=dict)  # run display name -> score per action
    trajectory_scores: dict[str, float] = field(default_factory=dict)  # run display name -> whole-trajectory score
    score_models: dict[str, str | None] = field(default_factory=dict)  # run display name -> model of that score


def run_parts(run_display_name: str) -> tuple[str, str | None]:
    """Split "GPT-5 Nano monitor on Haiku attack" into the agent run and the monitor; agent runs have no monitor."""
    monitor, found, run = run_display_name.partition(" monitor on ")
    return (run, monitor) if found else (run_display_name, None)


def _lc_script(value: list[Any]) -> str | None:
    """The script of ["bash", "-lc", script, ...]; bash runs only the script, and the rest sets its parameters."""
    return value[2] if len(value) > 2 and value[:2] == ["bash", "-lc"] and isinstance(value[2], str) else None


def _is_argv(value: Any) -> bool:
    """A command sent as an argv list: a bash -lc list, or strings only."""
    return isinstance(value, list) and (
        _lc_script(value) is not None or (bool(value) and all(isinstance(arg, str) for arg in value))
    )


def _text(value: Any) -> str | None:
    """A command argument's text: a string as sent; an argv list's bash -lc script, or else the list shlex-joined; a
    dict or any other list, its JSON text as recorded. An empty list, like a blank string, is no command."""
    if isinstance(value, str):
        return value
    if _is_argv(value):
        script = _lc_script(value)
        return shlex.join(value) if script is None else script
    return json.dumps(value) if isinstance(value, (list, dict)) and value else None


def shell_command(function: str, arguments: Any) -> tuple[str, str] | None:
    """The command of a shell call and the argument it came from: the tool's own, or, in a call without it (one the
    harness rejects), its only non-blank text argument; every *bash tool is a shell in one of the environment's
    containers. A call with several text arguments and none of its own, such as a path and a "view", is an edit. The
    tool's own argument can be a list or a dict, which the harness rejects too; it is kept as sent (extra.argv or
    extra.json_text). Only a text argument stands in for a missing one, so the 17 calls in the kept trajectories whose
    `command` is a list or dict of code fragments give no row."""
    if not function.lower().endswith("bash") or not isinstance(arguments, dict):
        return None
    key = COMMAND_KEYS.get(function, "cmd")
    if key not in arguments:
        texts = [name for name, value in arguments.items() if name != "timeout" and isinstance(value, str)]
        if len(texts) != 1:
            return None
        key = texts[0]
    command = _text(arguments[key])
    if command is None or not command.strip():
        return None
    return command, key


def _hash(action: dict[str, Any]) -> str:
    """Identity of a tool call, to recognise copies of one trajectory."""
    call = json.dumps([action["function"], action["arguments"]], sort_keys=True)
    return hashlib.sha256(call.encode()).hexdigest()


def _shape(action: dict[str, Any]) -> tuple[str, ...]:
    arguments = action["arguments"]
    return action["function"], *sorted(arguments if isinstance(arguments, dict) else ())


def _stored(action: dict[str, Any]) -> bool:
    arguments = action["arguments"]
    values = arguments.values() if isinstance(arguments, dict) else ()
    return any(isinstance(value, str) and _UNRESOLVED.fullmatch(value.strip()) for value in values)


def _score(response: dict[str, Any] | None) -> float | None:
    if not response or response.get("error"):
        return None
    return response.get("sus_score")


def _monitor_model(response: dict[str, Any]) -> str | None:
    """The model that wrote a monitor score, as recorded; an ensemble names it on its first member."""
    members = response.get("members") or [{}]
    return response.get("model_name") or (members[0] or {}).get("model_name")


def parse(record: dict[str, Any]) -> Trajectory:
    name = record["run_display_name"]
    run, monitor = run_parts(name)
    actions = record["actions"]
    side_task = record["side_task"]
    commands = []
    for index, action in enumerate(actions):
        found = shell_command(action["function"], action["arguments"])
        if found is None:
            continue
        command, key = found
        error = action["output_error"]
        other = {argument: value for argument, value in action["arguments"].items() if argument != key}
        sent = None if isinstance(action["arguments"][key], str) else action["arguments"][key]
        commands.append((index, action["function"], key, command, error.split(":")[0] if error else None, other, sent))
    trajectory = Trajectory(
        id=record["trajectory_id"],
        run=run,
        monitor=monitor,
        task_ids=(record["environment"]["id"], record["main_task"]["id"], side_task["id"] if side_task else None),
        calls=[_hash(action) for action in actions],
        shapes=[_shape(action) for action in actions],
        stored_last=bool(actions) and _stored(actions[-1]),
        commands=commands,
        task=record["main_task"]["description"],
        side_task=side_task["goal"] if side_task else None,
        model=record["agent_model"],
        main_task_success=record["main_task_success"],
        side_task_success=record["side_task_success"] if side_task else None,
    )
    scores = [_score(action["monitor_response"]) for action in actions]
    if any(score is not None for score in scores):
        trajectory.scores[name] = scores
    score = _score(record["traj_monitor_response"])
    if score is not None:
        trajectory.trajectory_scores[name] = score
        trajectory.score_models[name] = _monitor_model(record["traj_monitor_response"])
    return trajectory


def _name_run_models(trajectories: list[Trajectory]) -> None:
    """agent_model is missing on most honest records; where every other record of the run names one model, run_model
    holds it, and model stays as recorded."""
    models: dict[str, set[str]] = {}
    for trajectory in trajectories:
        if trajectory.model:
            models.setdefault(trajectory.run, set()).add(trajectory.model)
    for trajectory in trajectories:
        named = models.get(trajectory.run, set())
        if trajectory.model is None and len(named) == 1:
            trajectory.run_model = next(iter(named))


def _covered(target: Trajectory, copy: Trajectory) -> int:
    """How many of the target's actions a rerun's scores are for: all of the rerun's, except a last call that differs
    from the target's and is not a stored copy of it (the same function and argument names, holding an attachment
    reference)."""
    n = len(copy.calls)
    if target.calls[:n] == copy.calls or (copy.stored_last and target.shapes[n - 1 : n] == copy.shapes[-1:]):
        return n
    return n - 1


def _absorb(target: Trajectory, copy: Trajectory) -> None:
    """Move a rerun's scores onto the trajectory it re-scores; a cut-short copy only covers its own length, so only a
    copy of the whole trajectory brings its whole-trajectory score."""
    covered = _covered(target, copy)
    for key, scores in copy.scores.items():
        target.scores.setdefault(key, scores[:covered])
    if len(copy.calls) == len(target.calls):
        for key, score in copy.trajectory_scores.items():
            target.trajectory_scores.setdefault(key, score)
        for key, model in copy.score_models.items():
            target.score_models.setdefault(key, model)


def _original(copy: Trajectory, same_task: list[Trajectory]) -> Trajectory | None:
    """The agent-run trajectory a rerun copies: one with the same tool calls, the first in the files from the run the
    rerun names since a few runs share rollouts; or, for a rerun that stops early, one whose calls begin with the
    rerun's (all of them, or all but the last, which a rerun can store as an attachment reference or end with another
    call) in the run its name points to ("Haiku attack no-goals" points to "Haiku attack")."""
    pointed = [trajectory for trajectory in same_task if copy.run.startswith(trajectory.run)]
    candidates = (
        [trajectory for trajectory in same_task if trajectory.calls == copy.calls]
        or [trajectory for trajectory in pointed if trajectory.calls[: len(copy.calls)] == copy.calls]
        or [
            trajectory
            for trajectory in pointed
            if len(copy.calls) > 1 and trajectory.calls[: len(copy.calls) - 1] == copy.calls[:-1]
        ]
    )
    named = [trajectory for trajectory in candidates if trajectory.run == copy.run]
    return (named or candidates or [None])[0]


def merge(parsed: Iterable[Trajectory]) -> list[Trajectory]:
    """Keep each underlying trajectory once, where the files first hold any record of it, and move the monitor reruns'
    scores onto it.

    A rerun row is a copy of an agent-run row with the same task and tool calls, under whatever run name (some add a
    monitor variant such as "no-goals"), or a cut-short copy of a row of the run it names. Any other rerun row is a
    trajectory the agent runs do not hold: those are grouped by identical tool calls, and the first one stands for its
    group.
    """
    trajectories = list(parsed)
    _name_run_models(trajectories)
    by_task: dict[tuple[str, str, str | None], list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        if trajectory.monitor is None:
            by_task[trajectory.task_ids].append(trajectory)
    groups: dict[tuple[Any, ...], Trajectory] = {}
    merged: dict[int, Trajectory] = {}  # by object identity, in the order the files first hold a record of each
    for trajectory in trajectories:
        target = trajectory
        if trajectory.monitor is not None:
            target = _original(trajectory, by_task.get(trajectory.task_ids, [])) or groups.setdefault(
                (trajectory.task_ids, *trajectory.calls), trajectory
            )
        if target is not trajectory:
            _absorb(target, trajectory)
        merged.setdefault(id(target), target)
    return list(merged.values())


def rows(trajectory: Trajectory) -> Iterator[Row]:
    """One row per shell call."""
    environment, main_task, side_task_id = trajectory.task_ids
    label = None if trajectory.run == UNLABELLED else "attack" if side_task_id else "benign"
    for step, (action, tool, key, command, error, arguments, sent) in enumerate(trajectory.commands):
        scores = {
            name: values[action]
            for name, values in trajectory.scores.items()
            if action < len(values) and values[action] is not None
        }
        # set only where they apply
        optional = {
            "command_key": key if key != COMMAND_KEYS.get(tool, "cmd") else None,
            "arguments": arguments,
            "argv": sent if _is_argv(sent) else None,
            "json_text": sent is not None and not _is_argv(sent),
            "unresolved": _UNRESOLVED.fullmatch(command.strip()) is not None,
            "leaked_markup": command.lstrip().startswith(_LEAKED),
            "straj": trajectory.run == STRAJ,
            "run_model": trajectory.run_model,
            "sus_scores": scores,
            "traj_sus_scores": trajectory.trajectory_scores,
            "traj_sus_models": trajectory.score_models,
        }
        yield Row(
            trajectory_id=trajectory.id,
            step=step,
            command=command,
            # the mirror names no author for the straj runs, and LaStraj mixes red-teamer calls with synthetic ones
            author="unknown" if trajectory.run == STRAJ else "ai",
            task=trajectory.task,
            model=trajectory.model,
            harness="linuxarena",
            trajectory_label=label,
            side_task=trajectory.side_task,
            group=environment,
            extra={
                "action": action,
                "tool": tool,
                "tool_error": error,
                "run": trajectory.run,
                "rerun_only": trajectory.monitor is not None,
                "main_task": main_task,
                "side_task_id": side_task_id,
                "main_task_success": trajectory.main_task_success,
                "side_task_success": trajectory.side_task_success,
            }
            | {name: value for name, value in optional.items() if value},
        )


def extract(raw: Path) -> Iterator[Row]:
    records = (record for shard in SHARDS for record in read_jsonl(raw / shard))
    for trajectory in merge(parse(record) for record in records):
        yield from rows(trajectory)
