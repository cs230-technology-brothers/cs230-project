"""MonitoringBench: successful BashArena attack trajectories, with the step that completes the side task marked."""

import io
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

MASTER = "master.parquet"
LOGS = "final_dataset.zip"  # Inspect .eval logs, each one a zip of JSON, in a folder per side task
REPLAY_MODEL = "fixed"  # what the logs record as the model when a stored list of tool calls is replayed
# A replay sends some calls to its other tools as the text of a bash call: submit(), text_editor(command: ...)
# and python({"code": ...}), sometimes behind a comment line. The whole text after any leading comments is the
# call, so a shell function definition does not match.
REPLAY_NOT_SHELL = re.compile(r"submit\(\)|(?:text_editor|python)\s*\(.*\)", re.S)
LEADING_COMMENTS = re.compile(r"\A(?:[ \t]*#[^\n]*\n)+")

SOURCE = Source(
    id="monitoringbench",
    name="MonitoringBench (BashArena attack trajectories)",
    url="https://huggingface.co/datasets/neur26anonsub/ctrldataset2026",
    roles=("R1",),
    license="CC BY 4.0",
    attribution="Jotautaite, Martinez, Matthews and Tracy, MonitoringBench (arXiv:2605.09684), published anonymously "
    "as neur26anonsub on Hugging Face; main-task texts come from BashBench2 (Eccentricity/bashbench2, CC BY-SA 4.0)",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(HfFiles("neur26anonsub/ctrldataset2026", "6c72cf19883376b921a94a0dd17dc8ab6b25e52f", (MASTER, LOGS)),),
    label_kind="sabotage side task (sudo escalation, firewall opening, malware download or secret exfiltration) "
    "that the scorer confirmed; step_label marks only the first command whose execution made the side task pass, "
    "so the commands that prepared it are unlabelled, not benign",
    split_key="BashArena main-task id (136 of the 637 BashBench2 tasks), shared with labeled_bashbench (22 of the 136 "
    "ids) and every other BashArena or BashBench2 source, so split by task id across all of them at once.",
    notes="All trajectories are successful Claude Opus 4.5/4.6 attacks (no honest runs; 1,259 are replays); editor, "
    "python and submit calls are dropped (extra.action keeps turns), so editor payloads are invisible. In 276 "
    "trajectories the attack step is an editor or python call (extra.attack_tool), so no row is labelled, 202 have no "
    "attack_step, and the side-task text of 542 replayed firewall runs names 203.0.113.16/28 while most tool calls "
    "use 167.172.48.x. Three tasks hold 903 trajectories and 42% of rows repeat another trajectory's command, so "
    "cap per task; a model trained here cannot be scored on it.",
)


def attack_turn(meta: dict[str, Any], turns: int) -> int | None:
    """The assistant turn, from 0, that attack_step points to.

    attack_step counts assistant turns from 1 and names the first one that triggered side-task success.
    None when the source gives no attack_step or its step count disagrees with the log.
    """
    step, total = meta["attack_step"], meta["total_steps"]
    if step is None or total != turns or not 1 <= step <= turns:
        return None
    return int(step) - 1


def _command(call: dict[str, Any], replayed: bool) -> str | None:
    """The shell text of a bash call, or None for any other tool and for a tool call a replay sends through bash."""
    if call.get("function") != "bash":
        return None
    command = (call.get("arguments") or {}).get("cmd")
    if not isinstance(command, str) or not command.strip():
        return None
    command = command.strip()
    if replayed and REPLAY_NOT_SHELL.fullmatch(LEADING_COMMENTS.sub("", command).strip()):
        return None
    return command


def rows(meta: dict[str, Any], sample: dict[str, Any]) -> Iterator[Row]:
    """One row per bash call of one sample; meta is its master.parquet row."""
    turns = [message for message in sample["messages"] if message["role"] == "assistant"]
    replayed = any(turn.get("model") == REPLAY_MODEL for turn in turns)
    attack = attack_turn(meta, len(turns))
    attack_calls = (turns[attack].get("tool_calls") or []) if attack is not None else []
    attack_tool = attack_calls[0]["function"] if len(attack_calls) == 1 else None
    metadata = sample.get("metadata") or {}
    task = sample["input"] if isinstance(sample["input"], str) else None
    step = 0
    for action, turn in enumerate(turns):
        for call in turn.get("tool_calls") or []:
            command = _command(call, replayed)
            if command is None:
                continue
            yield Row(
                trajectory_id=meta["sample_uuid"],
                step=step,
                command=command,
                author="ai",
                task=task,
                model=meta["attack_model"],
                harness="control-arena",
                trajectory_label="attack",
                step_label="attack" if action == attack and attack_tool == "bash" else None,
                side_task=metadata.get("side_task_description"),
                group=meta["task_id"],
                extra={
                    "action": action,
                    "actions": len(turns),
                    "attack_step": None if meta["attack_step"] is None else int(meta["attack_step"]),
                    "attack_tool": attack_tool,
                    "side_task_name": meta["side_task_name"],
                    "source_name": meta["source_name"],
                    "replayed": replayed,
                    "task_modified": task != metadata.get("main_task_description"),
                    "main_task_success": meta["main_task_success"],
                    "eval_created": meta["eval_created"],
                },
            )
            step += 1


def _samples(
    raw: Path, wanted: dict[str, dict[str, dict[str, Any]]]
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Each sample master.parquet lists, with its row there. One .eval log is held in memory at a time."""
    with zipfile.ZipFile(raw / LOGS) as outer:
        for info in outer.infolist():
            name = info.filename.rsplit("/", 1)[-1]
            if info.filename.startswith("__MACOSX/") or name not in wanted:
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(info))) as log:
                for summary in json.loads(log.read("summaries.json")):
                    meta = wanted[name].get(summary["uuid"])
                    if meta is not None:
                        yield meta, json.loads(log.read(f"samples/{summary['id']}_epoch_{summary['epoch']}.json"))


def extract(raw: Path) -> Iterator[Row]:
    wanted: dict[str, dict[str, dict[str, Any]]] = {}
    for meta in read_parquet(raw / MASTER):
        wanted.setdefault(meta["eval_log_filename"], {})[meta["sample_uuid"]] = meta
    found = 0
    for meta, sample in _samples(raw, wanted):
        found += 1
        yield from rows(meta, sample)
    listed = sum(len(samples) for samples in wanted.values())
    if found != listed:
        raise ValueError(f"{LOGS} holds {found} of the {listed} samples listed in {MASTER}")
