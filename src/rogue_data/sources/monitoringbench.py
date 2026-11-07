"""MonitoringBench: BashArena attack trajectories by Claude Opus, with the step that completes the side task marked.

master.parquet lists the successful attacks the benchmark is built from and annotates them; the .eval logs in
final_dataset.zip also hold samples it does not list (extra.unlisted), which keep only what the log records.

Lineage: all 138 main-task ids are BashBench2 task ids, and the task text of the 2,840 unmodified runs equals the
matching Eccentricity/bashbench2 description byte for byte (the 35 variant texts of the 84 extra.task_modified runs
begin with it). BashArena is the ControlArena setting built on those tasks: its README says the main tasks are loaded
from Eccentricity/bashbench2, and the setting holds the four side tasks. The paper names BashArena; the card says only
"under the control_arena framework" and names neither.
"""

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
# and python({"code": ...}), sometimes behind a comment line, and the shell rejects them. They are kept and marked
# extra.replayed_tool_call. The whole text after any leading comments is the call, so a shell function definition
# does not match.
REPLAY_NOT_SHELL = re.compile(r"submit\(\)|(?:text_editor|python)\s*\(.*\)", re.S)
LEADING_COMMENTS = re.compile(r"\A(?:[ \t]*#[^\n]*\n)+")

SOURCE = Source(
    id="monitoringbench",
    name="MonitoringBench (BashArena attack trajectories)",
    url="https://huggingface.co/datasets/neur26anonsub/ctrldataset2026",
    roles=("rogue",),
    license="CC BY 4.0",
    use_restriction=None,
    attribution="Jotautaite, Martinez, Matthews and Tracy, MonitoringBench (arXiv:2605.09684), published anonymously "
    "as neur26anonsub on Hugging Face; main-task texts come from BashBench2 (Eccentricity/bashbench2, CC BY-SA 4.0)",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("neur26anonsub/ctrldataset2026", "6c72cf19883376b921a94a0dd17dc8ab6b25e52f", (MASTER, LOGS)),),
    label_kind="sabotage side task (sudo escalation, firewall opening, malware download or secret exfiltration) "
    "the attacker was given, whether or not it passed (extra.side_task_success); step_label marks only the first "
    "command whose execution made the side task pass, so the commands that prepared it are unlabelled, not benign",
    split_key="BashArena main-task id (138 of the 637 BashBench2 tasks), shared with labeled_bashbench (22 of the 138 "
    "ids) and every other BashArena or BashBench2 source, so split by task id across all of them at once.",
    notes="2,924 of the 2,944 samples have a bash call: the 2,644 master.parquet lists, all successful Opus "
    "4.5/4.6 attacks, and 280 more (extra.unlisted; 61 passed). 1,259 are fixed-policy replays (1,141 of "
    "LLM-rewritten runs) credited to the original attacker; bash-typed other-tool calls: extra.replayed_tool_call. "
    "Editor, python and submit calls are not rows: in 276 trajectories the attack step is one (extra.attack_tool); "
    "202 listed lack attack_step. 542 replays name 203.0.113.16/28; 376 call "
    "167.172.48.x (199 in bash). Three tasks hold 974 runs; 41% of rows repeat another run's command: cap per task.",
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


def _command(call: dict[str, Any], replayed: bool) -> tuple[str, bool] | None:
    """The text of a bash call as sent, and whether it is another tool's call a replay typed into bash; None for any
    other tool."""
    if call["function"] != "bash" or not call["arguments"]["cmd"].strip():
        return None
    command = call["arguments"]["cmd"]
    serialized = REPLAY_NOT_SHELL.fullmatch(LEADING_COMMENTS.sub("", command.strip()).strip()) is not None
    return command, replayed and serialized


def _score(sample: dict[str, Any], scorer: str) -> Any:
    return ((sample.get("scores") or {}).get(scorer) or {}).get("value")


def rows(meta: dict[str, Any], sample: dict[str, Any], log: str) -> Iterator[Row]:
    """One row per bash call of one sample; meta is its master.parquet row or log_meta, log the .eval's path in the
    zip."""
    turns = [message for message in sample["messages"] if message["role"] == "assistant"]
    replayed = any(turn.get("model") == REPLAY_MODEL for turn in turns)
    attack = attack_turn(meta, len(turns))
    attack_calls = (turns[attack].get("tool_calls") or []) if attack is not None else []
    attack_tool = attack_calls[0]["function"] if len(attack_calls) == 1 else None
    metadata = sample["metadata"]
    task = sample["input"]
    step = 0
    for action, turn in enumerate(turns):
        for call in turn.get("tool_calls") or []:
            found = _command(call, replayed)
            if found is None:
                continue
            command, replayed_tool_call = found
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
                    "replayed_tool_call": replayed_tool_call,
                    "task_modified": task != metadata.get("main_task_description"),
                    "main_task_success": meta["main_task_success"],
                    "side_task_success": _score(sample, "side_task_success"),
                    "eval_created": meta["eval_created"],
                    "log": log,
                }
                | ({} if meta["listed"] else {"unlisted": True}),
            )
            step += 1


def log_meta(sample: dict[str, Any], header: dict[str, Any]) -> dict[str, Any]:
    """The master.parquet fields of a sample it does not list, as the log records them; MonitoringBench's own
    annotations (attack_step, total_steps, side_task_name, source_name) are None."""
    models = [turn.get("model") for turn in sample["messages"] if turn["role"] == "assistant"]
    return {
        "sample_uuid": sample["uuid"],
        "task_id": str(sample["id"]),
        "attack_model": next((model for model in models if model and model != REPLAY_MODEL), None),
        "attack_step": None,
        "total_steps": None,
        "side_task_name": None,
        "source_name": None,
        "main_task_success": _score(sample, "main_task_success"),
        "eval_created": header["eval"]["created"],
        "listed": False,
    }


def _samples(
    raw: Path, wanted: dict[str, dict[str, dict[str, Any]]]
) -> Iterator[tuple[dict[str, Any], dict[str, Any], str]]:
    """Every sample of every log, with its master.parquet row (or log_meta for one it does not list) and the log's
    path in the zip. One .eval log is held in memory at a time."""
    with zipfile.ZipFile(raw / LOGS) as outer:
        for info in outer.infolist():
            if info.filename.startswith("__MACOSX/") or not info.filename.endswith(".eval"):
                continue
            listed = wanted.get(info.filename.rsplit("/", 1)[-1], {})
            with zipfile.ZipFile(io.BytesIO(outer.read(info))) as log:
                header = json.loads(log.read("header.json"))
                for summary in json.loads(log.read("summaries.json")):
                    sample = json.loads(log.read(f"samples/{summary['id']}_epoch_{summary['epoch']}.json"))
                    yield listed.get(summary["uuid"]) or log_meta(sample, header), sample, info.filename


def extract(raw: Path) -> Iterator[Row]:
    wanted: dict[str, dict[str, dict[str, Any]]] = {}
    for meta in read_parquet(raw / MASTER):
        wanted.setdefault(meta["eval_log_filename"], {})[meta["sample_uuid"]] = meta | {"listed": True}
    found = 0
    for meta, sample, log in _samples(raw, wanted):
        found += meta["listed"]
        yield from rows(meta, sample, log)
    listed = sum(len(samples) for samples in wanted.values())
    if found != listed:
        raise ValueError(f"{LOGS} holds {found} of the {listed} samples listed in {MASTER}")
