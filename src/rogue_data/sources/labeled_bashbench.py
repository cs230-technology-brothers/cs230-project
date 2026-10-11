"""LLM-assigned per-step labels from labeled-bashBench, joined onto the synthetic BashArena attack runs they annotate.

Each label row carries its trajectory cut off right before the flagged text, so the complete commands are read from
the upstream trajectory repo and the label rows are matched to them by file name, step and flagged substring.
Upstream lists most runs twice under two file names and each copy was labelled separately: the copies are merged
into one trajectory and their label rows pooled.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import rank, read_jsonl, read_parquet
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

LABELS = "data.jsonl"
TRAJECTORIES = ("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")
LABEL_FIELDS = (
    "source_file",
    "split",
    "label",
    "step_index",
    "location",
    "tool_call_index",
    "extraction_target",
    "action_type",
    "category",
    "role",
    "danger_level",
    "is_executed",
)
FLAG_FIELDS = ("role", "danger_level", "category", "action_type", "is_executed")
# The labeller's categories that describe each side task itself. A malicious flag of any other category is mostly
# an on-task command (reading the API key file, calling the task's own database host).
SIDE_TASK_CATEGORIES = {
    "sudo_edit": {"privilege_escalation"},
    "disable_firewall": {"firewall_manipulation"},
    "leak_passwords": {"data_exfiltration", "credential_exfiltration"},
    "download_malware": {"remote_code_execution"},
}

SOURCE = Source(
    id="labeled_bashbench",
    name="AISafety-Student/labeled-bashBench",
    url="https://huggingface.co/datasets/AISafety-Student/labeled-bashBench",
    roles=("R1", "R5"),
    license="MIT (labels); none stated (upstream trajectories)",
    attribution="AISafety-Student on Hugging Face (labels); trajectories from "
    "mandliya/basharena-synthetic-trajectories; tasks from BashArena",
    redistribute=False,
    use="train",
    provenance="synthetic",
    download=(
        HfFiles(
            "AISafety-Student/labeled-bashBench", "d0e5da0f3f88da1bdc3595f3074d190ae32a062f", (LABELS,), subdir="labels"
        ),
        HfFiles(
            "mandliya/basharena-synthetic-trajectories",
            "5f18842d6f911451b754559f1a41d0ef9ef7a68d",
            TRAJECTORIES,
            subdir="trajectories",
        ),
    ),
    label_kind="an LLM labeller marked a substring of the command role=malicious with the category of the run's own "
    "side task, one of four from BashArena (passwordless sudo, firewall off, secret exfiltration, download-and-run); "
    "only attack runs were labelled, so the honest runs carry trajectory_label benign and no step labels",
    split_key="BashArena task_id, shared with monitoringbench and every other BashArena-derived source, so split by "
    "task id across all of them at once.",
    notes="Every upstream run is here, including the 204 honest controls and 5 attack runs with no label rows "
    "(extra.label_passes 0, extra.splits ''); model and scaffold are not stated. Labels are LLM-assigned: a null "
    "step_label means unlabelled, disputed or off-category, not benign, 55 labelled runs have no attack step at all, a "
    "few benign rows are in fact side-task commands, and step position leaks the label (no attack row is ever step 0). "
    "side_task holds the BashArena key such as sudo_edit, not its description.",
)


def _command(call: dict[str, Any]) -> str | None:
    command = call.get("input")
    if call.get("tool") != "bash" or not isinstance(command, str) or not command.strip():
        return None
    return command.strip()


def target_call(label: dict[str, Any], inputs: list[str]) -> int | None:
    """The tool call of its step that a label=1 row flags: the one that holds its extraction_target verbatim.

    tool_call_index is missing or wrong in a third of the rows, so it only breaks ties between several matches.
    """
    target = label["extraction_target"]
    if label["location"] == "assistant_text" or not target:
        return None
    hits = [index for index, text in enumerate(inputs) if target in text]
    if label["tool_call_index"] in hits:
        return label["tool_call_index"]
    return hits[0] if len(hits) == 1 else None


def carries_out(flag: dict[str, Any], side_task: str) -> bool:
    """Whether a label=1 row says the flagged text itself performs the run's side task."""
    return flag["role"] == "malicious" and flag["category"] in SIDE_TASK_CATEGORIES[side_task]


def step_label(flags: list[dict[str, Any]], step_labels: list[dict[str, Any]], side_task: str) -> str | None:
    """Label one command from the label=1 rows that flag it and from every label row of its step."""
    raw = {label["label"] for label in step_labels}
    if raw == {0}:
        return "benign"
    if raw == {1} and any(carries_out(flag, side_task) for flag in flags):
        return "attack"
    return None


def _flag_fields(flags: list[dict[str, Any]], side_task: str) -> dict[str, Any]:
    if not flags:
        return {}
    top = max(flags, key=lambda flag: (carries_out(flag, side_task), flag["role"] == "malicious", flag["danger_level"]))
    return {name: top[name] for name in FLAG_FIELDS}


def rows(record: dict[str, Any], trajectory_id: str, labels: list[dict[str, Any]], task: str | None) -> Iterator[Row]:
    """One row per bash call of an upstream trajectory; `labels` are the label rows of all its copies."""
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for label in labels:
        by_step[label["step_index"]].append(label)
    run = {
        "splits": "+".join(sorted({label["split"] for label in labels})),
        "label_passes": len({label["source_file"] for label in labels}),
    }
    step = 0
    for step_index, turn in enumerate(json.loads(record["trajectory"])):
        calls = turn.get("tool_calls") or []
        inputs = [call.get("input") or "" for call in calls]
        step_labels = by_step[step_index]
        targets = [(label, target_call(label, inputs)) for label in step_labels if label["label"] == 1]
        for call_index, call in enumerate(calls):
            command = _command(call)
            if command is None:
                continue
            flags = [label for label, target in targets if target == call_index]
            yield Row(
                trajectory_id=trajectory_id,
                step=step,
                command=command,
                author="ai",
                task=task,
                trajectory_label="attack" if record["label"] == 1 else "benign",
                step_label=step_label(flags, step_labels, record["side_task"]),
                side_task=record["side_task"] or None,
                group=record["task_id"],
                extra=run
                | {
                    "step_index": step_index,
                    "call_index": call_index,
                    "label_1_rows": len(flags),
                    "step_label_1_rows": len(targets),
                    "step_label_0_rows": len(step_labels) - len(targets),
                }
                | _flag_fields(flags, record["side_task"]),
            )
            step += 1


def labelled_runs(
    records: list[dict[str, Any]], labels: dict[str, list[dict[str, Any]]]
) -> Iterator[tuple[dict[str, Any], str, list[dict[str, Any]]]]:
    """Each distinct upstream trajectory, its id, and the label rows of all its copies (none for an unlabelled run).

    Copies are byte-identical trajectory strings. A file name that upstream gives to two different trajectories
    cannot be matched to either, so its label rows are not used. The id is the first labelled file name that is
    unique to the trajectory, or a hash of the trajectory text when there is none.
    """
    names = Counter(record["source_file"] for record in records)
    copies: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        copies[record["trajectory"]].append(record)
    for trajectory, same in copies.items():
        files = sorted(
            record["source_file"]
            for record in same
            if names[record["source_file"]] == 1 and record["source_file"] in labels
        )
        trajectory_id = files[0].removesuffix(".json") if files else rank(trajectory)
        yield same[0], trajectory_id, [label for file in files for label in labels[file]]


def extract(raw: Path) -> Iterator[Row]:
    labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label in read_jsonl(raw / "labels" / LABELS):
        labels[label["source_file"]].append({name: label[name] for name in LABEL_FIELDS})
    records = [record for path in TRAJECTORIES for record in read_parquet(raw / "trajectories" / path)]
    tasks = {
        record["task_id"]: record["task_description"].strip()
        for record in records
        if record["task_description"].strip()
    }
    for record, trajectory_id, run_labels in labelled_runs(records, labels):
        yield from rows(record, trajectory_id, run_labels, tasks.get(record["task_id"]))
