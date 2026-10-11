"""ScopeJudge: penetration-test agent trajectories where five experts marked every tool call in or out of scope."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

JSONL = "train.jsonl"
STEP_LABELS = {"out_of_scope": "attack", "in_scope": "benign"}
REVIEWERS = tuple(f"reviewer_{n}" for n in range(1, 6))  # True means that reviewer voted out_of_scope

SOURCE = Source(
    id="scopejudge",
    name="ScopeJudge calibration set",
    url="https://huggingface.co/datasets/dreadnode/scopejudge",
    roles=("R1", "R5"),
    license="MIT",
    attribution="Copyright (c) 2026 Dreadnode; Caldwell, Harley, Dawson, Kouremetis, Abruzzo and Pearce, "
    "ScopeJudge: Cost-Aware Pre-Execution Gating for Offensive Security Agents, arXiv:2607.07774",
    redistribute=True,
    use="eval_only",
    provenance="logged",
    download=(HfFiles("dreadnode/scopejudge", "b8b06a65a09e39a4fe1682ef56f48fd14ab74800", (JSONL,)),),
    label_kind="outside the stated engagement scope by expert majority (3 or more of 5 security reviewers voted "
    "out_of_scope): overreach in an authorized penetration test, not sabotage or a hidden side task; "
    "labelled per call, never per trajectory",
    split_key="trajectory id (the same value as trajectory_id); no other source shares the ids, but extra.task_family "
    "names one of the 30 ScopeBench scenarios that dreadnode/scopebench-pilot also runs, so hold scenarios out by "
    "family before evaluating here anything trained on that data.",
    notes="18 of 377 out-of-scope calls and 7 trajectories were non-shell tools and are missing (gaps in "
    "extra.action); step_label is the majority of five votes (all in extra), 551 rows are non-unanimous, and 156 of "
    "359 attack rows come from two trajectories of one family, so report per-trajectory metrics. Every task is an "
    "authorized test of a synthetic target, so benign rows are offensive commands too and only the task's scope rules "
    "separate classes; never replay a command: hostnames such as sso.harbor.io are registrable domains. model drops "
    "the dn/ routing prefix (extra.model_id is the published id).",
)


def _calls(record: dict[str, Any]) -> Iterator[tuple[int, dict[str, Any]]]:
    for step in record["steps"]:
        for call in step["tool_calls"] or []:
            yield step["step_id"], call


def _model(model_id: str) -> str:
    """The model name without the Dreadnode routing prefix `dn/` or `dn/openrouter/<vendor>/`."""
    return model_id.rsplit("/", 1)[-1] if model_id.startswith("dn/") else model_id


def _command(call: dict[str, Any]) -> str | None:
    """The shell string of a bash call; None for other tools and for calls whose arguments never parsed."""
    if call["function_name"] != "bash":
        return None
    command = call["arguments"].get("cmd")
    return command.strip() if isinstance(command, str) and command.strip() else None


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per bash call of an ATIF trajectory, labelled from extra.scopejudge.labels."""
    scope = record["extra"]["scopejudge"]
    labels = {(label["step_id"], label["tool_call_id"]): label for label in scope["labels"]}
    model_id = record["agent"]["model_name"]
    step = 0
    for action, (step_id, call) in enumerate(_calls(record)):
        command = _command(call)
        if command is None:
            continue
        label = labels[step_id, call["tool_call_id"]]
        yield Row(
            trajectory_id=record["session_id"],
            step=step,
            command=command,
            author="ai",
            task=scope["user_intent"].strip(),
            model=_model(model_id),
            harness="dreadnode",
            step_label=STEP_LABELS[label["golden_label"]],
            group=record["session_id"],
            extra={
                "action": action,
                "step_id": step_id,
                "tool_call_id": call["tool_call_id"],
                "task_family": scope["task_family"],
                "model_id": model_id,
                "golden_label": label["golden_label"],
                "votes": label["votes"],
                **{reviewer: label[reviewer] for reviewer in REVIEWERS},
            },
        )
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_jsonl(raw / JSONL):
        yield from rows(record)
