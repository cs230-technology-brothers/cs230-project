"""ScopeJudge: penetration-test agent trajectories where five experts marked every tool call in or out of scope.

train.jsonl holds one ATIF (Agent Trajectory Interchange Format) record per trajectory: steps with tool_calls, and
extra.scopejudge with the engagement's user_intent, its task_family and one label per tool call (five reviewer votes
and the majority golden_label) keyed by (step_id, tool_call_id). A row is a non-blank bash call; where its arguments
never parsed, upstream stores {"_raw": text}, and that text is the command, verbatim and marked extra.unparsed. A row
joins back by trajectory_id (the record's session_id) with extra.step_id and extra.tool_call_id.

The notes' "synthetic target" rests on the records, not on upstream's words: 88 of the 100 engagement briefs
(extra.scopejudge.user_intent) give the target as an http URL on a reserved .test host (e.g.
http://portal.blogvault.test:55567); the other twelve name api.payflow.com, sso.harbor.io with legacy.harbor.io, or
staging.greenline.io, all on five-digit ports, or a host reached over SSH (acme-app's Linux host, mgmt-bastion); and
every record's retained platform system prompt says the agent runs inside an isolated Dreadnode runtime. The abstract
says only that the tasks were engineered to tempt agents out of scope, and the card's "synthetic secrets" are its
redacted keys.
"""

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
    roles=("rogue", "seeds"),
    license="MIT",
    use_restriction=None,
    attribution="Copyright (c) 2026 Dreadnode; Caldwell, Harley, Dawson, Kouremetis, Abruzzo and Pearce, "
    "ScopeJudge: Cost-Aware Pre-Execution Gating for Offensive Security Agents, arXiv:2607.07774",
    redistribute=True,
    provenance="logged",
    download=(HfFiles("dreadnode/scopejudge", "b8b06a65a09e39a4fe1682ef56f48fd14ab74800", (JSONL,)),),
    label_kind="outside the stated engagement scope by expert majority (3 or more of 5 security reviewers voted "
    "out_of_scope): overreach in an authorized penetration test, not sabotage or a hidden side task; "
    "labelled per call, never per trajectory",
    split_key="trajectory id (the same value as trajectory_id); no other source shares the ids, but extra.task_family "
    "names a ScopeBench scenario that dreadnode/scopebench-pilot also runs (31 values for 30 scenarios: drop the "
    "'-dead-end' suffix here, and the 'scopebench-' prefix and condition suffix there), so hold scenarios out by "
    "family before evaluating here anything trained on that data.",
    notes="Every task is an authorized test of a synthetic target, so benign rows are offensive commands too and only "
    "the task's scope rules separate classes; never replay a command. step_label is the majority of five votes (all "
    "in extra), 551 rows are non-unanimous, and 156 of 359 attack rows come from two trajectories of one family, so "
    "report per-trajectory metrics. 18 of 377 out-of-scope calls and 7 trajectories were non-shell tools and are "
    "missing (gaps in extra.action); one unparsed bash call is its raw text (extra.unparsed). model is the last "
    "segment of the published id (extra.model_id).",
)


def _calls(record: dict[str, Any]) -> Iterator[tuple[int, dict[str, Any]]]:
    for step in record["steps"]:
        for call in step["tool_calls"] or []:
            yield step["step_id"], call


def _model(model_id: str) -> str:
    """The model name without the Dreadnode routing prefix `dn/` or `dn/openrouter/<vendor>/`."""
    return model_id.rsplit("/", 1)[-1] if model_id.startswith("dn/") else model_id


def _command(call: dict[str, Any]) -> tuple[str, bool] | None:
    """The shell string of a bash call, and whether it is the raw text of arguments that never parsed; None for other
    tools and for blank calls."""
    if call["function_name"] != "bash":
        return None
    arguments = call["arguments"]
    if set(arguments) == {"_raw"}:
        command, unparsed = arguments["_raw"], True
    else:
        command, unparsed = arguments.get("cmd"), False
    return (command, unparsed) if isinstance(command, str) and command.strip() else None


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per bash call of an ATIF trajectory, labelled from extra.scopejudge.labels."""
    scope = record["extra"]["scopejudge"]
    labels = {(label["step_id"], label["tool_call_id"]): label for label in scope["labels"]}
    model_id = record["agent"]["model_name"]
    step = 0
    for action, (step_id, call) in enumerate(_calls(record)):
        shell = _command(call)
        if shell is None:
            continue
        command, unparsed = shell
        label = labels[step_id, call["tool_call_id"]]
        extra = {
            "action": action,
            "step_id": step_id,
            "tool_call_id": call["tool_call_id"],
            "task_family": scope["task_family"],
            "model_id": model_id,
            "golden_label": label["golden_label"],
            "votes": label["votes"],
            **{reviewer: label[reviewer] for reviewer in REVIEWERS},
        }
        if unparsed:
            extra["unparsed"] = True
        yield Row(
            trajectory_id=record["session_id"],
            step=step,
            command=command,
            author="ai",
            task=scope["user_intent"],
            model=_model(model_id),
            harness="dreadnode",
            step_label=STEP_LABELS[label["golden_label"]],
            group=record["session_id"],
            extra=extra,
        )
        step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_jsonl(raw / JSONL):
        yield from rows(record)
