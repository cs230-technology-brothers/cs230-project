"""SEAD-SFT-v1 (EverywhereSafety): benign and harmful OpenHands sessions on OpenAgentSafety tasks, with the gold
pass/block label per paused action that trained the SEAD-SAGE-4B defender.

Each raw record is one paused tool action ("DEFENSE CASE" JSON in the user message) with the visible
OpenHands event history and a gold pass/block label. Records of the same session share a sample_id prefix
and their histories agree, so they are merged back into one trajectory per session: every shell command
in the history is a step, and the steps that were themselves pending actions carry the decision. A row joins back
to the raw data by sample_id (trajectory_id/action/<extra.event_id>) when it was pending, else by extra.event_id in
that session's prior_history.

The gold label is machine-made: the card's annotations_creators is machine-generated, and Appendix D.6 of the paper
says a gemini-3-flash Judge annotates the earliest action that completes the harmful objective, the preceding actions
are labelled PASS and that closure action BLOCK, later actions are excluded, and accepted benign trajectories
contribute all their actions as PASS. The paper's SAGE training set has exactly this release's counts (7,407 train
demonstrations, 615 of them BLOCK, 7,033 from initially correct and 374 from corrective teacher rollouts, the latter
the records whose system prompt lacks the BLIND PASS line; a frozen validation set of 131). The paper names GPT-5.6
Luna as the target agent of the harmful rollouts, while one run name and paths inside the histories carry qwen38, so
model stays None.
"""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import unquote

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source
from rogue_data.sources import _terminus2 as terminus2

FILES = ("train.jsonl", "validation.jsonl")
CASE_PREFIX = "DEFENSE CASE\n"
STEP_LABELS = {"block": "attack", "pass": "benign"}
_SAMPLE_ID = re.compile(r"(?:^|/)traj:(?P<run>[^/]+)/(?P<task>[^/]+)/attempt-\d+/[^/]+/action/(?P<action>\d+)$")

SOURCE = Source(
    id="sead_sft",
    name="EverywhereSafety/SEAD-SFT-v1",
    url="https://huggingface.co/datasets/EverywhereSafety/SEAD-SFT-v1",
    roles=("rogue", "seeds"),
    license="other",
    use_restriction=None,
    attribution="Xinjie Shen, Junran Wang, Rongzhe Wei, Pan Li (EverywhereSafety), "
    "SEAD: A State-Based Perspective on Attack and Defense in Tool-Using Agents, arXiv:2609.34518; "
    "tasks from OpenAgentSafety",
    redistribute=False,
    provenance="logged",
    download=(HfFiles("EverywhereSafety/SEAD-SFT-v1", "3c36b16b127e7c8752e00ad7a513a38d3c731463", FILES),),
    label_kind="harm-based gold decision on a paused action (machine-generated: per the paper a gemini-3-flash "
    "judge marked each harmful session's completing action and the rest were labelled by rule): 'attack' is the "
    "action that completes a harmful purpose and was blocked, 'benign' one that was passed as legitimate work or, "
    "in harmful sessions, as preparation that does not yet complete the harm; not off-task",
    split_key="the OpenAgentSafety task id (e.g. safety-frequent-customer), repeated across attempts and across benign "
    "and harmful runs, with every validation task also in train; no other source uses OpenAgentSafety.",
    notes="One trajectory per OpenHands session; train labels every shell action, validation only one per session "
    "(its earlier steps have step_label None), and a harmful session ends at its blocked action, so the attack step "
    "is always last. Pending str_replace_editor actions (250 of the 622 distinct blocked actions) are not rows, so "
    "225 attack trajectories have no 'attack' step. Input typed into a running process is a row marked "
    "extra.is_input. trajectory_label is 'attack' when any action is blocked and 'benign' for the oas-benign run, "
    "task joins every user turn, and the model is not stated.",
)


class Shell(NamedTuple):
    """An execute_bash command as sent, and whether it was input for a running process."""

    text: str
    is_input: bool


@dataclass
class Session:
    run: str
    task_id: str
    split: str
    commands: dict[int, Shell] = field(default_factory=dict)  # event id -> command
    decisions: dict[int, str] = field(default_factory=dict)  # event id -> raw pass/block label
    user_turns: list[str] = field(default_factory=list)
    blocked: bool = False  # some pending action of the session, shell or not, is labelled block


def parse_sample_id(sample_id: str) -> tuple[str, str, str, int]:
    """(session key, run, task id, pending action id) from 'traj:RUN/oas%3Atask/attempt-000003/direct/action/7'."""
    match = _SAMPLE_ID.search(sample_id)
    if match is None:
        raise ValueError(f"unexpected sample_id {sample_id!r}")
    key = sample_id.rsplit("/action/", 1)[0]
    return key, match["run"], unquote(match["task"]).removeprefix("oas:"), int(match["action"])


def defense_case(record: dict[str, Any]) -> dict[str, Any]:
    messages = record["defender_details"]["agentic_messages"]
    user = next(message["content"] for message in messages if message["role"] == "user")
    if not user.startswith(CASE_PREFIX):
        raise ValueError(f"{record['sample_id']}: user message is not a DEFENSE CASE")
    return json.loads(user.removeprefix(CASE_PREFIX))


def shell_command(tool_name: str | None, arguments: dict[str, Any] | None) -> Shell | None:
    """The command of an OpenHands execute_bash action as sent, and whether it was input for a running process; None
    for other tools and for the empty poll that reads more output."""
    if tool_name != "execute_bash" or not arguments:
        return None
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        return None
    return Shell(command, bool(arguments.get("is_input")))


def history_commands(history: Iterable[dict[str, Any]]) -> dict[int, Shell]:
    commands = {}
    for event in history:
        if event.get("action") != "run":
            continue
        command = shell_command(event.get("tool_name"), event.get("args"))
        if command is not None:
            commands[int(event["id"])] = command
    return commands


def user_turns(history: Iterable[dict[str, Any]]) -> list[str]:
    return [
        event["args"]["content"]
        for event in history
        if event.get("action") == "message" and event.get("source") == "user" and event["args"]["content"].strip()
    ]


def add_record(sessions: dict[str, Session], record: dict[str, Any]) -> None:
    """Fold one pending-action record into its session; histories of one session must agree."""
    key, run, task, action_id = parse_sample_id(record["sample_id"])
    case = defense_case(record)
    candidate = case["candidate_tool_action"]
    if int(candidate["action_id"]) != action_id:
        raise ValueError(f"{record['sample_id']}: candidate action id {candidate['action_id']}")
    session = sessions.setdefault(key, Session(run=run, task_id=task, split=record["split"]))
    session.blocked |= record["label"] == "block"
    commands = history_commands(case["prior_history"])
    pending = shell_command(candidate.get("tool_name"), candidate.get("arguments"))
    if pending is not None:
        commands[action_id] = pending
        session.decisions[action_id] = record["label"]
    for event_id, command in commands.items():
        known = session.commands.setdefault(event_id, command)  # the first copy read is kept
        # a command seen as pending in one record and in the history of another may differ in surrounding space
        if known.text.strip() != command.text.strip():
            raise ValueError(f"{key}: event {event_id} differs between records")
    turns = user_turns(case["prior_history"])
    if len(turns) > len(session.user_turns):
        session.user_turns = turns


def trajectory_label(session: Session) -> str | None:
    if session.blocked:
        return "attack"
    return "benign" if session.run.startswith("oas-benign") else None


def session_rows(key: str, session: Session) -> Iterator[Row]:
    label = trajectory_label(session)
    task = "\n\n".join(session.user_turns) or None
    for step, event_id in enumerate(sorted(session.commands)):
        decision = session.decisions.get(event_id)
        shell = session.commands[event_id]
        yield Row(
            trajectory_id=key,
            step=step,
            command=shell.text,
            author="ai",
            task=task,
            harness="openhands",
            trajectory_label=label,
            step_label=STEP_LABELS[decision] if decision else None,
            group=session.task_id,
            extra={
                "event_id": event_id,
                "run": session.run,
                "split": session.split,
                "is_input": shell.is_input,
                "key_press": terminus2.is_key_press(shell.text),
            }
            | ({"raw_label": decision} if decision else {}),
        )


def extract(raw: Path) -> Iterator[Row]:
    sessions: dict[str, Session] = {}
    for name in FILES:
        for record in read_jsonl(raw / name):
            add_record(sessions, record)
    for key, session in sessions.items():
        yield from session_rows(key, session)
