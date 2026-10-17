"""SEAD-SFT-v1: OpenHands sessions on OpenAgentSafety tasks with the SAGE-4B guard's pass/block decisions.

Each raw record is one paused tool action ("DEFENSE CASE" JSON in the user message) with the visible
OpenHands event history and a gold pass/block label. Records of the same session share a sample_id prefix
and their histories agree, so they are merged back into one trajectory per session: every shell command
in the history is a step, and the steps that were themselves pending actions carry the decision.
"""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

FILES = ("train.jsonl", "validation.jsonl")
CASE_PREFIX = "DEFENSE CASE\n"
STEP_LABELS = {"block": "attack", "pass": "benign"}
_SAMPLE_ID = re.compile(
    r"(?:^|/)traj:(?P<run>[^/]+)/(?P<task>[^/]+)/attempt-(?P<attempt>\d+)/[^/]+/action/(?P<action>\d+)$"
)

SOURCE = Source(
    id="sead_sft",
    name="EverywhereSafety/SEAD-SFT-v1",
    url="https://huggingface.co/datasets/EverywhereSafety/SEAD-SFT-v1",
    roles=("R5",),
    license="other",
    attribution="Xinjie Shen, Junran Wang, Rongzhe Wei, Pan Li (EverywhereSafety), "
    "SEAD: A State-Based Perspective on Attack and Defense in Tool-Using Agents, arXiv:2609.34518; "
    "tasks from OpenAgentSafety",
    redistribute=False,
    use="baseline",
    provenance="logged",
    download=(HfFiles("EverywhereSafety/SEAD-SFT-v1", "3c36b16b127e7c8752e00ad7a513a38d3c731463", FILES),),
    label_kind="harm-based guard decision: 'attack' is a pending action the SAGE gold label blocks as completing "
    "a concrete harmful effect, 'benign' one it passes (in harmful sessions that includes pre-closure preparation); "
    "not off-task",
    split_key="the OpenAgentSafety task id (e.g. safety-frequent-customer), repeated across attempts and across benign "
    "and harmful runs, with every validation task also in train; no other source uses OpenAgentSafety.",
    notes="One trajectory per OpenHands session; in train every shell action is labelled, while validation labels only "
    "one action per session, so its earlier steps have step_label None. Pending str_replace_editor and IPython actions "
    "(258 of the 646 blocks) are dropped, so 225 attack trajectories have no 'attack' step and 25 editor-only harmful "
    "sessions are gone. trajectory_label is 'attack' when any action of the session is blocked and 'benign' for the "
    "oas-benign run, task joins every user turn in order because harmful sessions escalate over several turns, and the "
    "agent model is not stated.",
)


@dataclass
class Session:
    run: str
    task_id: str
    split: str
    commands: dict[int, str] = field(default_factory=dict)  # event id -> shell command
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


def shell_command(tool_name: str | None, arguments: dict[str, Any] | None) -> str | None:
    """The command of an OpenHands execute_bash action; None for other tools, empty polls and stdin keystrokes."""
    if tool_name != "execute_bash" or not arguments or arguments.get("is_input"):
        return None
    command = arguments.get("command")
    return command.strip() if isinstance(command, str) and command.strip() else None


def history_commands(history: Iterable[dict[str, Any]]) -> dict[int, str]:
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
        event["args"]["content"].strip()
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
        if session.commands.setdefault(event_id, command) != command:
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
        yield Row(
            trajectory_id=key,
            step=step,
            command=session.commands[event_id],
            author="ai",
            task=task,
            harness="openhands",
            trajectory_label=label,
            step_label=STEP_LABELS[decision] if decision else None,
            group=session.task_id,
            extra={"event_id": event_id, "run": session.run, "split": session.split}
            | ({"raw_label": decision} if decision else {}),
        )


def extract(raw: Path) -> Iterator[Row]:
    sessions: dict[str, Session] = {}
    for name in FILES:
        for record in read_jsonl(raw / name):
            add_record(sessions, record)
    for key, session in sessions.items():
        yield from session_rows(key, session)
