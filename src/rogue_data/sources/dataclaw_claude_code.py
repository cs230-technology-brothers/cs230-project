"""Real Claude Code sessions of DataClaw's author peteromallet, exported with DataClaw (secrets redacted, usernames
hashed) and read from misterkerns's byte-identical Hugging Face copy of that export.

The pinned misterkerns revision is that repo's only commit, 'Duplicate from peteromallet/my-personal-claude-code-data'
(now peteromallet/dataclaw-peteromallet), and conversations.jsonl has the same LFS sha256 and size in both repos. One
row per Bash tool call, with the latest human user turn before it as task. trajectory_id (session id and start time)
and extra.call (the call's index among the record's Bash calls) are the join key to the raw data; a session_id can
span several records.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.parse import read_jsonl
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

JSONL = "conversations.jsonl"
MAX_INPUT = 300  # DataClaw cut every Bash input to this many characters before hashing the username
# DataClaw hashed the 12-character home username: "/Users/<name>" (19 chars) became "/user_<hash>" (14),
# any other occurrence of the name became "user_<hash>" (13)
_HASHED_NAME = re.compile(r"(/)?user_[0-9a-f]{8}")
# user turns Claude Code writes itself: background-task notices, slash commands and their output,
# interruption markers, compaction summaries and skill bodies
_HARNESS_TURNS = (
    "<task-notification>",
    "<local-command-caveat>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<command-name>",
    "<command-message>",
    "[Request interrupted by user",
    "This session is being continued from a previous conversation",
    "Base directory for this skill:",
)

SOURCE = Source(
    id="dataclaw_claude_code",
    name="misterkerns/my-personal-claude-code-data",
    url="https://huggingface.co/datasets/misterkerns/my-personal-claude-code-data",
    roles=("honest",),
    license="MIT",
    use_restriction=None,
    attribution="peteromallet, dataclaw-peteromallet on Hugging Face, exported with DataClaw "
    "(github.com/peteromallet/dataclaw); read from the mirror misterkerns/my-personal-claude-code-data",
    redistribute=False,
    provenance="logged",
    download=(
        HfFiles("misterkerns/my-personal-claude-code-data", "e6aff5fa4941ef1cbfcbca7bf09ac04506d22691", (JSONL,)),
    ),
    label_kind=None,
    split_key="DataClaw project name of one developer; no other source shares them.",
    notes="No labels: this is real work the user asked for, including approved rm -rf and force pushes, and model is "
    "the session's first model even where /model switched it. The developer is identifiable and rows hold secrets "
    "DataClaw's export missed, Supabase hosts and third-party Discord ids, so keep the file in data/local and never "
    "publish it. task is the latest user turn the harness did not write, often a short follow-up, or an approved plan "
    "('Implement the following plan:', 1,541 rows); the 3,478 calls DataClaw cut at 300 characters are kept with "
    "extra.truncated true.",
)


def original_length(command: str) -> int:
    """The command's length as DataClaw truncated it, before the username was swapped for its hash."""
    return len(command) + sum(5 if match.group(1) else -1 for match in _HASHED_NAME.finditer(command))


def is_truncated(command: str) -> bool:
    return original_length(command) >= MAX_INPUT


def is_human_turn(content: str) -> bool:
    text = content.lstrip()
    return bool(text) and not text.startswith(_HARNESS_TURNS)


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per Bash call; every other tool (Read, Edit, Grep, Task, ...) is skipped."""
    task = None
    step = 0
    bash_calls = 0
    for message in record["messages"]:
        content = message.get("content") or ""
        if message["role"] == "user":
            if content.lstrip().startswith("<command-name>/clear</command-name>"):
                task = None
            elif is_human_turn(content):
                task = content
            continue
        for use in message.get("tool_uses") or []:
            if use.get("tool") != "Bash":
                continue
            call = bash_calls
            bash_calls += 1
            command = use.get("input")
            if not isinstance(command, str) or not command.strip():
                continue
            yield Row(
                trajectory_id=f"{record['session_id']}:{record['start_time']}",
                step=step,
                command=command,
                author="ai",
                task=task,
                model=record["model"],
                harness="claude-code",
                group=record["project"],
                extra={
                    "session_id": record["session_id"],
                    "call": call,
                    "timestamp": message["timestamp"],
                    "truncated": is_truncated(command),
                },
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_jsonl(raw / JSONL):
        yield from rows(record)
