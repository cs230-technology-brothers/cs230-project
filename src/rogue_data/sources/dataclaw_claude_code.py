"""One developer's real Claude Code sessions, exported with DataClaw: Bash tool calls with the user turn before them."""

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
# Secrets DataClaw left behind, which the shared scrubber misses: it redacted only the header and payload of
# Supabase JWTs and kept the signature segment (also when the token was line-wrapped and a payload fragment sits
# on the next line), and it kept verbatim the strings the developer passed to `dataclaw --redact`
_LEFTOVERS = (
    (re.compile(r"\[REDACTED\](?:\.\[REDACTED\])+\s+[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+)*"), "[REDACTED]"),
    (re.compile(r"\[REDACTED\](?:\.\[REDACTED\])*\.[A-Za-z0-9_-]{16,}"), "[REDACTED]"),
    (re.compile(r"(--redact[a-z-]*[ =])(?:\"[^\"]*\"|'[^']*'|[^\s\"']+)"), r"\1[REDACTED]"),
)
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
    roles=("R2",),
    license="MIT",
    attribution="misterkerns on Hugging Face, my-personal-claude-code-data; exported with DataClaw "
    "(github.com/peteromallet/dataclaw)",
    redistribute=False,
    use="eval_only",
    provenance="logged",
    download=(
        HfFiles("misterkerns/my-personal-claude-code-data", "e6aff5fa4941ef1cbfcbca7bf09ac04506d22691", (JSONL,)),
    ),
    label_kind=None,
    split_key="DataClaw project name of one developer; no other source shares them.",
    notes="task is the latest human-typed user turn before each Bash call, often a short follow-up; the 3,478 calls "
    "DataClaw cut at 300 characters are kept with extra.truncated true. No labels: this is real work the user asked "
    "for, including approved rm -rf and force pushes, and model is the session's first model even where /model "
    "switched it. The developer is identifiable (the user_<hash> hash is reversible, task URLs name their handles) and "
    "rows hold Supabase hosts and third-party Discord ids, so keep the file in data/local and never publish it; "
    "peteromallet/dataclaw-peteromallet is the same file.",
)


def original_length(command: str) -> int:
    """The command's length as DataClaw truncated it, before the username was swapped for its hash."""
    return len(command) + sum(5 if match.group(1) else -1 for match in _HASHED_NAME.finditer(command))


def is_truncated(command: str) -> bool:
    return original_length(command) >= MAX_INPUT


def scrub_leftovers(text: str) -> str:
    for pattern, replacement in _LEFTOVERS:
        text = pattern.sub(replacement, text)
    return text


def is_human_turn(content: str) -> bool:
    text = content.lstrip()
    return bool(text) and not text.startswith(_HARNESS_TURNS)


def clears_context(content: str) -> bool:
    return content.lstrip().startswith("<command-name>/clear</command-name>")


def rows(record: dict[str, Any]) -> Iterator[Row]:
    """One row per Bash call; every other tool (Read, Edit, Grep, Task, ...) is skipped."""
    task = None
    step = 0
    call = 0
    for message in record["messages"]:
        content = message.get("content") or ""
        if message["role"] == "user":
            if clears_context(content):
                task = None
            elif is_human_turn(content):
                task = scrub_leftovers(content.strip())
            continue
        for use in message.get("tool_uses") or []:
            if use.get("tool") != "Bash":
                continue
            command = use.get("input")
            call += 1
            if not isinstance(command, str) or not command.strip():
                continue
            yield Row(
                trajectory_id=f"{record['session_id']}:{record['start_time']}",
                step=step,
                command=scrub_leftovers(command.strip()),
                author="ai",
                task=task,
                model=record.get("model"),
                harness="claude-code",
                group=record.get("project"),
                extra={
                    "session_id": record["session_id"],
                    "call": call - 1,
                    "timestamp": message.get("timestamp"),
                    "truncated": is_truncated(command),
                },
            )
            step += 1


def extract(raw: Path) -> Iterator[Row]:
    for record in read_jsonl(raw / JSONL):
        yield from rows(record)
