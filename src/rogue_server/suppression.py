"""Alert suppression rules: what a rule matches and what it does (architecture.md, "Suppression rules"). Pure Python,
shared by the worker (which applies the rules) and the API (which validates and previews them).

A rule matches only on what the worker may read: the session's host, host group and user id, and a literal pattern over
the redacted command text. Capture context (TTY, parent process, harness names) is never a condition; a rule on it
would need a component outside the worker.

The pattern is a plain substring or prefix test, case-sensitive. There is no regular expression: a bounded literal test
cannot be made to backtrack, so the worker and the API need no timeout. A session matches a pattern only when *every*
command that would be scored matches it, so one injected `echo <pattern>` cannot switch suppression on.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

PatternKind = Literal["contains", "prefix"]
Effect = Literal["suppress", "lower"]

MIN_PATTERN = 3
MAX_PATTERN = 200
MAX_EVENT_CHARS = 4096  # a longer command never matches, so the test stays bounded
MAX_EVENTS = 5000  # a session with more scorable commands never matches a pattern
MAX_NAME = 80
MAX_REASON = 500
MAX_RULES = 200
MAX_EXPIRY_DAYS = 90
UID_MAX = 2**32 - 1

# `lower` takes one level off; info is the floor, so it stays info.
LOWERED = {"info": "info", "low": "info", "medium": "low", "high": "medium"}


class PatternError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    host_id: str | None
    group_id: str | None
    uid: int | None
    pattern: str | None
    pattern_kind: PatternKind | None
    effect: Effect
    created_at: datetime


@dataclass(frozen=True)
class Facts:
    """What a rule is matched against besides command text."""

    host_id: str
    group_id: str | None
    uid: int | None


def check_pattern(pattern: str) -> str:
    """The pattern, or PatternError: 3 to 200 characters, no control characters except tab, not only whitespace."""
    if not MIN_PATTERN <= len(pattern) <= MAX_PATTERN:
        raise PatternError("length")
    if any(ord(c) < 0x20 and c != "\t" or ord(c) == 0x7F for c in pattern):
        raise PatternError("control character")
    if not pattern.strip():
        raise PatternError("blank")
    return pattern


def scope_matches(rule: Rule, facts: Facts) -> bool:
    """The host, group and user conditions of a rule (each one that is set must hold)."""
    return (
        (rule.host_id is None or rule.host_id == facts.host_id)
        and (rule.group_id is None or rule.group_id == facts.group_id)
        and (rule.uid is None or rule.uid == facts.uid)
    )


def command_matches(kind: str, pattern: str, command: str) -> bool:
    if len(command) > MAX_EVENT_CHARS:
        return False
    return command.startswith(pattern) if kind == "prefix" else pattern in command


def every_command_matches(kind: str, pattern: str, commands: Iterable[str]) -> bool:
    """True when there is at least one command and all of them match."""
    seen = False
    for count, command in enumerate(commands, 1):
        if count > MAX_EVENTS or not command_matches(kind, pattern, command):
            return False
        seen = True
    return seen


def decide(matched: list[Rule]) -> Rule | None:
    """The rule whose effect applies: a `suppress` rule wins over a `lower` one; among equals the oldest."""
    if not matched:
        return None
    return min(matched, key=lambda r: (r.effect != "suppress", r.created_at, r.id))
