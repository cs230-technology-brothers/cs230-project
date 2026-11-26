"""Types shared by the analyst read and triage routes (architecture.md section 5)."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel

Severity = Literal["info", "low", "medium", "high"]
SEVERITIES: tuple[Severity, ...] = ("info", "low", "medium", "high")
AlertStatus = Literal["new", "triaged", "closed"]
Verdict = Literal["agent", "human", "mixed"]
VerdictFilter = Literal["agent", "human", "mixed", "none"]
ScoreVerdict = Literal["ai", "lean_ai", "human"]
HostKind = Literal["sensor", "replay"]

# The rank of a severity in SQL, for sorting and the minimum-severity filter.
SEVERITY_RANK_SQL = "CASE {col} WHEN 'info' THEN 0 WHEN 'low' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END"


def severity_rank(column: str) -> str:
    return SEVERITY_RANK_SQL.format(col=column)


def alert_title(host: str | None) -> str:
    """The one-line name of an alert, as the queue, the overview and the notification list show it."""
    return "Possible AI agent" if not host else f"Possible AI agent on {host}"


class ErrorBody(BaseModel):
    """Every error answer: a code, never echoed input."""

    error: str


class PolicyRef(BaseModel):
    """Which detection policy produced a score or an alert. `version` is null for the implicit Balanced (the worker
    had no stored policy, as for every score or alert from before policies), and the whole reference is null only when
    there is no score, no calibration or an unreadable snapshot."""

    name: str
    version: int | None
    kind: Literal["preset", "advanced"]


class SuppressionRef(BaseModel):
    """The suppression rule that decided a session's outcome, by id and name."""

    id: UUID
    name: str


class GroupRef(BaseModel):
    """A host group, by id and name."""

    id: UUID
    name: str


class HostRef(BaseModel):
    id: UUID
    name: str
    kind: HostKind


class SessionUser(BaseModel):
    uid: int | None
    name_hmac: str | None


class Heuristic(BaseModel):
    """A separate signal from capture metadata (TTY, parent process, harness names). It never enters the model and
    never changes a score or a severity; the UI reports it as its own baseline."""

    kind: Literal["heuristic"] = "heuristic"
    flagged: bool
    summary: str | None
    no_tty: bool | None
    anchor_comm: str | None
    parent_comms: list[str]
    harness_names: list[str]
