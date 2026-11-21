"""Suppression rule schemas (architecture.md, "Suppression rules").

A rule is conditions (host, host group, user id, a literal pattern over the redacted command text), all of which must
hold, plus an effect and a mandatory expiry. Conditions are fixed once created; change them by deleting the rule and
creating another, so the audit trail always says what a rule matched.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from rogue_server import suppression
from rogue_server.suppression import Effect, PatternKind

Name = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=suppression.MAX_NAME)]
Reason = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1, max_length=suppression.MAX_REASON)]
Uid = Annotated[StrictInt, Field(ge=0, le=suppression.UID_MAX)]
Days = Annotated[StrictInt, Field(ge=1, le=30)]


def _printable(value: str) -> str:
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise ValueError("control character")
    return value


def _pattern(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return suppression.check_pattern(value)
    except suppression.PatternError as exc:
        raise ValueError(str(exc)) from None


def _expiry(value: datetime) -> datetime:
    """A timezone-aware time in the future, at most `MAX_EXPIRY_DAYS` ahead (UTC)."""
    if value.tzinfo is None:
        raise ValueError("timezone required")
    try:
        value = value.astimezone(UTC)
    except OverflowError:  # no UTC representation: a 422, not a 500
        raise ValueError("out of range") from None
    now = datetime.now(UTC)
    if value <= now:
        raise ValueError("in the past")
    if value > now + timedelta(days=suppression.MAX_EXPIRY_DAYS):
        raise ValueError("too far ahead")
    return value


class Strict(BaseModel):
    """Unknown fields are refused. Ids and times are parsed from JSON strings, so those fields are not strict."""

    model_config = ConfigDict(extra="forbid")


class Conditions(Strict):
    """Every condition that is set must hold (AND). `pattern` is a literal, case-sensitive text, not a regular
    expression, and the session matches only when *every* command that would be scored matches it."""

    host_id: UUID | None = None
    group_id: UUID | None = None
    uid: Uid | None = None
    pattern: StrictStr | None = None
    pattern_kind: PatternKind | None = None

    _pattern_ok = field_validator("pattern")(_pattern)

    @model_validator(mode="after")
    def coherent(self) -> "Conditions":
        if self.pattern is not None and self.pattern_kind is None:
            self.pattern_kind = "contains"
        if self.pattern is None and self.pattern_kind is not None:
            raise ValueError("pattern_kind without pattern")
        if self.host_id is None and self.group_id is None and self.uid is None and self.pattern is None:
            raise ValueError("at least one condition")
        return self

    @property
    def pattern_without_scope(self) -> bool:
        """A pattern alone would let an agent that knows it append the pattern to every command."""
        return self.pattern is not None and self.host_id is None and self.group_id is None and self.uid is None


class CreateRule(Conditions):
    name: Name
    effect: Effect
    reason: Reason
    expires_at: datetime
    enabled: StrictBool = True

    _name_ok = field_validator("name", "reason")(_printable)
    _expiry_ok = field_validator("expires_at")(_expiry)


class UpdateRule(Strict):
    """Only the fields sent change; at least one. Conditions cannot change."""

    name: Name | None = None
    effect: Effect | None = None
    reason: Reason | None = None
    expires_at: datetime | None = None
    enabled: StrictBool | None = None

    @field_validator("name", "reason")
    @classmethod
    def printable(cls, value: str | None) -> str | None:
        return None if value is None else _printable(value)

    @field_validator("expires_at")
    @classmethod
    def expiry(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _expiry(value)

    @model_validator(mode="after")
    def something(self) -> "UpdateRule":
        if not self.model_fields_set:
            raise ValueError("nothing to change")
        if any(getattr(self, f) is None for f in self.model_fields_set):
            raise ValueError("null")
        return self


class PreviewRequest(Conditions):
    days: Days = 7


class ScopeRef(BaseModel):
    id: UUID
    name: str


class Rule(BaseModel):
    """`active` is enabled and not yet expired, by the database clock: only an active rule matches.

    `hit_count` counts sessions (once each per rule), not passes. `pattern` is matched against the redacted text of
    the commands that are scored, and only when every one of them matches.
    """

    id: UUID
    name: str
    host: ScopeRef | None
    group: ScopeRef | None
    uid: int | None
    pattern: str | None
    pattern_kind: PatternKind | None
    effect: Effect
    reason: str
    expires_at: datetime
    enabled: bool
    active: bool
    created_by: str | None  # the admin's email
    created_at: datetime
    hit_count: int
    last_hit_at: datetime | None


class RuleList(BaseModel):
    items: list[Rule]


class Preview(BaseModel):
    """Ids of sessions that started in the last `days` and match the conditions now. `session_ids` holds at most
    `limit` of them (newest first); `matched` is the total, and `truncated` says the scan stopped early."""

    days: int
    matched: int
    limit: int
    session_ids: list[int]
    truncated: bool
