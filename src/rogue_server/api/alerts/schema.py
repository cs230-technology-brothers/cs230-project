"""Alert schemas: the queue, the detail with its history, and the triage requests."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, field_validator

from rogue_server.api.release import ReleaseRef
from rogue_server.api.sessions.schema import SessionSummary
from rogue_server.api.shared import AlertStatus, PolicyRef, Severity, SuppressionRef, Verdict

Trigger = Literal["rolling", "cusum", "scrub_evasion"]
NOTE_MAX = 500


class AlertSnapshot(BaseModel):
    """What the worker recorded when it last updated the alert (ADR 0006); every field is null when it did not.

    The aliases accept the statistic names of the design (`R`, `S`, `T_R`, `h`) as well as the field names.
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    release_tag: str | None = Field(None, validation_alias=AliasChoices("release_tag", "tag", "model_tag"))
    runtime: str | None = None
    calibration_hash: str | None = None
    provisional: bool | None = None
    rolling: float | None = Field(None, validation_alias=AliasChoices("rolling", "R"))
    rolling_max: float | None = Field(None, validation_alias=AliasChoices("rolling_max", "R_max", "M_R"))
    cusum: float | None = Field(None, validation_alias=AliasChoices("cusum", "S"))
    cusum_max: float | None = Field(None, validation_alias=AliasChoices("cusum_max", "S_max", "M_S"))
    k: int | None = None
    n_kept: int | None = None
    policy_name: str | None = None
    policy_preset: str | None = None
    policy_version: int | None = None
    policy_hash: str | None = None
    rolling_threshold: float | None = Field(None, validation_alias=AliasChoices("rolling_threshold", "T_R", "t_r"))
    cusum_threshold: float | None = Field(None, validation_alias=AliasChoices("cusum_threshold", "h"))
    kappa: float | None = None
    alpha: float | None = None
    a_ref: float | None = Field(None, validation_alias=AliasChoices("a_ref", "A_ref"))
    margin: float | None = None
    scrub_quarantined: int | None = None
    unscorable: int | None = None  # pieces the model never saw (masked, unreadable wrapper, scorer failure)
    unscorable_share: float | None = None  # of all the session's pieces; high means commands were hidden


class AssigneeRef(BaseModel):
    id: UUID
    email: str


class AlertItem(BaseModel):
    id: UUID
    title: str  # "Possible AI agent on web-01"
    status: AlertStatus
    severity: Severity
    closed_severity: Severity | None
    trigger: Trigger
    trigger_seq: int
    calibration_hash: str | None
    opened_at: datetime
    updated_at: datetime
    closed_at: datetime | None
    assignee: AssigneeRef | None
    session: SessionSummary


class SeverityCounts(BaseModel):
    info: int
    low: int
    medium: int
    high: int


class StatusCounts(BaseModel):
    new: int
    triaged: int


class OpenAlertCounts(BaseModel):
    """Open alerts (`new` and `triaged`): the total, by severity and by status."""

    total: int
    severity: SeverityCounts
    status: StatusCounts


class AlertPage(BaseModel):
    """`counts` covers open alerts matching `q` only, whatever the status and severity filters, so the severity chips
    keep their totals while one is selected."""

    items: list[AlertItem]
    next_cursor: str | None
    new_count: int
    counts: OpenAlertCounts
    release: ReleaseRef | None


class AlertHistoryEntry(BaseModel):
    id: int
    kind: Literal["opened", "severity", "status", "verdict", "note", "reopened", "assignee"]
    actor_email: str | None
    data: dict[str, str | int | float | bool | None]
    note: str | None
    created_at: datetime


class AlertDetail(AlertItem):
    policy: PolicyRef | None
    suppressed_by: SuppressionRef | None  # a `lower` rule capped this alert's severity; the name is as it was then
    snapshot: AlertSnapshot
    history: list[AlertHistoryEntry]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class StatusUpdate(Strict):
    status: Literal["triaged", "closed"]


class VerdictSet(Strict):
    verdict: Verdict


JsonUuid = Annotated[UUID, Field(strict=False)]  # strict mode takes no str for a UUID


class AssigneeSet(Strict):
    user_id: JsonUuid | None  # null clears the assignee


class NoteCreate(Strict):
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NOTE_MAX)]

    @field_validator("note")
    @classmethod
    def no_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL")
        return value


Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NOTE_MAX)]
BULK_MAX = 100


class _Bulk(Strict):
    ids: Annotated[list[JsonUuid], Field(min_length=1, max_length=BULK_MAX)]
    note: Note | None = None

    @field_validator("ids")
    @classmethod
    def unique(cls, value: list[UUID]) -> list[UUID]:
        if len(set(value)) != len(value):
            raise ValueError("duplicate ids")
        return value

    @field_validator("note")
    @classmethod
    def no_nul(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("NUL")
        return value


class BulkStartReview(_Bulk):
    action: Literal["start_review"]


class BulkClose(_Bulk):
    action: Literal["close"]
    verdict: Verdict


class BulkAssign(_Bulk):
    action: Literal["assign"]
    user_id: JsonUuid | None  # required; null clears the assignee


BulkRequest = Annotated[BulkStartReview | BulkClose | BulkAssign, Field(discriminator="action")]


class BulkItemResult(BaseModel):
    id: UUID
    status: AlertStatus
    assignee: AssigneeRef | None
    changed: bool  # false when an assignment already held; no event was written


class BulkResult(BaseModel):
    results: list[BulkItemResult]


class BulkFailure(BaseModel):
    id: UUID
    error: Literal["not_found", "invalid_transition"]


class BulkConflict(BaseModel):
    """409: nothing was applied; `failures` lists every id that could not take the action."""

    error: Literal["bulk_failed"]
    failures: list[BulkFailure]
