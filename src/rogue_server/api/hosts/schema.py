"""Host schemas: what the analyst and admin routes accept and return. Never a secret except the one-time token."""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from rogue_server.api.shared import GroupRef

HostName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._ -]*$"),
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CreateHost(Strict):
    name: HostName


class UpdateHost(Strict):
    name: HostName


class TokenStatus(BaseModel):
    status: Literal["none", "active", "grace", "unused", "expired"]
    expires_at: datetime | None = None


class HealthCondition(BaseModel):
    code: Literal["silent", "capture_loss", "gaps", "scrubber_mismatch", "late_redaction", "clock_skew"]
    message: str


class HostHealth(BaseModel):
    """Derived on read (architecture.md section 11); `pending` and `disabled` hosts have no conditions."""

    status: Literal["healthy", "warning", "silent", "pending", "disabled"]
    conditions: list[HealthCondition]


HostState = Literal["not_enrolled", "revoked", "test", "healthy", "warning", "silent", "disabled"]


class Host(BaseModel):
    """`state` is what to show (replay hosts are `test`, a pending host is `not_enrolled` or `revoked`) and `cause` a
    plain sentence for it. `first_seen_at` is when the sensor first connected (its enrollment; a replay host's first
    batch), null while none has: poll `GET /hosts/{id}` for it after issuing a token."""

    id: str
    name: str
    kind: Literal["sensor", "replay"]
    status: Literal["pending", "active", "disabled"]
    created_at: datetime
    last_seen_at: datetime | None
    sensor_version: str | None
    scrubber_version: str | None
    capture_stats: dict[str, Any]
    clock_skew_s: float | None
    late_redactions: int
    unresolved_causes: int
    scrub_timeouts: int
    scrub_budget_refusals: int
    host_token: TokenStatus
    enrollment_token: TokenStatus
    health: HostHealth
    state: HostState
    cause: str
    first_seen_at: datetime | None
    n_sessions: int
    last_session_at: datetime | None
    open_alerts: int
    group: GroupRef | None = None  # the host's group; null means ungrouped


class HostPage(BaseModel):
    items: list[Host]
    next_cursor: str | None


class EnrollmentIssued(BaseModel):
    """The only response that carries a secret; it is shown once and never stored in the clear."""

    host_id: str
    enrollment_token: str
    expires_at: datetime


class Revoked(BaseModel):
    host_tokens: int
    enrollment_tokens: int
