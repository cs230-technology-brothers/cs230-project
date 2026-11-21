"""The ingest request models (architecture.md section 4). Strict, `extra="forbid"`, and sized per field.

These are validated from JSON bytes (`model_validate_json`), because strict mode takes no str for UUID or datetime in
python mode. Validation errors are mapped to a bare code by the handler, so no input is echoed.
"""

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from rogue_server.scrub import KINDS

MAX_TEXT_BYTES = 16 * 1024
MAX_CONTEXT_BYTES = 256
MAX_SESSIONS = 100
MAX_EVENTS = 1000
MAX_REDACTION_COUNT = 4096
MAX_INT32 = 2**31 - 1
MAX_UID = 2**32 - 1
MAX_FUTURE = timedelta(days=1)  # how far ahead of the server's clock an event or session time may be

VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")


def _bounded(limit: int, *, what: str) -> AfterValidator:
    def check(value: str) -> str:
        if len(value.encode("utf-8")) > limit:
            raise ValueError(what)
        return value

    return AfterValidator(check)


Text = Annotated[str, _bounded(MAX_TEXT_BYTES, what="text too long")]
ContextStr = Annotated[str, _bounded(MAX_CONTEXT_BYTES, what="context string too long")]
Version = Annotated[str, Field(pattern=VERSION_RE.pattern)]
Seq = Annotated[int, Field(ge=0, le=MAX_INT32)]
Counter = Annotated[int, Field(ge=0, le=2**53)]


def _utc(value: datetime) -> datetime:
    try:
        return value.astimezone(UTC)
    except OverflowError:  # 9999-12-31T23:59:59-14:00 has no UTC representation: a 422, not a 500
        raise ValueError("out of range") from None


Timestamp = Annotated[AwareDatetime, AfterValidator(_utc)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Cause(Strict):
    session_id: UUID | None = None  # absent: the same session
    seq: Seq


class EventContext(Strict):
    pid: Annotated[int, Field(ge=0, le=MAX_INT32)]
    ppid: Annotated[int, Field(ge=0, le=MAX_INT32)]
    comm: ContextStr
    parent_comm: ContextStr
    has_tty: bool


class Event(Strict):
    seq: Seq
    ts: Timestamp
    kind: Literal["typed_line", "shell_c", "exec"]
    text: Text
    redactions: dict[str, Annotated[int, Field(ge=1, le=MAX_REDACTION_COUNT)]] = Field(default_factory=dict)
    truncated: bool = False
    cause: Cause | None = None
    is_shell: bool | None = None
    context: EventContext

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if any(kind not in KINDS for kind in self.redactions):
            raise ValueError("unknown redaction kind")
        if self.cause is not None and self.kind == "typed_line":
            raise ValueError("cause on a typed line")
        if self.is_shell is not None and self.kind != "exec":
            raise ValueError("is_shell outside exec")
        return self


class User(Strict):
    uid: Annotated[int, Field(ge=0, le=MAX_UID)]
    name_hmac: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{16,64}$")]


class SessionContext(Strict):
    has_tty: bool
    anchor_comm: ContextStr
    container: ContextStr | None = None


class SessionIn(Strict):
    session_id: UUID
    parent_session_id: UUID | None = None
    started_at: Timestamp
    ended_at: Timestamp | None = None
    end_reason: Literal["exit", "idle", "rotate"] | None = None
    user: User
    context: SessionContext
    events: Annotated[list[Event], Field(max_length=MAX_EVENTS)]

    @model_validator(mode="after")
    def _seq_increases(self) -> Self:
        seqs = [event.seq for event in self.events]
        if any(later <= earlier for earlier, later in zip(seqs, seqs[1:], strict=False)):
            raise ValueError("seq must increase")
        for event in self.events:
            same_session = event.cause is not None and event.cause.session_id in (None, self.session_id)
            if same_session and event.cause is not None and event.cause.seq >= event.seq:
                raise ValueError("cause cycle")  # a cause is always an earlier event
        return self


class CaptureStats(Strict):
    lost: Counter = 0
    dropped: Counter = 0
    truncated: Counter = 0
    commands_without_text: Counter = 0


class Batch(Strict):
    host_id: UUID
    batch_id: UUID
    sent_at: Timestamp
    sensor_version: Version
    scrubber_version: Version
    capture_stats: CaptureStats
    sessions: Annotated[list[SessionIn], Field(max_length=MAX_SESSIONS)]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        ids = [session.session_id for session in self.sessions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate session")
        if sum(len(session.events) for session in self.sessions) > MAX_EVENTS:
            raise ValueError("too many events")
        # The session list sorts on the times the sensor reports: one stamped in 2099 would head it for ever. Past
        # times are legitimate (a spooled batch is resent), the clock skew of the host is flagged separately.
        limit = datetime.now(UTC) + MAX_FUTURE
        for session in self.sessions:
            if session.started_at > limit or any(event.ts > limit for event in session.events):
                raise ValueError("timestamp in the future")
        return self


class EnrollRequest(Strict):
    sensor_version: Version


class RotateRequest(Strict):
    rotation_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")]
