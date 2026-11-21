"""Session schemas: what the analyst read routes return. Text fields hold untrusted strings, returned verbatim."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from rogue_server.api.release import ReleaseRef, Thresholds
from rogue_server.api.shared import (
    AlertStatus,
    Heuristic,
    HostRef,
    PolicyRef,
    ScoreVerdict,
    SessionUser,
    Severity,
    SuppressionRef,
    Verdict,
)
from rogue_server.api.trace import TracePoint

EventKind = Literal["typed_line", "shell_c", "exec"]
EndReason = Literal["exit", "idle", "rotate"]


class AlertRef(BaseModel):
    id: UUID
    status: AlertStatus
    severity: Severity
    trigger: Literal["rolling", "cusum", "scrub_evasion"]
    trigger_seq: int
    opened_at: datetime
    updated_at: datetime
    closed_at: datetime | None


class SessionScore(BaseModel):
    """The latest `session_scores` row for the active release (model tag and runtime), with the calibrated
    thresholds it is judged against when there is a calibration."""

    n_kept: int
    rolling: float | None
    rolling_max: float | None
    cusum: float | None
    cusum_max: float | None
    mean_logodds: float | None
    trigger_seq: int | None
    calibration_hash: str | None
    updated_at: datetime
    rolling_threshold: float | None
    cusum_threshold: float | None
    n_min: int | None
    a_ref: float | None
    # The window `k` of the policy the score was judged under (the calibration's for the implicit Balanced); null
    # without a calibration. The thresholds above and the trace of the strip and events use the same policy.
    k: int | None = None
    # (rolling_max - rolling_threshold) / (a_ref - rolling_threshold); null without a calibration or a rolling max
    margin: float | None


class SessionSummary(BaseModel):
    id: int
    session_id: UUID
    host: HostRef
    user: SessionUser
    started_at: datetime
    ended_at: datetime | None
    end_reason: EndReason | None
    last_event_at: datetime | None
    n_events: int
    verdict: Verdict | None
    scrub_quarantined: int
    purged: bool
    score: SessionScore | None
    alert: AlertRef | None
    heuristic: Heuristic
    recent_logodds: list[float]


class SessionPage(BaseModel):
    items: list[SessionSummary]
    next_cursor: str | None
    # A band filter stopped at its scan cap: `items` may be short or empty and `next_cursor` continues the scan.
    scan_truncated: bool
    release: ReleaseRef | None


class EventCounts(BaseModel):
    """What was scored and what was context only (DESIGN.md: "25 of 25 lines (12 typed, 13 via sh -c)")."""

    typed_line: int
    shell_c: int
    exec: int
    nested: int
    quarantined: int
    unscored: int
    pieces_scored: int
    pieces_masked: int
    pieces_skipped: int
    pieces_failed: int


class Activity(BaseModel):
    """Where the session's statistic first alerted and what drove it, from `aggregate.driving` (never re-derived).

    `onset_seq` is where AI-like activity was first flagged; `trigger_seq` is where the alert rule fired (the first
    command that may alert, `n_min`). `driving_seqs` are the commands with log-odds above 0 in the rolling window
    ending at the trigger, or in the CUSUM run that crossed its level (so never a command the model rated Unlikely);
    it can be empty.
    """

    trigger: Literal["rolling", "cusum"]
    onset_seq: int
    trigger_seq: int
    driving_seqs: list[int]


class SessionDetail(SessionSummary):
    parent_session_id: UUID | None
    root_session_id: UUID
    counts: EventCounts
    release: ReleaseRef | None
    activity: Activity | None
    policy: PolicyRef | None
    suppressed_by: SuppressionRef | None  # a rule changed this session's alert outcome; the score is unchanged


class PieceScore(BaseModel):
    """One `split_commands` piece of an event, scored under the active release."""

    part: int
    status: Literal["scored", "masked", "skipped", "unscored", "failed"]
    reason: str | None
    logodds: float | None
    p_ai: float | None
    verdict: ScoreVerdict | None
    unwrap_rule: str | None
    unwrap_version: str | None


class EventItem(BaseModel):
    seq: int
    ts: datetime
    kind: EventKind
    text: str
    redactions: dict[str, int]
    truncated: bool
    status: Literal["ok", "quarantined", "unscored"]
    nested_in_seq: int | None
    scoring: Literal["scored", "pending", "not_scored"]
    reason: str | None
    pieces: list[PieceScore]
    logodds: float | None
    p_ai: float | None
    verdict: ScoreVerdict | None
    trace: TracePoint


StripBand = Literal["very_likely", "unclear", "unlikely", "not_scored"]


class StripItem(BaseModel):
    """One command of the session: its AI-likelihood band and the statistic after it. Never any text.

    The band is the per-command split of DESIGN.md (`ai` very likely, `lean_ai` unclear, `human` unlikely); one line is
    weak evidence, so it is never "likely". `not_scored` covers nested, quarantined, masked or pending lines.
    """

    seq: int
    band: StripBand
    trace: TracePoint


class Strip(BaseModel):
    items: list[StripItem]
    truncated: bool


class EventPage(BaseModel):
    items: list[EventItem]
    next_after_seq: int | None
    release: ReleaseRef | None
    command_thresholds: Thresholds | None
