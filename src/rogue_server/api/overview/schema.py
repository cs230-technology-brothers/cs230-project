"""Overview schemas: counts and one-line items only, never command text."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel

from rogue_server.api.alerts.schema import OpenAlertCounts
from rogue_server.api.shared import PolicyRef, Severity

MAX_DAYS = 90
DEFAULT_DAYS = 14


class HostCounts(BaseModel):
    """The Hosts page's health rules: `reporting` is active and heard from within three heartbeats (healthy or with
    a warning), `pending` never enrolled or token revoked. A replay (test) host is counted in `test` only, never in
    the other states; `total` includes the test hosts only with `include_test`."""

    total: int
    reporting: int
    silent: int
    pending: int
    disabled: int
    test: int


class ModelBrief(BaseModel):
    tag: str
    runtime: str
    provisional: bool | None
    fake: bool


class DetectionStatus(BaseModel):
    """`stalled`: the newest heartbeat is over a minute old, or the oldest waiting job is over five minutes old.
    `none`: no worker has ever beat (or its row was purged)."""

    worker: Literal["running", "stalled", "none"]
    reason: Literal["heartbeat_stale", "queue_stuck", "no_worker"] | None
    heartbeat_age_s: float | None
    queue_backlog: int
    oldest_queued_age_s: float | None
    failed_jobs: int
    alerts_enabled: bool
    model: ModelBrief | None
    policy: PolicyRef | None


class Buckets(BaseModel):
    """Sessions by the session-level AI-likelihood band: `ai_like` is very likely or likely, `too_short` every session
    without a band (under the minimum scored commands, not scored yet, or no calibration)."""

    ai_like: int
    unclear: int
    human_like: int
    too_short: int


class SessionWindows(BaseModel):
    """Sessions started in the last 7 and 30 UTC days, today included."""

    last_7d: Buckets
    last_30d: Buckets


class TrendDay(Buckets):
    date: date
    alerts_opened: int


class LikelihoodBands(BaseModel):
    """The margin cut-offs of the band (`rogue_server.likelihood`); the web's `likelihood.ts` must use the same."""

    ai_like_margin: float
    very_likely_margin: float


class Attention(BaseModel):
    """`id` is the alert or host id (null for the worker); `at` is when the alert opened, the host was last heard from
    or the worker last beat."""

    type: Literal["alert", "host", "worker"]
    id: str | None
    title: str
    at: datetime | None
    severity: Severity | None
    assigned_to_you: bool = False  # an open alert assigned to the caller; listed ahead of the rest


class Overview(BaseModel):
    generated_at: datetime
    include_test: bool
    alerts: OpenAlertCounts
    hosts: HostCounts
    detection: DetectionStatus
    sessions: SessionWindows
    trend: list[TrendDay]
    attention: list[Attention]
    likelihood: LikelihoodBands
    suppressed_sessions_7d: int  # sessions a suppression rule matched in the last 7 days (suppress or lower)
