"""The Overview queries: a handful of aggregates, no per-row detail.

Sessions are bucketed in Python from their latest score row (`rogue_server.likelihood`), so the cut-offs live in one
place; everything else is counted in SQL. The aggregates are cached for `CACHE_SECONDS` per (days, include_test) in
each process, and every query has a statement timeout (503 `overview_timeout`). The attention list is per caller and is
never cached.
"""

import threading
import time as clock
import weakref
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal

from psycopg.errors import QueryCanceled
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError

from rogue_server import likelihood
from rogue_server.api.alerts import store as alerts
from rogue_server.api.detection.store import active_ref
from rogue_server.api.hosts.health import SILENT_AFTER_S
from rogue_server.api.ingest.errors import IngestError
from rogue_server.api.model import store as model
from rogue_server.api.overview.schema import (
    Attention,
    Buckets,
    DetectionStatus,
    HostCounts,
    LikelihoodBands,
    ModelBrief,
    Overview,
    SessionWindows,
    TrendDay,
)
from rogue_server.api.release import ReleaseRef, load
from rogue_server.api.sessions.store import ReleaseKey, bucket
from rogue_server.api.shared import alert_title, severity_rank

QUEUE_STUCK_AFTER_S = 300.0
ATTENTION_MAX = 5
ATTENTION_HOSTS = 2  # slots kept for silent hosts before alerts fill the rest
WINDOWS = (7, 30)
STATEMENT_TIMEOUT_MS = 8000
CACHE_SECONDS = 30.0

# The latest score row of a session under the active release, as the session list picks it.
SESSION_ROWS_SQL = """
    SELECT (s.started_at AT TIME ZONE 'UTC')::date AS day, sc.n_kept, sc.rolling_max, sc.cusum_max, sc.policy_values
    FROM sessions s JOIN hosts h ON h.id = s.host_id
    LEFT JOIN LATERAL (
        SELECT ss.n_kept, ss.rolling_max, ss.cusum_max, pol."values" AS policy_values
        FROM session_scores ss LEFT JOIN policies pol ON pol.id = ss.policy_id
        WHERE ss.session_pk = s.id AND ss.model_tag = CAST(:tag AS text) AND ss.runtime = CAST(:runtime AS text)
        ORDER BY (ss.calibration_hash IS NOT DISTINCT FROM CAST(:calib AS text)) DESC, ss.updated_at DESC LIMIT 1
    ) sc ON true
    WHERE s.started_at >= :since AND (:include_test OR h.kind <> 'replay')
"""


def _daily(
    conn: Connection, release: ReleaseRef | None, first: date, *, include_test: bool
) -> dict[date, Counter[str]]:
    since = datetime.combine(first, time.min, tzinfo=UTC)
    params = {**ReleaseKey.of(release).params(), "since": since, "include_test": include_test}
    per_day: dict[date, Counter[str]] = {}
    for row in conn.execute(text(SESSION_ROWS_SQL), params):
        per_day.setdefault(row.day, Counter())[bucket(row, release)] += 1
    opened = conn.execute(
        text(
            "SELECT (a.opened_at AT TIME ZONE 'UTC')::date AS day, count(*) AS n FROM alerts a"
            " JOIN sessions s ON s.id = a.session_pk JOIN hosts h ON h.id = s.host_id"
            " WHERE a.opened_at >= :since AND (:include_test OR h.kind <> 'replay') GROUP BY 1"
        ),
        {"since": since, "include_test": include_test},
    )
    for row in opened:
        per_day.setdefault(row.day, Counter())["alerts_opened"] += row.n
    return per_day


def _buckets(days: list[Counter[str]]) -> Buckets:
    total = sum(days, Counter())
    return Buckets(**{name: total[name] for name in likelihood.BUCKETS})


def _hosts(conn: Connection, *, include_test: bool) -> tuple[HostCounts, list[Any]]:
    """Counts by the Hosts page's rules, and the silent hosts, most recently heard from first."""
    rows = conn.execute(
        text(
            "SELECT h.id, h.name, h.kind, h.status, h.last_seen_at, h.created_at,"
            " (h.status = 'active' AND h.kind = 'sensor' AND"
            "   (h.last_seen_at IS NULL OR h.last_seen_at < now() - make_interval(secs => :silent))) AS silent"
            " FROM hosts h ORDER BY h.last_seen_at DESC NULLS LAST, h.name"
        ),
        {"silent": SILENT_AFTER_S},
    ).all()
    counts: Counter[str] = Counter()
    silent = []
    for r in rows:
        if r.kind == "replay":  # a test host is in `test` only, whatever its health
            counts["test"] += 1
            counts["total"] += include_test
            continue
        counts["total"] += 1
        if r.status == "disabled":
            counts["disabled"] += 1
        elif r.status == "pending":
            counts["pending"] += 1
        elif r.silent:
            counts["silent"] += 1
            silent.append(r)
        else:
            counts["reporting"] += 1
    return HostCounts(**{name: counts[name] for name in HostCounts.model_fields}), silent


def _detection(conn: Connection, release: ReleaseRef | None) -> DetectionStatus:
    status = model.status_on(conn)  # on this connection: a second one per build could starve a small pool
    worker, queue = status.worker, status.queue
    stuck = queue.oldest_queued_age_s is not None and queue.oldest_queued_age_s > QUEUE_STUCK_AFTER_S
    state: Literal["running", "stalled", "none"]
    reason: Literal["heartbeat_stale", "queue_stuck", "no_worker"] | None
    if worker.status == "none":
        state, reason = "none", "no_worker"
    elif worker.status == "stale":
        state, reason = "stalled", "heartbeat_stale"
    elif stuck:
        state, reason = "stalled", "queue_stuck"
    else:
        state, reason = "running", None
    brief = None
    if release is not None:
        provisional = release.calibration.provisional if release.calibration else None
        brief = ModelBrief(tag=release.tag, runtime=release.runtime, provisional=provisional, fake=release.fake)
    return DetectionStatus(
        worker=state,
        reason=reason,
        heartbeat_age_s=worker.heartbeat_age_s,
        queue_backlog=queue.queued,
        oldest_queued_age_s=queue.oldest_queued_age_s,
        failed_jobs=queue.failed,
        alerts_enabled=status.alerts_enabled,
        model=brief,
        policy=active_ref(conn),
    )


def _attention(
    conn: Connection,
    detection: DetectionStatus,
    silent: list[Any],
    now: datetime,
    *,
    include_test: bool,
    user_id: str | None,
) -> list[Attention]:
    items: list[Attention] = []
    if detection.worker != "running":
        age = detection.heartbeat_age_s
        title = "Detection is not running" if detection.worker == "none" else "Detection has stalled"
        items.append(
            Attention(
                type="worker",
                id=None,
                title=title,
                at=None if age is None else now - timedelta(seconds=age),
                severity=None,
            )
        )
    rows = conn.execute(
        text(
            "SELECT a.id, a.severity, a.opened_at, h.name, (a.assignee_id = CAST(:user AS uuid)) AS mine"
            " FROM alerts a JOIN sessions s ON s.id = a.session_pk"
            " JOIN hosts h ON h.id = s.host_id WHERE (:include_test OR h.kind <> 'replay') AND"
            " (a.status = 'new' AND a.severity IN ('high', 'medium')"
            " OR a.status IN ('new', 'triaged') AND a.assignee_id = CAST(:user AS uuid))"
            f" ORDER BY coalesce(a.assignee_id = CAST(:user AS uuid), false) DESC, {severity_rank('a.severity')} DESC,"
            " a.opened_at DESC, a.id DESC LIMIT :limit"
        ),
        {"include_test": include_test, "user": user_id, "limit": ATTENTION_MAX},
    ).all()
    alert_items = [
        Attention(
            type="alert",
            id=str(r.id),
            title=("Assigned to you: " if r.mine else "") + alert_title(r.name),
            at=r.opened_at,
            severity=r.severity,
            assigned_to_you=bool(r.mine),
        )
        for r in rows
    ]
    host_items = [
        Attention(
            type="host",
            id=str(r.id),
            title=f"{r.name} has not reported yet" if r.last_seen_at is None else f"{r.name} stopped reporting",
            at=r.last_seen_at or r.created_at,
            severity=None,
        )
        for r in silent
    ]
    room = ATTENTION_MAX - len(items)
    shown_alerts = alert_items[: room - min(len(host_items), ATTENTION_HOSTS)]
    return items + shown_alerts + host_items[: room - len(shown_alerts)]


@dataclass(frozen=True)
class _Shared:
    """What every analyst sees for one (days, include_test): all but the attention list, which is per caller."""

    overview: Overview
    silent: list[Any]
    at: float


_cache: weakref.WeakKeyDictionary[Engine, dict[tuple[int, bool], _Shared]] = weakref.WeakKeyDictionary()
_locks: dict[tuple[int, bool], threading.Lock] = {}
_guard = threading.Lock()


def _timeout_error() -> IngestError:
    return IngestError(503, "overview_timeout", {"Retry-After": "30"})


def _shared(engine: Engine, days: int, include_test: bool) -> _Shared:
    """The aggregates, recomputed at most once per `CACHE_SECONDS` per (days, include_test) in this process; callers
    that arrive meanwhile wait for the one that is computing. Not shared between processes."""
    key = (days, include_test)
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
        entries = _cache.setdefault(engine, {})
    with lock:
        found = entries.get(key)
        if found is not None and clock.monotonic() - found.at < CACHE_SECONDS:
            return found
        built = _build(engine, days, include_test)
        entries[key] = built
        return built


def _build(engine: Engine, days: int, include_test: bool) -> _Shared:
    now = datetime.now(UTC)
    today = now.date()
    window = max(days, max(WINDOWS))
    first = today - timedelta(days=window - 1)
    try:
        with engine.connect() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
            release = load(conn)
            per_day = _daily(conn, release, first, include_test=include_test)
            open_alerts = alerts.counts(conn, include_test=include_test)
            host_counts, silent = _hosts(conn, include_test=include_test)
            detection = _detection(conn, release)
            suppressed = conn.execute(
                text(
                    "SELECT count(DISTINCT x.session_pk) FROM suppression_hits x JOIN sessions s ON s.id = x.session_pk"
                    " JOIN hosts h ON h.id = s.host_id"
                    " WHERE x.last_hit_at >= :since AND (:include_test OR h.kind <> 'replay')"
                ),
                {"since": now - timedelta(days=7), "include_test": include_test},
            ).scalar_one()
    except OperationalError as error:
        if not isinstance(error.orig, QueryCanceled):
            raise
        raise _timeout_error() from None
    series = [today - timedelta(days=n) for n in range(window - 1, -1, -1)]
    daily = {d: per_day.get(d, Counter()) for d in series}
    trend = [
        TrendDay(date=d, alerts_opened=daily[d]["alerts_opened"], **_buckets([daily[d]]).model_dump())
        for d in series[-days:]
    ]
    windows = {f"last_{n}d": _buckets([daily[d] for d in series[-n:]]) for n in WINDOWS}
    built = Overview(
        generated_at=now,
        include_test=include_test,
        alerts=open_alerts,
        hosts=host_counts,
        detection=detection,
        sessions=SessionWindows(**windows),
        trend=trend,
        attention=[],
        likelihood=LikelihoodBands(
            ai_like_margin=likelihood.AI_LIKE_MARGIN, very_likely_margin=likelihood.VERY_LIKELY_MARGIN
        ),
        suppressed_sessions_7d=suppressed,
    )
    return _Shared(built, silent, clock.monotonic())


def overview(engine: Engine, *, days: int, include_test: bool, user_id: str | None = None) -> Overview:
    shared = _shared(engine, days, include_test)
    try:
        with engine.connect() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
            attention = _attention(
                conn,
                shared.overview.detection,
                shared.silent,
                datetime.now(UTC),
                include_test=include_test,
                user_id=user_id,
            )
    except OperationalError as error:
        if not isinstance(error.orig, QueryCanceled):
            raise
        raise _timeout_error() from None
    return shared.overview.model_copy(update={"attention": attention})
