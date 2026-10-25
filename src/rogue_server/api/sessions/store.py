"""Read queries for sessions and events. Shared with the alert routes, which show the same session summary."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, text

from rogue_server.api import cursor, heuristic
from rogue_server.api.release import (
    DEFAULT_CLIP,
    DEFAULT_K,
    CalibrationSummary,
    ReleaseRef,
    Thresholds,
    load,
    p_ai,
    score_verdict,
)
from rogue_server.api.sessions.schema import (
    AlertRef,
    EventCounts,
    EventItem,
    EventPage,
    PieceScore,
    SessionDetail,
    SessionPage,
    SessionScore,
    SessionSummary,
)
from rogue_server.api.shared import HostRef, SessionUser, severity_rank
from rogue_server.api.trace import TracePoint, trace_points

RECENT = 50


class SessionNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class ReleaseKey:
    """The (tag, runtime, calibration) the scores on a page are read for; all None when there is no release."""

    tag: str | None
    runtime: str | None
    calibration_hash: str | None

    @classmethod
    def of(cls, release: ReleaseRef | None) -> "ReleaseKey":
        if release is None:
            return cls(None, None, None)
        return cls(release.tag, release.runtime, release.calibration.calibration_hash if release.calibration else None)

    def params(self) -> dict[str, Any]:
        return {"tag": self.tag, "runtime": self.runtime, "calib": self.calibration_hash}


COLUMNS = """
    s.id, s.session_id, s.parent_session_id, s.root_session_id, s.host_id, h.name AS host_name, h.kind AS host_kind,
    s.started_at, s.ended_at, s.end_reason, s.last_event_at, s.uid, s.name_hmac, s.n_events, s.verdict,
    s.scrub_quarantined, s.purged_at,
    sc.n_kept, sc.rolling, sc.rolling_max, sc.cusum, sc.cusum_max, sc.mean_logodds, sc.trigger_seq,
    sc.calibration_hash AS sc_calibration_hash, sc.updated_at AS sc_updated_at,
    a.id AS alert_id, a.status AS alert_status, a.severity AS alert_severity, a.trigger AS alert_trigger,
    a.trigger_seq AS alert_trigger_seq, a.opened_at AS alert_opened_at, a.updated_at AS alert_updated_at,
    a.closed_at AS alert_closed_at, recent.vals AS recent_logodds
"""
# `s` is the session and `a` its (left-joined or base) alert; the latest score row prefers the active calibration.
JOINS = """
    JOIN hosts h ON h.id = s.host_id
    LEFT JOIN LATERAL (
        SELECT ss.n_kept, ss.rolling, ss.rolling_max, ss.cusum, ss.cusum_max, ss.mean_logodds, ss.trigger_seq,
               ss.calibration_hash, ss.updated_at
        FROM session_scores ss
        WHERE ss.session_pk = s.id AND ss.model_tag = CAST(:tag AS text) AND ss.runtime = CAST(:runtime AS text)
        ORDER BY (ss.calibration_hash IS NOT DISTINCT FROM CAST(:calib AS text)) DESC, ss.updated_at DESC LIMIT 1
    ) sc ON true
    LEFT JOIN LATERAL (
        SELECT array_agg(t.logodds ORDER BY t.seq, t.part) AS vals FROM (
            SELECT e.seq, x.part, x.logodds FROM events e JOIN scores x ON x.event_id = e.id
            WHERE e.session_pk = s.id AND x.model_tag = CAST(:tag AS text) AND x.runtime = CAST(:runtime AS text)
              AND x.status = 'scored'
            ORDER BY e.seq DESC, x.part DESC LIMIT :recent
        ) t
    ) recent ON true
"""


def _score(row: Any, calibration: CalibrationSummary | None) -> SessionScore | None:
    if row.n_kept is None:
        return None
    return SessionScore(
        n_kept=row.n_kept,
        rolling=row.rolling,
        rolling_max=row.rolling_max,
        cusum=row.cusum,
        cusum_max=row.cusum_max,
        mean_logodds=row.mean_logodds,
        trigger_seq=row.trigger_seq,
        calibration_hash=row.sc_calibration_hash,
        updated_at=row.sc_updated_at,
        rolling_threshold=calibration.rolling_threshold if calibration else None,
        cusum_threshold=calibration.cusum_threshold if calibration else None,
        n_min=calibration.n_min if calibration else None,
    )


def _alert(row: Any) -> AlertRef | None:
    if row.alert_id is None:
        return None
    return AlertRef(
        id=row.alert_id,
        status=row.alert_status,
        severity=row.alert_severity,
        trigger=row.alert_trigger,
        trigger_seq=row.alert_trigger_seq,
        opened_at=row.alert_opened_at,
        updated_at=row.alert_updated_at,
        closed_at=row.alert_closed_at,
    )


def summary_fields(row: Any, signal: Any, release: ReleaseRef | None) -> dict[str, Any]:
    return {
        "id": row.id,
        "session_id": row.session_id,
        "host": HostRef(id=row.host_id, name=row.host_name, kind=row.host_kind),
        "user": SessionUser(uid=row.uid, name_hmac=row.name_hmac),
        "started_at": row.started_at,
        "ended_at": row.ended_at,
        "end_reason": row.end_reason,
        "last_event_at": row.last_event_at,
        "n_events": row.n_events,
        "verdict": row.verdict,
        "scrub_quarantined": row.scrub_quarantined,
        "purged": row.purged_at is not None,
        "score": _score(row, release.calibration if release else None),
        "alert": _alert(row),
        "heuristic": signal,
        "recent_logodds": [round(v, 4) for v in row.recent_logodds or []],
    }


def summaries(conn: Connection, rows: Sequence[Any], release: ReleaseRef | None) -> list[SessionSummary]:
    signals = heuristic.for_sessions(conn, [r.id for r in rows])
    return [SessionSummary(**summary_fields(r, signals[r.id], release)) for r in rows]


def list_sessions(
    engine: Engine,
    *,
    host: str | None,
    verdict: str | None,
    has_alert: bool | None,
    min_severity: str | None,
    after: str | None,
    limit: int,
) -> SessionPage:
    where = ["true"]
    params: dict[str, Any] = {"recent": RECENT, "limit": limit + 1}
    if host is not None:
        where.append("s.host_id = :host")
        params["host"] = host
    if verdict == "none":
        where.append("s.verdict IS NULL")
    elif verdict is not None:
        where.append("s.verdict = :verdict")
        params["verdict"] = verdict
    if has_alert is True:
        where.append("a.id IS NOT NULL")
    elif has_alert is False:
        where.append("a.id IS NULL")
    if min_severity is not None:
        where.append(
            f"a.id IS NOT NULL AND {severity_rank('a.severity')} >= {severity_rank('CAST(:min_severity AS text)')}"
        )
        params["min_severity"] = min_severity
    if after is not None:
        at, pk = cursor.decode(after, cursor.timestamp, cursor.integer)
        where.append("(coalesce(s.last_event_at, s.started_at), s.id) < (:after_at, :after_id)")
        params |= {"after_at": at, "after_id": pk}
    with engine.connect() as conn:
        release = load(conn)
        rows = conn.execute(
            text(
                f"SELECT {COLUMNS}, coalesce(s.last_event_at, s.started_at) AS sort_at"
                f" FROM sessions s LEFT JOIN alerts a ON a.session_pk = s.id {JOINS}"
                f" WHERE {' AND '.join(where)} ORDER BY sort_at DESC, s.id DESC LIMIT :limit"
            ),
            {**params, **ReleaseKey.of(release).params()},
        ).all()
        page = rows[:limit]
        items = summaries(conn, page, release)
    more = cursor.encode(page[-1].sort_at.isoformat(), page[-1].id) if len(rows) > limit else None
    return SessionPage(items=items, next_cursor=more, release=release)


def get_session(engine: Engine, pk: int) -> SessionDetail:
    with engine.connect() as conn:
        release = load(conn)
        row = conn.execute(
            text(
                f"SELECT {COLUMNS} FROM sessions s LEFT JOIN alerts a ON a.session_pk = s.id {JOINS} WHERE s.id = :pk"
            ),
            {"pk": pk, "recent": RECENT, **ReleaseKey.of(release).params()},
        ).one_or_none()
        if row is None:
            raise SessionNotFoundError
        signal = heuristic.for_sessions(conn, [pk])[pk]
        counts = _counts(conn, pk, release)
    return SessionDetail(
        **summary_fields(row, signal, release),
        parent_session_id=row.parent_session_id,
        root_session_id=row.root_session_id,
        counts=counts,
        release=release,
    )


def _counts(conn: Connection, pk: int, release: ReleaseRef | None) -> EventCounts:
    kinds: Counter[str] = Counter()
    nested = quarantined = unscored = 0
    for r in conn.execute(
        text(
            "SELECT kind, status, nested_in IS NOT NULL AS nested, count(*) AS n FROM events"
            " WHERE session_pk = :pk GROUP BY kind, status, nested"
        ),
        {"pk": pk},
    ):
        kinds[r.kind] += r.n
        nested += r.n if r.nested else 0
        quarantined += r.n if r.status == "quarantined" else 0
        unscored += r.n if r.status == "unscored" else 0
    pieces: Counter[str] = Counter()
    if release is not None:
        for r in conn.execute(
            text(
                "SELECT s.status, count(*) AS n FROM scores s JOIN events e ON e.id = s.event_id"
                " WHERE e.session_pk = :pk AND s.model_tag = :tag AND s.runtime = :runtime GROUP BY s.status"
            ),
            {"pk": pk, "tag": release.tag, "runtime": release.runtime},
        ):
            pieces[r.status] = r.n
    return EventCounts(
        typed_line=kinds["typed_line"],
        shell_c=kinds["shell_c"],
        exec=kinds["exec"],
        nested=nested,
        quarantined=quarantined,
        unscored=unscored,
        pieces_scored=pieces["scored"],
        pieces_masked=pieces["masked"],
        pieces_skipped=pieces["skipped"],
        pieces_failed=pieces["failed"],
    )


def _piece(row: Any, thresholds: Thresholds | None) -> PieceScore:
    scored = row.status == "scored" and row.logodds is not None
    return PieceScore(
        part=row.part,
        status=row.status,
        reason=row.reason,
        logodds=row.logodds,
        p_ai=p_ai(row.logodds) if scored else None,
        verdict=score_verdict(row.logodds, thresholds) if scored else None,
        unwrap_rule=row.unwrap_rule,
        unwrap_version=row.unwrap_version,
    )


def _reason(row: Any, pieces: list[PieceScore]) -> str | None:
    if row.kind == "exec":
        return "context_only"
    if row.nested_in_seq is not None:
        return "nested_unit"
    if row.status == "quarantined":
        return "quarantined"
    first = next((p for p in pieces if p.status != "scored"), None)
    if row.status == "unscored":
        return first.reason if first and first.reason else "unscored"
    return first.reason or first.status if first else None


def list_events(engine: Engine, pk: int, *, after_seq: int, kinds: Sequence[str] | None, limit: int) -> EventPage:
    with engine.connect() as conn:
        release = load(conn)
        if conn.execute(text("SELECT 1 FROM sessions WHERE id = :pk"), {"pk": pk}).first() is None:
            raise SessionNotFoundError
        where = ["e.session_pk = :pk", "e.seq > :after"]
        params: dict[str, Any] = {"pk": pk, "after": after_seq, "limit": limit + 1}
        if kinds:
            where.append("e.kind = ANY(:kinds)")
            params["kinds"] = kinds
        rows = conn.execute(
            text(
                "SELECT e.id, e.seq, e.ts, e.kind, e.text, e.redactions, e.truncated, e.status, n.seq AS nested_in_seq"
                " FROM events e LEFT JOIN events n ON n.id = e.nested_in"
                f" WHERE {' AND '.join(where)} ORDER BY e.seq LIMIT :limit"
            ),
            params,
        ).all()
        page = rows[:limit]
        thresholds = release.thresholds.commands if release and release.thresholds else None
        by_event: dict[int, list[PieceScore]] = {}
        points = {}
        if release is not None and page:
            key = {"tag": release.tag, "runtime": release.runtime}
            for s in conn.execute(
                text(
                    "SELECT event_id, part, status, reason, logodds, unwrap_rule, unwrap_version FROM scores"
                    " WHERE event_id = ANY(:ids) AND model_tag = :tag AND runtime = :runtime ORDER BY event_id, part"
                ),
                {"ids": [r.id for r in page], **key},
            ):
                by_event.setdefault(s.event_id, []).append(_piece(s, thresholds))
            calibration = release.calibration
            pieces = conn.execute(
                text(
                    "SELECT e.seq, s.logodds FROM scores s JOIN events e ON e.id = s.event_id"
                    " WHERE e.session_pk = :pk AND e.seq <= :last AND s.model_tag = :tag AND s.runtime = :runtime"
                    " AND s.status = 'scored' ORDER BY e.seq, s.part"
                ),
                {"pk": pk, "last": page[-1].seq, **key},
            ).all()
            points = trace_points(
                ((p.seq, p.logodds) for p in pieces),
                [r.seq for r in page],
                k=(calibration.k if calibration and calibration.k else DEFAULT_K),
                clip=(calibration.clip if calibration and calibration.clip else DEFAULT_CLIP),
                kappa=calibration.kappa if calibration else None,
            )
        elif page:
            points = trace_points([], [r.seq for r in page], k=DEFAULT_K, clip=DEFAULT_CLIP, kappa=None)
    items = [_event(r, by_event.get(r.id, []), points[r.seq]) for r in page]
    return EventPage(
        items=items,
        next_after_seq=page[-1].seq if len(rows) > limit else None,
        release=release,
        command_thresholds=thresholds,
    )


def _event(row: Any, pieces: list[PieceScore], point: TracePoint) -> EventItem:
    scored = [p for p in pieces if p.status == "scored" and p.logodds is not None]
    best = max(scored, key=lambda p: p.logodds or 0.0, default=None)
    excluded = row.kind == "exec" or row.nested_in_seq is not None or row.status != "ok"
    scoring = "scored" if scored else "not_scored" if excluded or pieces else "pending"
    return EventItem(
        seq=row.seq,
        ts=row.ts,
        kind=row.kind,
        text=row.text,
        redactions=row.redactions,
        truncated=row.truncated,
        status=row.status,
        nested_in_seq=row.nested_in_seq,
        scoring=scoring,
        reason=_reason(row, pieces) if scoring == "not_scored" else None,
        pieces=pieces,
        logodds=best.logodds if best else None,
        p_ai=best.p_ai if best else None,
        verdict=best.verdict if best else None,
        trace=point,
    )
