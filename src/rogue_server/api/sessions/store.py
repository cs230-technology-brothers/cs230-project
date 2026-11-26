"""Read queries for sessions and events. Shared with the alert routes, which show the same session summary."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from psycopg.errors import QueryCanceled
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError

from rogue_server import likelihood
from rogue_server import policy as policies
from rogue_server.aggregate import Params, driving, driving_pieces, margin, session_stat
from rogue_server.api import cursor, heuristic
from rogue_server.api.release import (
    DEFAULT_CLIP,
    DEFAULT_K,
    CalibrationSummary,
    ReleaseRef,
    Thresholds,
    calibration_summary,
    load,
    p_ai,
    score_verdict,
)
from rogue_server.api.sessions.schema import (
    Activity,
    AlertRef,
    EventCounts,
    EventItem,
    EventPage,
    PieceScore,
    SessionDetail,
    SessionPage,
    SessionScore,
    SessionSummary,
    Strip,
    StripBand,
    StripItem,
)
from rogue_server.api.shared import HostRef, PolicyRef, SessionUser, SuppressionRef, severity_rank
from rogue_server.api.trace import TracePoint, trace_points
from rogue_server.worker.alerts import KEPT_SCORES

RECENT = 50
STRIP_MAX = 20_000
BAND_BATCH = 200
BAND_MAX_BATCHES = 25  # a band filter scans at most this many batches per request
STATEMENT_TIMEOUT_MS = 8000
BAND_OF_VERDICT: dict[str | None, StripBand] = {"ai": "very_likely", "lean_ai": "unclear", "human": "unlikely"}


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
    sc.policy_version, sc.policy_kind, sc.policy_preset, sc.policy_values, sc.suppressed_by, sc.suppressed_by_name,
    a.id AS alert_id, a.status AS alert_status, a.severity AS alert_severity, a.trigger AS alert_trigger,
    a.trigger_seq AS alert_trigger_seq, a.opened_at AS alert_opened_at, a.updated_at AS alert_updated_at,
    a.closed_at AS alert_closed_at, recent.vals AS recent_logodds
"""
# `s` is the session and `a` its (left-joined or base) alert; the latest score row prefers the active calibration.
JOINS = """
    JOIN hosts h ON h.id = s.host_id
    LEFT JOIN LATERAL (
        SELECT ss.n_kept, ss.rolling, ss.rolling_max, ss.cusum, ss.cusum_max, ss.mean_logodds, ss.trigger_seq,
               ss.calibration_hash, ss.updated_at, ss.policy_version, pol.kind AS policy_kind,
               pol.preset AS policy_preset, pol."values" AS policy_values,
               ss.suppressed_by, rule.name AS suppressed_by_name
        FROM session_scores ss LEFT JOIN policies pol ON pol.id = ss.policy_id
        LEFT JOIN suppression_rules rule ON rule.id = ss.suppressed_by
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


def _policy(row: Any) -> PolicyRef | None:
    """The policy the latest score was computed under: a stored one, or the implicit Balanced (no stored policy, and
    every score before policies existed); null for a score without a calibration."""
    if row.n_kept is None or row.sc_calibration_hash is None:
        return None
    if row.policy_kind is None:
        return PolicyRef(name="Balanced", version=None, kind="preset")
    name = row.policy_preset.capitalize() if row.policy_kind == "preset" else "Advanced"
    return PolicyRef(name=name, version=row.policy_version, kind=row.policy_kind)


def _score(row: Any, calibration: CalibrationSummary | None) -> SessionScore | None:
    if row.n_kept is None:
        return None
    t_r, a_ref = (calibration.rolling_threshold, calibration.a_ref) if calibration else (None, None)
    h, n_min = (calibration.cusum_threshold, calibration.n_min) if calibration else (None, None)
    k = calibration.k if calibration else None
    if calibration is not None and row.policy_values:  # the levels the score was judged against
        t_r, h, n_min, k = (
            row.policy_values["T_R"],
            row.policy_values["h"],
            row.policy_values["n_min"],
            row.policy_values["k"],
        )
    r_max = row.rolling_max
    ratio = (
        margin(r_max, t_r, a_ref)
        if r_max is not None and t_r is not None and a_ref is not None and a_ref > t_r
        else None
    )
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
        rolling_threshold=t_r,
        cusum_threshold=h,
        n_min=n_min,
        a_ref=a_ref,
        k=k,
        margin=ratio,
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


def bucket(row: Any, release: ReleaseRef | None) -> likelihood.Bucket:
    """The Overview bucket of a row's latest score, judged against the levels the score was computed under."""
    calibration = release.calibration if release else None
    if calibration is None or row.n_kept is None:
        return "too_short"
    t_r, h, n_min = calibration.rolling_threshold, calibration.cusum_threshold, calibration.n_min
    if row.policy_values:
        t_r, h, n_min = row.policy_values["T_R"], row.policy_values["h"], row.policy_values["n_min"]
    band = likelihood.session_band(
        n_kept=row.n_kept,
        n_min=n_min,
        rolling_max=row.rolling_max,
        rolling_threshold=t_r,
        cusum_max=row.cusum_max,
        cusum_threshold=h,
        a_ref=calibration.a_ref,
    )
    return likelihood.bucket_of(band)


def list_sessions(
    engine: Engine,
    *,
    host: str | None,
    verdict: str | None,
    has_alert: bool | None,
    min_severity: str | None,
    band: likelihood.Bucket | None,
    after: str | None,
    limit: int,
) -> SessionPage:
    where = ["true"]
    params: dict[str, Any] = {"recent": RECENT}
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
    position = cursor.decode(after, cursor.timestamp, cursor.integer) if after is not None else None
    # The band comes from the score and its policy, so it is filtered in keyset batches here, not in SQL. The scan is
    # capped: past the cap the page ends early with the cursor at the scan position and `scan_truncated` set.
    batch = limit + 1 if band is None else BAND_BATCH
    with engine.connect() as conn:
        conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
        release = load(conn)
        key = ReleaseKey.of(release).params()
        rows: list[Any] = []
        scanned = 0
        truncated = False
        while len(rows) <= limit:
            if band is not None and scanned == BAND_MAX_BATCHES:
                truncated = True
                break
            page_where = list(where)
            page_params = {**params, **key, "limit": batch}
            if position is not None:
                page_where.append("(coalesce(s.last_event_at, s.started_at), s.id) < (:after_at, :after_id)")
                page_params |= {"after_at": position[0], "after_id": position[1]}
            try:
                fetched = conn.execute(
                    text(
                        f"SELECT {COLUMNS}, coalesce(s.last_event_at, s.started_at) AS sort_at"
                        f" FROM sessions s LEFT JOIN alerts a ON a.session_pk = s.id {JOINS}"
                        f" WHERE {' AND '.join(page_where)} ORDER BY sort_at DESC, s.id DESC LIMIT :limit"
                    ),
                    page_params,
                ).all()
            except OperationalError as error:
                if band is None or scanned == 0 or not isinstance(error.orig, QueryCanceled):
                    raise
                conn.rollback()  # a slow batch ends the scan like the cap does
                conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
                release = load(conn)
                truncated = True
                break
            scanned += 1
            rows += [r for r in fetched if band is None or bucket(r, release) == band]
            if len(fetched) < batch:
                position = None
                break
            position = (fetched[-1].sort_at, fetched[-1].id)
        page = rows[:limit]
        items = summaries(conn, page, release)
    if len(rows) > limit:
        more, truncated = cursor.encode(page[-1].sort_at.isoformat(), page[-1].id), False
    elif truncated and position is not None:
        more = cursor.encode(position[0].isoformat(), position[1])
    else:
        more, truncated = None, False
    return SessionPage(items=items, next_cursor=more, scan_truncated=truncated, release=release)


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
        activity = _activity(conn, pk, release, row.sc_calibration_hash, row.policy_values)
    return SessionDetail(
        **summary_fields(row, signal, release),
        parent_session_id=row.parent_session_id,
        root_session_id=row.root_session_id,
        counts=counts,
        release=release,
        activity=activity,
        policy=_policy(row),
        suppressed_by=(
            SuppressionRef(id=row.suppressed_by, name=row.suppressed_by_name) if row.suppressed_by is not None else None
        ),
    )


def _activity(
    conn: Connection, pk: int, release: ReleaseRef | None, calibration_hash: str | None, policy_values: Any
) -> Activity | None:
    """The onset and driving commands, from the same functions the worker alerts with, under the calibration the
    session's score row was computed with."""
    if release is None or calibration_hash is None:
        return None
    found = conn.execute(
        text("SELECT calibration, created_at FROM calibrations WHERE calibration_hash = :h"), {"h": calibration_hash}
    ).one_or_none()
    if found is None:
        return None
    c = calibration_summary(calibration_hash, found.created_at, found.calibration)
    k, n_min, clip, kappa = c.k, c.n_min, c.clip, c.kappa
    t_r, h, a_ref = c.rolling_threshold, c.cusum_threshold, c.a_ref
    if k is None or n_min is None or clip is None or kappa is None or t_r is None or h is None or a_ref is None:
        return None
    params = Params(k, n_min, clip, kappa, t_r, h, a_ref)
    if policy_values:
        params = policies.policy_of(policy_values, {"clip": clip, "A_ref": a_ref})
    rows = conn.execute(KEPT_SCORES, {"session_pk": pk, "tag": release.tag, "runtime": release.runtime}).all()
    logodds = [r.logodds for r in rows]
    stat = session_stat(logodds, params)
    if stat.trigger is None:
        return None
    d = driving(logodds, params, stat.trigger)
    seqs = [r.seq for r in rows]
    return Activity(
        trigger=d.by,
        onset_seq=seqs[d.onset],
        trigger_seq=seqs[d.trigger],
        driving_seqs=sorted({seqs[i] for i in driving_pieces(logodds, d)}),
    )


def _trace_params(conn: Connection, pk: int, release: ReleaseRef) -> tuple[int, float, float | None]:
    """`(k, clip, kappa)` of the trace: those of the policy the session's latest score was judged under, so the
    plotted line is the statistic the alert fired on; the active calibration's when the score has no stored policy
    (the implicit Balanced) or the session has no score yet."""
    calibration = release.calibration
    k = calibration.k if calibration and calibration.k else DEFAULT_K
    clip = calibration.clip if calibration and calibration.clip else DEFAULT_CLIP
    kappa = calibration.kappa if calibration else None
    stored = conn.execute(
        text(
            'SELECT pol."values" AS v FROM session_scores ss JOIN policies pol ON pol.id = ss.policy_id'
            " WHERE ss.session_pk = :pk AND ss.model_tag = :tag AND ss.runtime = :runtime"
            " ORDER BY (ss.calibration_hash IS NOT DISTINCT FROM CAST(:calib AS text)) DESC, ss.updated_at DESC LIMIT 1"
        ),
        {"pk": pk, **ReleaseKey.of(release).params()},
    ).one_or_none()
    if stored is not None and stored.v:
        k, kappa = stored.v["k"], stored.v["kappa"]
    return k, clip, kappa


def get_strip(engine: Engine, pk: int) -> Strip:
    """Every typed line and `sh -c` command of the session as `(seq, band, trace)`, never text."""
    with engine.connect() as conn:
        release = load(conn)
        if conn.execute(text("SELECT 1 FROM sessions WHERE id = :pk"), {"pk": pk}).first() is None:
            raise SessionNotFoundError
        seqs = [
            r.seq
            for r in conn.execute(
                text("SELECT seq FROM events WHERE session_pk = :pk AND kind <> 'exec' ORDER BY seq LIMIT :limit"),
                {"pk": pk, "limit": STRIP_MAX + 1},
            )
        ]
        truncated = len(seqs) > STRIP_MAX
        seqs = seqs[:STRIP_MAX]
        if release is None:
            points = trace_points([], seqs, k=DEFAULT_K, clip=DEFAULT_CLIP, kappa=None)
            return Strip(
                items=[StripItem(seq=s, band="not_scored", trace=points[s]) for s in seqs], truncated=truncated
            )
        pieces = conn.execute(
            text(
                "SELECT e.seq, s.logodds FROM scores s JOIN events e ON e.id = s.event_id"
                " WHERE e.session_pk = :pk AND s.model_tag = :tag AND s.runtime = :runtime AND s.status = 'scored'"
                " ORDER BY e.seq, s.part"
            ),
            {"pk": pk, "tag": release.tag, "runtime": release.runtime},
        ).all()
        k, clip, kappa = _trace_params(conn, pk, release)
    thresholds = release.thresholds.commands if release.thresholds else None
    best: dict[int, float] = {}
    for p in pieces:
        best[p.seq] = max(p.logodds, best.get(p.seq, p.logodds))
    points = trace_points(((p.seq, p.logodds) for p in pieces), seqs, k=k, clip=clip, kappa=kappa)
    items = [
        StripItem(
            seq=s,
            band=BAND_OF_VERDICT.get(score_verdict(best[s], thresholds) if s in best else None, "not_scored"),
            trace=points[s],
        )
        for s in seqs
    ]
    return Strip(items=items, truncated=truncated)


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
    if row.nested:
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
                "SELECT e.id, e.seq, e.ts, e.kind, e.text, e.redactions, e.truncated, e.status,"
                " CASE WHEN n.session_pk = e.session_pk THEN n.seq END AS nested_in_seq,"
                " e.nested_in IS NOT NULL AS nested FROM events e LEFT JOIN events n ON n.id = e.nested_in"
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
            k, clip, kappa = _trace_params(conn, pk, release)
            pieces = conn.execute(
                text(
                    "SELECT e.seq, s.logodds FROM scores s JOIN events e ON e.id = s.event_id"
                    " WHERE e.session_pk = :pk AND e.seq <= :last AND s.model_tag = :tag AND s.runtime = :runtime"
                    " AND s.status = 'scored' ORDER BY e.seq, s.part"
                ),
                {"pk": pk, "last": page[-1].seq, **key},
            ).all()
            points = trace_points(
                ((p.seq, p.logodds) for p in pieces), [r.seq for r in page], k=k, clip=clip, kappa=kappa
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
    excluded = row.kind == "exec" or row.nested or row.status != "ok"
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
