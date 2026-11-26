"""Alert read and triage queries. Each triage call is one transaction: the alert row is locked, the change, its
`alert_events` row and its audit entry commit together. Audit details carry no note text."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Connection, Engine, text

from rogue_server.api import cursor, heuristic
from rogue_server.api.alerts.schema import (
    AlertDetail,
    AlertHistoryEntry,
    AlertItem,
    AlertPage,
    AlertSnapshot,
    AssigneeRef,
    BulkAssign,
    BulkClose,
    BulkFailure,
    BulkItemResult,
    BulkResult,
    BulkStartReview,
    OpenAlertCounts,
    SeverityCounts,
    StatusCounts,
)
from rogue_server.api.ingest.auth import audit
from rogue_server.api.release import ReleaseRef, load
from rogue_server.api.sessions import store as sessions
from rogue_server.api.sessions.schema import SessionSummary
from rogue_server.api.shared import AlertStatus, PolicyRef, SuppressionRef, alert_title, severity_rank

TRANSITIONS = {("new", "triaged"), ("new", "closed"), ("triaged", "closed"), ("closed", "triaged")}


class AlertNotFoundError(Exception):
    pass


class InvalidTransitionError(Exception):
    pass


class InvalidAssigneeError(Exception):
    """The user does not exist or is disabled."""


class BulkFailedError(Exception):
    def __init__(self, failures: list[BulkFailure]) -> None:
        super().__init__("bulk triage failed")
        self.failures = failures


@dataclass(frozen=True)
class Actor:
    user_id: str
    ip: str | None


ALERT_COLUMNS = f"""
    {sessions.COLUMNS}, a.closed_severity, a.calibration_hash AS alert_calibration_hash, a.snapshot,
    a.assignee_id, asg.email AS assignee_email,
    {severity_rank("a.severity")} AS sev_rank
"""
FROM_ALERTS = (
    f"FROM alerts a JOIN sessions s ON s.id = a.session_pk {sessions.JOINS}"
    " LEFT JOIN users asg ON asg.id = a.assignee_id"
)


def _item(conn: Connection, row: Any, release: ReleaseRef | None) -> dict[str, Any]:
    signal = heuristic.for_sessions(conn, [row.id])[row.id]
    return _fields(row, SessionSummary(**sessions.summary_fields(row, signal, release)))


def _assignee_ref(user_id: Any, email: str | None) -> AssigneeRef | None:
    return None if user_id is None else AssigneeRef(id=user_id, email=email or "")


def _fields(row: Any, session: SessionSummary) -> dict[str, Any]:
    return {
        "id": row.alert_id,
        "title": alert_title(session.host.name),
        "status": row.alert_status,
        "severity": row.alert_severity,
        "closed_severity": row.closed_severity,
        "trigger": row.alert_trigger,
        "trigger_seq": row.alert_trigger_seq,
        "calibration_hash": row.alert_calibration_hash,
        "opened_at": row.alert_opened_at,
        "updated_at": row.alert_updated_at,
        "closed_at": row.alert_closed_at,
        "assignee": _assignee_ref(row.assignee_id, row.assignee_email),
        "session": session,
    }


UID_QUERY = re.compile(r"(?:uid\s*)?(\d{1,9})", re.IGNORECASE)


def search_clause(q: str | None, params: dict[str, Any]) -> str | None:
    """SQL for the `q` search (needs the `hosts h` and `sessions s` aliases): the host name contains it, or the
    session's user id is it (`1000` or `uid 1000`). The user name is a keyed hash, so it can't be searched."""
    q = (q or "").strip()
    if not q:
        return None
    params["q_like"] = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    uid = UID_QUERY.fullmatch(q)
    params["q_uid"] = int(uid.group(1)) if uid else None
    return "(h.name ILIKE :q_like ESCAPE '\\' OR s.uid = :q_uid)"


def counts(conn: Connection, *, q: str | None = None, include_test: bool = True) -> OpenAlertCounts:
    """Open alerts by severity and status; `include_test` false leaves out replay hosts."""
    where = ["a.status IN ('new', 'triaged')"]
    params: dict[str, Any] = {}
    if not include_test:
        where.append("h.kind <> 'replay'")
    search = search_clause(q, params)
    if search:
        where.append(search)
    rows = conn.execute(
        text(
            "SELECT a.severity, a.status, count(*) AS n FROM alerts a JOIN sessions s ON s.id = a.session_pk"
            f" JOIN hosts h ON h.id = s.host_id WHERE {' AND '.join(where)} GROUP BY a.severity, a.status"
        ),
        params,
    ).all()
    severity = {name: 0 for name in SeverityCounts.model_fields}
    status = {name: 0 for name in StatusCounts.model_fields}
    for row in rows:
        severity[row.severity] += row.n
        status[row.status] += row.n
    return OpenAlertCounts(
        total=sum(status.values()), severity=SeverityCounts(**severity), status=StatusCounts(**status)
    )


def list_alerts(
    engine: Engine,
    *,
    statuses: Sequence[str] | None,
    severities: Sequence[str] | None = None,
    q: str | None = None,
    assignee: str | None = None,
    me: str | None = None,
    after: str | None,
    limit: int,
) -> AlertPage:
    """`assignee` is `me` (the caller, `me`), `none` (unassigned) or a user id."""
    where = ["true"]
    params: dict[str, Any] = {"recent": sessions.RECENT, "limit": limit + 1}
    if statuses:
        where.append("a.status = ANY(:statuses)")
        params["statuses"] = statuses
    if severities:
        where.append("a.severity = ANY(:severities)")
        params["severities"] = list(severities)
    search = search_clause(q, params)
    if search:
        where.append(search)
    if assignee == "none":
        where.append("a.assignee_id IS NULL")
    elif assignee is not None:
        where.append("a.assignee_id = :assignee")
        params["assignee"] = me if assignee == "me" else assignee
    if after is not None:
        rank, at, alert_id = cursor.decode(after, cursor.integer, cursor.timestamp, cursor.uuid)
        where.append(f"({severity_rank('a.severity')}, a.opened_at, a.id) < (:after_rank, :after_at, :after_id)")
        params |= {"after_rank": rank, "after_at": at, "after_id": alert_id}
    with engine.connect() as conn:
        release = load(conn)
        rows = conn.execute(
            text(
                f"SELECT {ALERT_COLUMNS} {FROM_ALERTS} WHERE {' AND '.join(where)}"
                " ORDER BY sev_rank DESC, a.opened_at DESC, a.id DESC LIMIT :limit"
            ),
            {**params, **sessions.ReleaseKey.of(release).params()},
        ).all()
        page = rows[:limit]
        summaries = sessions.summaries(conn, page, release)
        new_count = conn.execute(text("SELECT count(*) FROM alerts WHERE status = 'new'")).scalar_one()
        open_counts = counts(conn, q=q)
    items = [AlertItem(**_fields(r, s)) for r, s in zip(page, summaries, strict=True)]
    last = page[-1] if page else None
    more = None
    if last is not None and len(rows) > limit:
        more = cursor.encode(last.sev_rank, last.alert_opened_at.isoformat(), str(last.alert_id))
    return AlertPage(items=items, next_cursor=more, new_count=new_count, counts=open_counts, release=release)


def _snapshot(raw: Any) -> AlertSnapshot:
    try:
        return AlertSnapshot.model_validate(raw)
    except ValidationError:
        return AlertSnapshot()


def _policy(raw: Any) -> PolicyRef | None:
    """The policy the worker applied when it last updated the alert. An alert from before policies has none
    stored and was raised by the calibration's own rule, so it reports the implicit Balanced; null for an
    unreadable snapshot."""
    try:
        snapshot = AlertSnapshot.model_validate(raw)
    except ValidationError:
        return None
    if snapshot.policy_name is None and snapshot.policy_preset is None:
        return PolicyRef(name="Balanced", version=None, kind="preset")
    if snapshot.policy_name is None or snapshot.policy_preset is None:
        return None
    kind = "advanced" if snapshot.policy_preset == "advanced" else "preset"
    return PolicyRef(name=snapshot.policy_name, version=snapshot.policy_version, kind=kind)


def _suppressed_by(raw: Any) -> SuppressionRef | None:
    mark = raw.get("suppressed_by") if isinstance(raw, dict) else None
    try:
        return (
            SuppressionRef.model_validate({"id": mark["id"], "name": mark["name"]}) if isinstance(mark, dict) else None
        )
    except (KeyError, ValidationError):
        return None


def get_alert(engine: Engine, alert_id: UUID) -> AlertDetail:
    with engine.connect() as conn:
        release = load(conn)
        row = conn.execute(
            text(f"SELECT {ALERT_COLUMNS} {FROM_ALERTS} WHERE a.id = :id"),
            {"id": alert_id, "recent": sessions.RECENT, **sessions.ReleaseKey.of(release).params()},
        ).one_or_none()
        if row is None:
            raise AlertNotFoundError
        history = conn.execute(
            text(
                "SELECT ae.id, ae.kind, u.email AS actor_email, ae.data, ae.note, ae.created_at FROM alert_events ae"
                " LEFT JOIN users u ON u.id = ae.actor_user_id WHERE ae.alert_id = :id ORDER BY ae.created_at, ae.id"
            ),
            {"id": alert_id},
        ).all()
        fields = _item(conn, row, release)
    snapshot = _snapshot(row.snapshot)
    return AlertDetail(
        **fields,
        policy=_policy(row.snapshot),
        suppressed_by=_suppressed_by(row.snapshot),
        snapshot=snapshot,
        history=[
            AlertHistoryEntry(
                id=h.id,
                kind=h.kind,
                actor_email=h.actor_email,
                data={k: v for k, v in h.data.items() if v is None or isinstance(v, str | int | float | bool)},
                note=h.note,
                created_at=h.created_at,
            )
            for h in history
        ],
    )


def _lock(conn: Connection, alert_id: UUID) -> Any:
    row = conn.execute(
        text(
            "SELECT a.id, a.status, a.severity, a.session_pk, a.assignee_id, u.email AS assignee_email FROM alerts a"
            " LEFT JOIN users u ON u.id = a.assignee_id WHERE a.id = :id FOR UPDATE OF a"
        ),
        {"id": alert_id},
    ).one_or_none()
    if row is None:
        raise AlertNotFoundError
    return row


def _event(conn: Connection, alert_id: UUID, kind: str, actor: Actor, data: dict[str, Any], note: str | None) -> None:
    conn.execute(
        text(
            "INSERT INTO alert_events (alert_id, kind, actor_user_id, data, note)"
            " VALUES (:alert, :kind, :user, CAST(:data AS jsonb), :note)"
        ),
        {"alert": alert_id, "kind": kind, "user": actor.user_id, "data": json.dumps(data), "note": note},
    )


def _audit(conn: Connection, action: str, alert_id: UUID, actor: Actor, detail: dict[str, Any]) -> None:
    audit(
        conn,
        action,
        actor_type="user",
        actor_id=actor.user_id,
        target_type="alert",
        target_id=str(alert_id),
        ip=actor.ip,
        detail=detail,
    )


def set_status(engine: Engine, alert_id: UUID, status: str, actor: Actor) -> AlertDetail:
    """new -> triaged, any open state -> closed, and closed -> triaged (an analyst's reopen). The worker also reopens
    a closed alert, as `new`, when its severity rises above the closing level."""
    with engine.begin() as conn:
        row = _lock(conn, alert_id)
        if (row.status, status) not in TRANSITIONS:
            raise InvalidTransitionError
        conn.execute(
            text(
                "UPDATE alerts SET status = :status, updated_at = now(),"
                " closed_at = CASE WHEN :status = 'closed' THEN now()"
                " WHEN :status = 'triaged' THEN NULL ELSE closed_at END,"
                " closed_severity = CASE WHEN :status = 'closed' THEN severity ELSE closed_severity END"
                " WHERE id = :id"
            ),
            {"id": alert_id, "status": status},
        )
        detail = {"from": row.status, "to": status}
        _event(conn, alert_id, "status", actor, detail, None)
        _audit(conn, "alert.reopen" if row.status == "closed" else "alert.status", alert_id, actor, detail)
    return get_alert(engine, alert_id)


def set_verdict(engine: Engine, alert_id: UUID, verdict: str, actor: Actor) -> AlertDetail:
    """Sets `sessions.verdict` (also the export label), independent of the alert's status."""
    with engine.begin() as conn:
        row = _lock(conn, alert_id)
        previous = conn.execute(
            text("SELECT verdict FROM sessions WHERE id = :pk FOR NO KEY UPDATE"), {"pk": row.session_pk}
        ).scalar_one()
        if previous != verdict:
            conn.execute(
                text("UPDATE sessions SET verdict = :verdict WHERE id = :pk"),
                {"verdict": verdict, "pk": row.session_pk},
            )
            detail = {"verdict": verdict, "previous": previous}
            _event(conn, alert_id, "verdict", actor, detail, None)
            _audit(conn, "alert.verdict", alert_id, actor, detail)
    return get_alert(engine, alert_id)


def add_note(engine: Engine, alert_id: UUID, note: str, actor: Actor) -> AlertDetail:
    with engine.begin() as conn:
        _lock(conn, alert_id)
        _event(conn, alert_id, "note", actor, {}, note)
        _audit(conn, "alert.note", alert_id, actor, {"length": len(note)})
    return get_alert(engine, alert_id)


def _active_user(conn: Connection, user_id: UUID) -> str:
    """The email of an active user, locked so it cannot be disabled before the assignment commits."""
    email = conn.execute(
        text("SELECT email FROM users WHERE id = :id AND NOT disabled FOR SHARE"), {"id": user_id}
    ).scalar_one_or_none()
    if email is None:
        raise InvalidAssigneeError
    return email


def set_assignee(engine: Engine, alert_id: UUID, user_id: UUID | None, actor: Actor) -> AlertDetail:
    """Assigns the alert to an active user, or clears the assignee. Assigning who already holds it writes nothing."""
    with engine.begin() as conn:
        row = _lock(conn, alert_id)
        email = None if user_id is None else _active_user(conn, user_id)
        if row.assignee_id != user_id:
            conn.execute(
                text("UPDATE alerts SET assignee_id = :user, updated_at = now() WHERE id = :id"),
                {"user": user_id, "id": alert_id},
            )
            detail = {"from": row.assignee_email, "to": email}
            _event(conn, alert_id, "assignee", actor, detail, None)
            _audit(conn, "alert.assigned", alert_id, actor, detail)
    return get_alert(engine, alert_id)


BulkAction = BulkStartReview | BulkClose | BulkAssign
BULK_LOCK = """
    SELECT a.id, a.status, a.severity, a.session_pk, a.assignee_id, u.email AS assignee_email, s.verdict
    FROM alerts a JOIN sessions s ON s.id = a.session_pk LEFT JOIN users u ON u.id = a.assignee_id
    WHERE a.id = ANY(:ids) ORDER BY a.id FOR UPDATE OF a FOR NO KEY UPDATE OF s
"""


def bulk(engine: Engine, body: BulkAction, actor: Actor) -> BulkResult:
    """One transaction for the whole request. Every alert is checked against TRANSITIONS before anything is written,
    so one that cannot take the action fails them all (`BulkFailedError`). Each alert gets one event; the audit log
    gets one row for the request, with the ids but no note text, plus an `alert.reopen` row for each closed alert a
    `start_review` reopens (as the single-alert path does)."""
    targets: dict[str, Literal["triaged", "closed"]] = {"start_review": "triaged", "close": "closed"}
    target = targets.get(body.action)
    with engine.begin() as conn:
        email = None
        if isinstance(body, BulkAssign) and body.user_id is not None:
            email = _active_user(conn, body.user_id)
        locked = {r.id: r for r in conn.execute(text(BULK_LOCK), {"ids": body.ids})}
        failures = [
            BulkFailure(id=i, error="not_found") if i not in locked else BulkFailure(id=i, error="invalid_transition")
            for i in body.ids
            if i not in locked or (target is not None and (locked[i].status, target) not in TRANSITIONS)
        ]
        if failures:
            raise BulkFailedError(failures)
        results = []
        for alert_id in body.ids:
            row = locked[alert_id]
            status, assignee, changed = (
                cast(AlertStatus, row.status),
                _assignee_ref(row.assignee_id, row.assignee_email),
                True,
            )
            if isinstance(body, BulkAssign):
                changed = row.assignee_id != body.user_id
                assignee = None if body.user_id is None else AssigneeRef(id=body.user_id, email=email or "")
                if changed:
                    conn.execute(
                        text("UPDATE alerts SET assignee_id = :user, updated_at = now() WHERE id = :id"),
                        {"user": body.user_id, "id": alert_id},
                    )
                    _event(
                        conn,
                        alert_id,
                        "assignee",
                        actor,
                        {"from": row.assignee_email, "to": email, "bulk": True},
                        body.note,
                    )
            else:
                status = target or row.status
                conn.execute(
                    text(
                        "UPDATE alerts SET status = :status, updated_at = now(),"
                        " closed_at = CASE WHEN :status = 'closed' THEN now() ELSE NULL END,"
                        " closed_severity = CASE WHEN :status = 'closed' THEN severity ELSE closed_severity END"
                        " WHERE id = :id"
                    ),
                    {"status": status, "id": alert_id},
                )
                detail: dict[str, Any] = {"from": row.status, "to": status, "bulk": True}
                reopened = row.status == "closed" and status == "triaged"
                if reopened:
                    detail["reopened"] = True
                    _audit(conn, "alert.reopen", alert_id, actor, {"from": "closed", "to": "triaged", "bulk": True})
                if isinstance(body, BulkClose):
                    conn.execute(
                        text("UPDATE sessions SET verdict = :verdict WHERE id = :pk"),
                        {"verdict": body.verdict, "pk": row.session_pk},
                    )
                    detail |= {"verdict": body.verdict, "previous": row.verdict}
                _event(conn, alert_id, "status", actor, detail, body.note)
            results.append(BulkItemResult(id=alert_id, status=status, assignee=assignee, changed=changed))
        summary: dict[str, Any] = {"action": body.action, "total": len(body.ids), "ids": [str(i) for i in body.ids]}
        if isinstance(body, BulkClose):
            summary["verdict"] = body.verdict
        if isinstance(body, BulkAssign):
            summary["to"] = email
        if body.note is not None:
            summary["length"] = len(body.note)
        audit(
            conn,
            "alert.bulk",
            actor_type="user",
            actor_id=actor.user_id,
            target_type="alert",
            target_id=None,
            ip=actor.ip,
            detail=summary,
        )
    return BulkResult(results=results)
