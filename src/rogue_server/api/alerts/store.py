"""Alert read and triage queries. Each triage call is one transaction: the alert row is locked, the change, its
`alert_events` row and its audit entry commit together. Audit details carry no note text."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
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
)
from rogue_server.api.ingest.auth import audit
from rogue_server.api.release import ReleaseRef, load
from rogue_server.api.sessions import store as sessions
from rogue_server.api.sessions.schema import SessionSummary
from rogue_server.api.shared import PolicyRef, severity_rank

TRANSITIONS = {("new", "triaged"), ("new", "closed"), ("triaged", "closed"), ("closed", "triaged")}


class AlertNotFoundError(Exception):
    pass


class InvalidTransitionError(Exception):
    pass


@dataclass(frozen=True)
class Actor:
    user_id: str
    ip: str | None


ALERT_COLUMNS = f"""
    {sessions.COLUMNS}, a.closed_severity, a.calibration_hash AS alert_calibration_hash, a.snapshot,
    {severity_rank("a.severity")} AS sev_rank
"""
FROM_ALERTS = f"FROM alerts a JOIN sessions s ON s.id = a.session_pk {sessions.JOINS}"


def _item(conn: Connection, row: Any, release: ReleaseRef | None) -> dict[str, Any]:
    signal = heuristic.for_sessions(conn, [row.id])[row.id]
    return _fields(row, SessionSummary(**sessions.summary_fields(row, signal, release)))


def _fields(row: Any, session: SessionSummary) -> dict[str, Any]:
    return {
        "id": row.alert_id,
        "status": row.alert_status,
        "severity": row.alert_severity,
        "closed_severity": row.closed_severity,
        "trigger": row.alert_trigger,
        "trigger_seq": row.alert_trigger_seq,
        "calibration_hash": row.alert_calibration_hash,
        "opened_at": row.alert_opened_at,
        "updated_at": row.alert_updated_at,
        "closed_at": row.alert_closed_at,
        "session": session,
    }


def list_alerts(engine: Engine, *, statuses: Sequence[str] | None, after: str | None, limit: int) -> AlertPage:
    where = ["true"]
    params: dict[str, Any] = {"recent": sessions.RECENT, "limit": limit + 1}
    if statuses:
        where.append("a.status = ANY(:statuses)")
        params["statuses"] = statuses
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
    items = [AlertItem(**_fields(r, s)) for r, s in zip(page, summaries, strict=True)]
    last = page[-1] if page else None
    more = None
    if last is not None and len(rows) > limit:
        more = cursor.encode(last.sev_rank, last.alert_opened_at.isoformat(), str(last.alert_id))
    return AlertPage(items=items, next_cursor=more, new_count=new_count, release=release)


def _snapshot(raw: Any) -> AlertSnapshot:
    try:
        return AlertSnapshot.model_validate(raw)
    except ValidationError:
        return AlertSnapshot()


def _policy(snapshot: AlertSnapshot) -> PolicyRef | None:
    """The policy the worker applied when it last updated the alert; null for an alert from before policies."""
    if snapshot.policy_name is None or snapshot.policy_preset is None:
        return None
    kind = "advanced" if snapshot.policy_preset == "advanced" else "preset"
    return PolicyRef(name=snapshot.policy_name, version=snapshot.policy_version, kind=kind)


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
        policy=_policy(snapshot),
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
        text("SELECT id, status, severity, session_pk FROM alerts WHERE id = :id FOR UPDATE"), {"id": alert_id}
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
