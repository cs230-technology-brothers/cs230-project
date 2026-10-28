"""Host administration: create, enroll, revoke, rename and read. Shared by the routes and the `admin` CLI.

Each function runs in its own transaction and writes its audit row in it. Token values are returned to the caller
once and are not stored or logged; only their sha256 is.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg.errors
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import IntegrityError

from rogue_server.api.hosts.health import derive, state_of
from rogue_server.api.ingest.auth import audit, revoke_host_tokens
from rogue_server.api.ingest.store import active_release
from rogue_server.settings import Settings
from rogue_server.tokens import new_token


class NameTakenError(Exception):
    pass


class HostNotFoundError(Exception):
    pass


class HostDisabledError(Exception):
    pass


@dataclass(frozen=True)
class Actor:
    type: str
    id: str | None
    ip: str | None = None


@dataclass(frozen=True)
class Issued:
    host_id: str
    token: str
    expires_at: datetime


HOST_SQL = (
    "SELECT h.id, h.name, h.kind, h.status, h.created_at, h.last_seen_at, h.sensor_version, h.scrubber_version,"
    " h.capture_stats, h.clock_skew_s, h.late_redactions, h.unresolved_causes, h.scrub_timeouts,"
    " h.scrub_budget_refusals, now() AS db_now,"
    " (SELECT count(*) FROM sessions s WHERE s.host_id = h.id) AS n_sessions,"
    " (SELECT max(coalesce(s.last_event_at, s.started_at)) FROM sessions s WHERE s.host_id = h.id) AS last_session_at,"
    " (SELECT count(*) FROM alerts a JOIN sessions s ON s.id = a.session_pk"
    "   WHERE s.host_id = h.id AND a.status <> 'closed') AS open_alerts,"
    " EXISTS (SELECT 1 FROM host_tokens t WHERE t.host_id = h.id) AS ever_enrolled,"
    " coalesce((SELECT min(t.created_at) FROM host_tokens t WHERE t.host_id = h.id),"
    "   (SELECT min(b.received_at) FROM ingest_batches b WHERE b.host_id = h.id)) AS first_seen_at,"
    " ht.status AS ht_status, ht.expires_at AS ht_expires_at, et.status AS et_status, et.expires_at AS et_expires_at,"
    " g.id AS group_id, g.name AS group_name"
    " FROM hosts h"
    " LEFT JOIN host_group_members gm ON gm.host_id = h.id LEFT JOIN host_groups g ON g.id = gm.group_id"
    " LEFT JOIN LATERAL (SELECT CASE WHEN t.expires_at <= now() THEN 'expired' ELSE t.status END AS status,"
    "   t.expires_at FROM host_tokens t WHERE t.host_id = h.id AND t.status IN ('active', 'grace')"
    "   ORDER BY (t.status = 'active') DESC, t.created_at DESC LIMIT 1) ht ON true"
    " LEFT JOIN LATERAL (SELECT CASE WHEN e.expires_at <= now() THEN 'expired' ELSE e.status END AS status,"
    "   e.expires_at FROM enrollment_tokens e WHERE e.host_id = h.id AND e.status = 'unused'"
    "   ORDER BY e.created_at DESC LIMIT 1) et ON true"
)


def _row_to_host(row: Any, expected_scrubber: str) -> dict[str, Any]:
    host = {
        "id": str(row.id),
        "name": row.name,
        "kind": row.kind,
        "status": row.status,
        "created_at": row.created_at,
        "last_seen_at": row.last_seen_at,
        "sensor_version": row.sensor_version,
        "scrubber_version": row.scrubber_version,
        "capture_stats": row.capture_stats,
        "clock_skew_s": row.clock_skew_s,
        "late_redactions": row.late_redactions,
        "unresolved_causes": row.unresolved_causes,
        "scrub_timeouts": row.scrub_timeouts,
        "scrub_budget_refusals": row.scrub_budget_refusals,
        "host_token": {"status": row.ht_status or "none", "expires_at": row.ht_expires_at},
        "enrollment_token": {"status": row.et_status or "none", "expires_at": row.et_expires_at},
        "n_sessions": row.n_sessions,
        "last_session_at": row.last_session_at,
        "open_alerts": row.open_alerts,
        "ever_enrolled": row.ever_enrolled,
        "first_seen_at": row.first_seen_at,
        "group": {"id": row.group_id, "name": row.group_name} if row.group_id is not None else None,
    }
    host["health"] = derive(host, expected_scrubber=expected_scrubber, now=row.db_now)
    host["state"], host["cause"] = state_of(host, host["health"], now=row.db_now)
    del host["ever_enrolled"]
    return host


def list_hosts(
    engine: Engine, settings: Settings, after: str | None, limit: int
) -> tuple[list[dict[str, Any]], str | None]:
    with engine.connect() as conn:
        expected = active_release(conn, settings).scrubber_version
        rows = conn.execute(
            text(f"{HOST_SQL} WHERE (CAST(:after AS text) IS NULL OR h.name > :after) ORDER BY h.name LIMIT :limit"),
            {"after": after, "limit": limit + 1},
        ).all()
    items = [_row_to_host(r, expected) for r in rows[:limit]]
    return items, (items[-1]["name"] if len(rows) > limit else None)


def get_host(engine: Engine, settings: Settings, host_id: str) -> dict[str, Any]:
    with engine.connect() as conn:
        expected = active_release(conn, settings).scrubber_version
        row = conn.execute(text(f"{HOST_SQL} WHERE h.id = :id"), {"id": host_id}).one_or_none()
    if row is None:
        raise HostNotFoundError
    return _row_to_host(row, expected)


def _issue(conn: Connection, host_id: str, settings: Settings) -> Issued:
    """A new enrollment token; the host's earlier unused ones stop working."""
    conn.execute(
        text("UPDATE enrollment_tokens SET status = 'revoked' WHERE host_id = :host AND status = 'unused'"),
        {"host": host_id},
    )
    token, token_id, digest = new_token("rge")
    expires = conn.execute(
        text(
            "INSERT INTO enrollment_tokens (id, host_id, secret_sha256, expires_at)"
            " VALUES (:id, :host, :digest, now() + make_interval(hours => :ttl)) RETURNING expires_at"
        ),
        {"id": token_id, "host": host_id, "digest": digest, "ttl": settings.rogue_enrollment_ttl_hours},
    ).scalar_one()
    return Issued(host_id=host_id, token=token, expires_at=expires)


def _audit(conn: Connection, action: str, actor: Actor, host_id: str, detail: dict[str, Any] | None = None) -> None:
    audit(
        conn,
        action,
        actor_type=actor.type,
        actor_id=actor.id,
        target_type="host",
        target_id=host_id,
        ip=actor.ip,
        detail=detail,
    )


def create_host(engine: Engine, settings: Settings, name: str, actor: Actor) -> Issued:
    try:
        with engine.begin() as conn:
            host_id = str(
                conn.execute(
                    text("INSERT INTO hosts (name, kind) VALUES (:name, 'sensor') RETURNING id"), {"name": name}
                ).scalar_one()
            )
            issued = _issue(conn, host_id, settings)
            _audit(conn, "host.created", actor, host_id)
            _audit(conn, "enrollment.issued", actor, host_id)
    except IntegrityError as exc:
        if isinstance(exc.orig, psycopg.errors.UniqueViolation):
            raise NameTakenError from None
        raise
    return issued


def issue_enrollment(engine: Engine, settings: Settings, host_id: str, actor: Actor) -> Issued:
    with engine.begin() as conn:
        status = conn.execute(
            text("SELECT status FROM hosts WHERE id = :id FOR UPDATE"), {"id": host_id}
        ).scalar_one_or_none()
        if status is None:
            raise HostNotFoundError
        if status == "disabled":
            raise HostDisabledError
        issued = _issue(conn, host_id, settings)
        _audit(conn, "enrollment.issued", actor, host_id)
    return issued


def revoke_host(engine: Engine, host_id: str, actor: Actor) -> dict[str, int]:
    """Revoke every host token and unused enrollment token. An active host goes back to `pending` (re-enroll it)."""
    with engine.begin() as conn:
        if conn.execute(text("SELECT 1 FROM hosts WHERE id = :id FOR UPDATE"), {"id": host_id}).first() is None:
            raise HostNotFoundError
        tokens = revoke_host_tokens(conn, host_id)
        enrollments = conn.execute(
            text("UPDATE enrollment_tokens SET status = 'revoked' WHERE host_id = :host AND status = 'unused'"),
            {"host": host_id},
        ).rowcount
        conn.execute(text("UPDATE hosts SET status = 'pending' WHERE id = :id AND status = 'active'"), {"id": host_id})
        _audit(conn, "host.revoked", actor, host_id, {"host_tokens": tokens, "enrollment_tokens": enrollments})
    return {"host_tokens": tokens, "enrollment_tokens": enrollments}


def rename_host(engine: Engine, host_id: str, name: str, actor: Actor) -> None:
    try:
        with engine.begin() as conn:
            old = conn.execute(
                text(
                    "UPDATE hosts h SET name = :name FROM (SELECT name FROM hosts WHERE id = :id FOR UPDATE) o"
                    " WHERE h.id = :id RETURNING o.name"
                ),
                {"name": name, "id": host_id},
            ).scalar_one_or_none()
            if old is None:
                raise HostNotFoundError
            _audit(conn, "host.updated", actor, host_id, {"fields": ["name"], "old_name": old, "new_name": name})
    except IntegrityError as exc:
        if isinstance(exc.orig, psycopg.errors.UniqueViolation):
            raise NameTakenError from None
        raise
