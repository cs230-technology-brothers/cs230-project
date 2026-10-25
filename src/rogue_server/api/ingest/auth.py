"""Host authentication, enrollment and rotation (ADR 0005). Each function runs in its own transactions.

Every failure to authenticate is the same 401: a probe cannot tell an unknown id from a wrong secret, an expired
token or a revoked one. Secrets are compared as sha256 digests in constant time. Nothing here logs a token or a
digest; ids appear only in the audit log.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import Connection, Engine, text

from rogue_server.api.ingest.errors import retry_later, unauthorized
from rogue_server.settings import Settings
from rogue_server.tokens import ParsedToken, digests_equal, new_token

ENROLL_PER_IP_HOUR = 10
ROTATE_PER_HOST_HOUR = 5


@dataclass(frozen=True)
class HostAuth:
    host_id: str
    token_id: str
    kind: str


def audit(
    conn: Connection,
    action: str,
    *,
    actor_type: str,
    actor_id: str | None,
    target_type: str | None,
    target_id: str | None,
    ip: str | None,
    detail: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        text(
            "INSERT INTO audit_log (actor_type, actor_id, action, target_type, target_id, ip, detail)"
            " VALUES (:actor_type, :actor_id, :action, :target_type, :target_id, :ip, CAST(:detail AS jsonb))"
        ),
        {
            "actor_type": actor_type,
            "actor_id": actor_id,
            "action": action,
            "target_type": target_type,
            "target_id": target_id,
            "ip": ip,
            "detail": json.dumps(detail or {}),
        },
    )


def count_hits(
    engine: Engine, key: str, hits: int = 1, *, window: Literal["hour", "minute"] = "hour"
) -> tuple[int, int]:
    """Add `hits` to the current fixed window (committed on its own): (hits now, seconds until the window ends)."""
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "INSERT INTO rate_limits (key, window_start, hits) VALUES (:key, date_trunc(:unit, now()), :hits)"
                " ON CONFLICT (key, window_start) DO UPDATE SET hits = rate_limits.hits + :hits"
                " RETURNING hits,"
                " CAST(EXTRACT(EPOCH FROM date_trunc(:unit, now()) + make_interval(secs => :secs) - now()) AS int)"
            ),
            {"key": key, "hits": hits, "unit": window, "secs": 3600 if window == "hour" else 60},
        ).one()
    return row[0], row[1]


def hit_rate_limit(
    engine: Engine, key: str, limit: int, hits: int = 1, *, window: Literal["hour", "minute"] = "hour"
) -> None:
    """Count `hits` in the current fixed window and raise 429 above `limit`."""
    total, wait = count_hits(engine, key, hits, window=window)
    if total > limit:
        raise retry_later(429, "rate_limited", wait)


def revoke_host_tokens(conn: Connection, host_id: str) -> int:
    """Revoke every live token of the host; returns how many were."""
    return conn.execute(
        text("UPDATE host_tokens SET status = 'revoked' WHERE host_id = :host AND status <> 'revoked'"),
        {"host": host_id},
    ).rowcount


def _theft(conn: Connection, host_id: str, token_id: str, ip: str | None, reason: str) -> None:
    """A token that was already replaced is back: revoke the whole chain and make the host re-enroll."""
    revoke_host_tokens(conn, host_id)
    conn.execute(text("UPDATE hosts SET status = 'pending' WHERE id = :host AND status = 'active'"), {"host": host_id})
    audit(
        conn,
        "token.theft_suspected",
        actor_type="host",
        actor_id=host_id,
        target_type="host_token",
        target_id=token_id,
        ip=ip,
        detail={"reason": reason},
    )


def authenticate_host(engine: Engine, parsed: ParsedToken | None, ip: str | None) -> HostAuth:
    if parsed is None or parsed.kind != "rgh":
        digests_equal(None, b"\x00" * 32)
        raise unauthorized()
    stolen = False
    result: HostAuth | None = None
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT t.host_id, t.secret_sha256, t.status, t.expires_at > now() AS live,"
                " COALESCE(t.grace_until > now(), false) AS in_grace, h.status AS host_status, h.kind"
                " FROM host_tokens t JOIN hosts h ON h.id = t.host_id WHERE t.id = :id FOR UPDATE OF t"
            ),
            {"id": parsed.id},
        ).one_or_none()
        matches = digests_equal(row.secret_sha256 if row is not None else None, parsed.digest)
        if row is not None and matches and row.live and row.host_status == "active" and row.status != "revoked":
            host_id = str(row.host_id)
            if row.status == "grace" and not row.in_grace:
                conn.execute(text("UPDATE host_tokens SET status = 'revoked' WHERE id = :id"), {"id": parsed.id})
            elif row.status == "grace" and _successor_used(conn, parsed.id):
                _theft(conn, host_id, parsed.id, ip, "replaced token used after its successor")
                stolen = True
            else:
                conn.execute(text("UPDATE host_tokens SET last_used_at = now() WHERE id = :id"), {"id": parsed.id})
                result = HostAuth(host_id=host_id, token_id=parsed.id, kind=row.kind)
    if result is None or stolen:
        raise unauthorized()
    return result


def _successor_used(conn: Connection, token_id: str) -> bool:
    return bool(
        conn.execute(
            text("SELECT EXISTS (SELECT 1 FROM host_tokens WHERE predecessor_id = :id AND last_used_at IS NOT NULL)"),
            {"id": token_id},
        ).scalar()
    )


def _issue_token(
    conn: Connection, host_id: str, settings: Settings, *, predecessor: str | None, rotation_id: str | None
) -> dict[str, Any]:
    token, token_id, digest = new_token("rgh")
    created, expires = conn.execute(
        text(
            "INSERT INTO host_tokens (id, host_id, secret_sha256, status, expires_at, predecessor_id, rotation_id)"
            " VALUES (:id, :host, :digest, 'active', now() + make_interval(days => :ttl), :pred, :rotation)"
            " RETURNING created_at, expires_at"
        ),
        {
            "id": token_id,
            "host": host_id,
            "digest": digest,
            "ttl": settings.rogue_host_token_ttl_days,
            "pred": predecessor,
            "rotation": rotation_id,
        },
    ).one()
    return {
        "host_token": token,
        "expires_at": expires,
        "rotate_after": created + (expires - created) * 2 / 3,
        "token_id": token_id,
    }


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _token_response(host_id: str, issued: dict[str, Any]) -> dict[str, str]:
    return {
        "host_id": host_id,
        "host_token": issued["host_token"],
        "expires_at": _iso(issued["expires_at"]),
        "rotate_after": _iso(issued["rotate_after"]),
    }


def enroll(
    engine: Engine, parsed: ParsedToken | None, sensor_version: str, ip: str | None, settings: Settings
) -> dict[str, str]:
    """Consume a single-use enrollment token and issue the host's first token. Failures count double per IP."""
    key = f"enroll:{ip or 'unknown'}"
    hit_rate_limit(engine, key, ENROLL_PER_IP_HOUR)
    response: dict[str, str] | None = None
    with engine.begin() as conn:
        row = (
            conn.execute(
                text(
                    "SELECT e.host_id, e.secret_sha256, e.status, e.expires_at > now() AS live, h.status AS host_status"
                    " FROM enrollment_tokens e JOIN hosts h ON h.id = e.host_id WHERE e.id = :id FOR UPDATE OF e"
                ),
                {"id": parsed.id if parsed is not None and parsed.kind == "rge" else ""},
            ).one_or_none()
            if parsed is not None
            else None
        )
        digest = parsed.digest if parsed is not None else b"\x00" * 32
        matches = digests_equal(row.secret_sha256 if row is not None else None, digest)
        if (
            row is not None
            and parsed is not None
            and matches
            and row.status == "unused"
            and row.live
            and row.host_status != "disabled"
        ):
            host_id = str(row.host_id)
            conn.execute(
                text("UPDATE enrollment_tokens SET status = 'used', used_at = now() WHERE id = :id"),
                {"id": parsed.id},
            )
            revoke_host_tokens(conn, host_id)
            conn.execute(
                text(
                    "UPDATE hosts SET status = 'active', sensor_version = :version, last_ip = :ip,"
                    " last_seen_at = now() WHERE id = :host"
                ),
                {"version": sensor_version, "ip": ip, "host": host_id},
            )
            issued = _issue_token(conn, host_id, settings, predecessor=None, rotation_id=None)
            audit(
                conn,
                "host.enrolled",
                actor_type="host",
                actor_id=host_id,
                target_type="host",
                target_id=host_id,
                ip=ip,
                detail={"sensor_version": sensor_version},
            )
            response = _token_response(host_id, issued)
    if response is None:
        hit_rate_limit(engine, key, ENROLL_PER_IP_HOUR)  # a failure costs two hits
        raise unauthorized()
    return response


def rotate(engine: Engine, auth: HostAuth, rotation_id: str, ip: str | None, settings: Settings) -> dict[str, str]:
    """Swap the token. The old one stays valid for the grace window so a lost response can be retried with the same
    `rotation_id`; any other use of it once the new token was used is theft (ADR 0005)."""
    hit_rate_limit(engine, f"rotate:{auth.host_id}", ROTATE_PER_HOST_HOUR)
    response: dict[str, str] | None = None
    with engine.begin() as conn:
        host = conn.execute(
            text("SELECT status, last_ip FROM hosts WHERE id = :host FOR UPDATE"), {"host": auth.host_id}
        ).one()
        token = conn.execute(
            text(
                "SELECT status, expires_at > now() AS live, COALESCE(grace_until > now(), false) AS in_grace"
                " FROM host_tokens WHERE id = :id FOR UPDATE"
            ),
            {"id": auth.token_id},
        ).one()
        usable = (
            host.status == "active"
            and token.live
            and (token.status == "active" or (token.status == "grace" and token.in_grace))
        )
        if usable and token.status == "grace":
            successors = conn.execute(
                text("SELECT id, rotation_id, last_used_at FROM host_tokens WHERE predecessor_id = :id"),
                {"id": auth.token_id},
            ).all()
            retry = [s for s in successors if s.rotation_id == rotation_id and s.last_used_at is None]
            if retry and all(s.last_used_at is None for s in successors):
                conn.execute(
                    text("UPDATE host_tokens SET status = 'revoked' WHERE predecessor_id = :id"), {"id": auth.token_id}
                )
                issued = _issue_token(conn, auth.host_id, settings, predecessor=auth.token_id, rotation_id=rotation_id)
            else:
                _theft(conn, auth.host_id, auth.token_id, ip, "grace token used for another rotation")
                issued = None
        elif usable:
            grace = settings.rogue_token_rotation_grace_hours
            # An older token still inside its grace stays as it is: its successor was used (to get here), so any use
            # of it is theft and is audited as such by authenticate_host.
            conn.execute(
                text(
                    "UPDATE host_tokens SET status = 'grace', grace_until = now() + make_interval(hours => :grace)"
                    " WHERE id = :id"
                ),
                {"id": auth.token_id, "grace": grace},
            )
            issued = _issue_token(conn, auth.host_id, settings, predecessor=auth.token_id, rotation_id=rotation_id)
        else:
            issued = None
        if issued is not None:
            if host.last_ip is not None and host.last_ip != ip:
                audit(
                    conn,
                    "host.ip_changed",
                    actor_type="host",
                    actor_id=auth.host_id,
                    target_type="host",
                    target_id=auth.host_id,
                    ip=ip,
                    detail={"previous_ip": host.last_ip},
                )
            conn.execute(text("UPDATE hosts SET last_ip = :ip WHERE id = :host"), {"ip": ip, "host": auth.host_id})
            audit(
                conn,
                "token.rotated",
                actor_type="host",
                actor_id=auth.host_id,
                target_type="host_token",
                target_id=issued["token_id"],
                ip=ip,
                detail={"previous": auth.token_id},
            )
            response = _token_response(auth.host_id, issued)
    if response is None:
        raise unauthorized()
    return response
