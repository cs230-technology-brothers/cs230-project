"""Server-side analyst sessions and CSRF tokens (ADR 0005).

The cookie holds 32 random bytes; only their sha256 is stored in `auth_sessions`. The CSRF token is an HMAC of the
session's row id under `ROGUE_SECRET_KEY`, so it is bound to one session, is not derivable from the cookie, and a
key rotation invalidates tokens only. Idle expiry is `last_seen_at` + the idle setting; the absolute one is the row's
`expires_at`.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

from pydantic import SecretStr
from sqlalchemy import Connection, Engine, text

from rogue_server.settings import Settings

COOKIE = "__Host-rogue_session"
COOKIE_RE = re.compile(r"[A-Za-z0-9_-]{43}")
CSRF_HEADER = "x-csrf-token"
BACKGROUND_HEADER = "x-rogue-background"  # set by the UI's unattended polls: they do not count as activity
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
DEFAULT_PORTS = {"http": 80, "https": 443}


@dataclass(frozen=True)
class Principal:
    user_id: str
    email: str
    role: str
    must_change_password: bool
    session_id: str
    expires_at: datetime
    idle_expires_at: datetime


def token_digest(raw: str) -> bytes:
    return hashlib.sha256(raw.encode()).digest()


def csrf_token(key: SecretStr, session_id: str) -> str:
    return hmac.new(key.get_secret_value().encode(), f"rogue-csrf:{session_id}".encode(), hashlib.sha256).hexdigest()


def csrf_valid(key: SecretStr, session_id: str, presented: str | None) -> bool:
    return presented is not None and hmac.compare_digest(csrf_token(key, session_id).encode(), presented.encode())


def origin_of(url: str) -> tuple[str, str, int] | None:
    """(scheme, host, port) of an origin or URL, else None. Origin `null` and anything unparsable give None."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in DEFAULT_PORTS or not parts.hostname:
        return None
    return parts.scheme, parts.hostname.lower(), port or DEFAULT_PORTS[parts.scheme]


def same_origin(presented: str, public_url: str) -> bool:
    expected = origin_of(public_url)
    return expected is not None and origin_of(presented) == expected


def create_session(conn: Connection, settings: Settings, user_id: str, ip: str | None) -> tuple[str, str]:
    """(raw cookie value, session row id). The raw value exists only in this return value."""
    raw = secrets.token_urlsafe(32)
    session_id = conn.execute(
        text(
            "INSERT INTO auth_sessions (token_sha256, user_id, expires_at, ip)"
            " VALUES (:digest, :user, now() + make_interval(hours => :hours), :ip) RETURNING id"
        ),
        {"digest": token_digest(raw), "user": user_id, "hours": settings.rogue_session_absolute_hours, "ip": ip},
    ).scalar_one()
    return raw, str(session_id)


def load_principal(engine: Engine, settings: Settings, raw: str | None, *, touch: bool = True) -> Principal | None:
    """The live session behind a cookie value (and its user), or None. Touches `last_seen_at` at most once a minute,
    unless `touch` is False (a background poll: it must not keep an unattended tab signed in past the idle timeout)."""
    if raw is None or COOKIE_RE.fullmatch(raw) is None:
        return None
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT s.id, s.expires_at, s.last_seen_at + make_interval(mins => :idle) AS idle_expires_at,"
                " u.id AS user_id, u.email, u.role, u.must_change_password"
                " FROM auth_sessions s JOIN users u ON u.id = s.user_id"
                " WHERE s.token_sha256 = :digest AND s.revoked_at IS NULL AND s.expires_at > now()"
                " AND s.last_seen_at > now() - make_interval(mins => :idle) AND NOT u.disabled"
            ),
            {"digest": token_digest(raw), "idle": settings.rogue_session_idle_minutes},
        ).one_or_none()
        if row is None:
            return None
        if touch:
            conn.execute(
                text(
                    "UPDATE auth_sessions SET last_seen_at = now()"
                    " WHERE id = :id AND last_seen_at < now() - interval '1 minute'"
                ),
                {"id": row.id},
            )
    return Principal(
        user_id=str(row.user_id),
        email=row.email,
        role=row.role,
        must_change_password=row.must_change_password,
        session_id=str(row.id),
        expires_at=row.expires_at,
        idle_expires_at=row.idle_expires_at,
    )


def revoke_session(conn: Connection, session_id: str) -> None:
    conn.execute(
        text("UPDATE auth_sessions SET revoked_at = now() WHERE id = :id AND revoked_at IS NULL"), {"id": session_id}
    )


def revoke_user_sessions(conn: Connection, user_id: str) -> None:
    conn.execute(
        text("UPDATE auth_sessions SET revoked_at = now() WHERE user_id = :user AND revoked_at IS NULL"),
        {"user": user_id},
    )


def count_password_failure(engine: Engine, session_id: str) -> int:
    """Count one wrong `current_password` on this session. Returns the wrong guesses it has made so far."""
    with engine.begin() as conn:
        return conn.execute(
            text(
                "UPDATE auth_sessions SET password_failures = password_failures + 1"
                " WHERE id = :id RETURNING password_failures"
            ),
            {"id": session_id},
        ).scalar_one()
