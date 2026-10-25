"""Trusted-device cookies, the OWASP "device cookie" pattern against lockout denial of service (ADR 0005).

A successful login sets `__Host-rogue_device`: 32 random bytes, of which only the sha256 is stored in
`trusted_devices`, bound to the user. A login that presents a live cookie of that user is limited per device only
(`lockout.py`), so strangers guessing from the same (proxy) IP or from many IPs cannot lock a user out of a browser
they have signed in from before.
"""

import hashlib
import secrets

from sqlalchemy import Connection, Engine, text

from rogue_server.api.auth import session
from rogue_server.settings import Settings

COOKIE = "__Host-rogue_device"
MAX_DEVICES = 20


def digest(raw: str) -> bytes:
    return hashlib.sha256(raw.encode()).digest()


def find(engine: Engine, user_id: str, raw: str) -> str | None:
    """The id of the live device this cookie value belongs to for this user, else None (unknown, expired or of
    another user: all untrusted)."""
    if session.COOKIE_RE.fullmatch(raw) is None:
        return None
    with engine.connect() as conn:
        found = conn.execute(
            text("SELECT id FROM trusted_devices WHERE token_sha256 = :d AND user_id = :u AND expires_at > now()"),
            {"d": digest(raw), "u": user_id},
        ).scalar_one_or_none()
    return None if found is None else str(found)


def issue(conn: Connection, settings: Settings, user_id: str) -> str:
    """A new device for the user (the raw cookie value exists only in this return value); beyond `MAX_DEVICES` the
    least recently used ones are evicted."""
    raw = secrets.token_urlsafe(32)
    conn.execute(
        text(
            "INSERT INTO trusted_devices (user_id, token_sha256, expires_at)"
            " VALUES (:u, :d, now() + make_interval(days => :days))"
        ),
        {"u": user_id, "d": digest(raw), "days": settings.rogue_device_cookie_days},
    )
    conn.execute(
        text(
            "DELETE FROM trusted_devices WHERE id IN ("
            " SELECT id FROM trusted_devices WHERE user_id = :u ORDER BY last_used_at DESC, id OFFSET :cap)"
        ),
        {"u": user_id, "cap": MAX_DEVICES},
    )
    return raw


def touch(conn: Connection, settings: Settings, device_id: str) -> None:
    conn.execute(
        text(
            "UPDATE trusted_devices SET last_used_at = now(), expires_at = now() + make_interval(days => :days)"
            " WHERE id = :id"
        ),
        {"id": device_id, "days": settings.rogue_device_cookie_days},
    )


def revoke(conn: Connection, device_id: str) -> bool:
    return conn.execute(text("DELETE FROM trusted_devices WHERE id = :id"), {"id": device_id}).rowcount > 0


def revoke_others(conn: Connection, user_id: str, keep_raw: str | None) -> int:
    """Delete every device of the user except the one this cookie value belongs to (all when there is none)."""
    keep = digest(keep_raw) if keep_raw is not None else b""
    return conn.execute(
        text("DELETE FROM trusted_devices WHERE user_id = :u AND token_sha256 <> :keep"), {"u": user_id, "keep": keep}
    ).rowcount
