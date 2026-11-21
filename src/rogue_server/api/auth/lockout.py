"""Login lockout, counted in `rate_limits` (ADR 0005).

Untrusted attempts (no device cookie, or one that is unknown, expired or of another user):
- Per (user, client IP): `LOCK_AFTER` failures inside one `LOCK_WINDOW_S` window lock that pair until the window ends.
  Behind the compose proxy every client may share one IP, so this limit alone does not protect anyone.
- Per account: `ACCOUNT_LIMIT` failures per hour from all IPs stop untrusted logins for the rest of that hour and
  write one audit row.
Attempts made while locked are not counted, and the count decays when the window rolls over. Unknown users are
counted the same way, so the work is equal.

Trusted attempts (a live device cookie of that user) are counted per device only, before the password is checked:
the `LOCK_AFTER`th attempt that fails, or any attempt beyond it, invalidates the device (`trusted.revoke`), and
neither limit above applies to them, so strangers cannot lock out a user's known browsers.
"""

from sqlalchemy import Connection, Engine, text

from rogue_server.api.ingest.auth import audit

LOCK_AFTER = 5
LOCK_WINDOW_S = 15 * 60
ACCOUNT_LIMIT = 50

_BUCKET = "to_timestamp(floor(extract(epoch FROM now()) / CAST(:secs AS integer)) * CAST(:secs AS integer))"


# SQL over `users u`: some source address is locked right now, or the account-wide hourly backstop is reached.
LOCKED_SQL = (
    "(EXISTS (SELECT 1 FROM rate_limits r WHERE r.key LIKE 'lock:' || u.id::text || ':%'"
    f" AND r.window_start = to_timestamp(floor(extract(epoch FROM now()) / {LOCK_WINDOW_S}) * {LOCK_WINDOW_S})"
    f" AND r.hits >= {LOCK_AFTER})"
    " OR EXISTS (SELECT 1 FROM rate_limits r WHERE r.key = 'lockacct:' || u.id::text"
    f" AND r.window_start = date_trunc('hour', now()) AND r.hits >= {ACCOUNT_LIMIT}))"
)


def _ip_key(user_key: str, ip: str | None) -> str:
    return f"lock:{user_key}:{ip or 'unknown'}"


def _account_key(user_key: str) -> str:
    return f"lockacct:{user_key}"


def _device_key(device_id: str) -> str:
    return f"lockdev:{device_id}"


def reserve_attempt(engine: Engine, user_key: str, ip: str | None) -> tuple[int, int]:
    """Count one untrusted password attempt before it is verified, in one transaction (the counters are upserts, so
    attempts in flight together get distinct numbers and cannot all pass the limit). Returns (attempts for this
    (user, IP) in the window, attempts for the account this hour). `blocked_by` says whether this one is refused;
    `release_attempt` gives it back when it is, `succeeded` when the password was right."""
    with engine.begin() as conn:
        ip_hits = conn.execute(
            text(
                f"INSERT INTO rate_limits (key, window_start, hits) VALUES (:key, {_BUCKET}, 1)"
                " ON CONFLICT (key, window_start) DO UPDATE SET hits = rate_limits.hits + 1 RETURNING hits"
            ),
            {"key": _ip_key(user_key, ip), "secs": LOCK_WINDOW_S},
        ).scalar_one()
        account_hits = conn.execute(
            text(
                "INSERT INTO rate_limits (key, window_start, hits) VALUES (:key, date_trunc('hour', now()), 1)"
                " ON CONFLICT (key, window_start) DO UPDATE SET hits = rate_limits.hits + 1 RETURNING hits"
            ),
            {"key": _account_key(user_key)},
        ).scalar_one()
    return ip_hits, account_hits


def blocked_by(ip_hits: int, account_hits: int) -> str | None:
    """The reason a reserved attempt is refused: the account's hourly backstop, or this (user, IP) pair's window."""
    if account_hits > ACCOUNT_LIMIT:
        return "locked_account"
    if ip_hits > LOCK_AFTER:
        return "locked"
    return None


def release_attempt(engine: Engine, user_key: str, ip: str | None) -> None:
    """Give back a reserved attempt that was refused: attempts made while locked are not counted."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE rate_limits SET hits = greatest(hits - 1, 0)"
                f" WHERE (key = :ip_key AND window_start = {_BUCKET})"
                " OR (key = :acct_key AND window_start = date_trunc('hour', now()))"
            ),
            {"ip_key": _ip_key(user_key, ip), "acct_key": _account_key(user_key), "secs": LOCK_WINDOW_S},
        )


def note_failure(engine: Engine, user_key: str, ip: str | None, account_hits: int) -> None:
    """The failure that takes the account to its hourly limit writes the backstop audit row, once."""
    if account_hits != ACCOUNT_LIMIT:
        return
    with engine.begin() as conn:
        audit(
            conn,
            "login.account_backstop",
            actor_type="user",
            actor_id=user_key,
            target_type=None,
            target_id=None,
            ip=ip,
            detail={"failures_per_hour": ACCOUNT_LIMIT},
        )


def clear(conn: Connection, user_key: str, ip: str | None) -> None:
    """A correct password resets the (user, IP) count; the account-wide count keeps running."""
    conn.execute(text("UPDATE rate_limits SET hits = 0 WHERE key = :key"), {"key": _ip_key(user_key, ip)})


def succeeded(conn: Connection, user_key: str, ip: str | None) -> None:
    """A login with the right password: `clear`, and give back the attempt it reserved in the account-wide count
    (which counts failures only)."""
    clear(conn, user_key, ip)
    conn.execute(
        text(
            "UPDATE rate_limits SET hits = greatest(hits - 1, 0)"
            " WHERE key = :key AND window_start = date_trunc('hour', now())"
        ),
        {"key": _account_key(user_key)},
    )


def reserve_device_attempt(engine: Engine, device_id: str) -> int:
    """Count one password attempt on a trusted device before it is verified (atomic, so a burst cannot exceed
    `LOCK_AFTER`). Returns the attempts so far in the window; `clear_device` resets it on success."""
    with engine.begin() as conn:
        return conn.execute(
            text(
                f"INSERT INTO rate_limits (key, window_start, hits) VALUES (:key, {_BUCKET}, 1)"
                " ON CONFLICT (key, window_start) DO UPDATE SET hits = rate_limits.hits + 1 RETURNING hits"
            ),
            {"key": _device_key(device_id), "secs": LOCK_WINDOW_S},
        ).scalar_one()


def clear_device(conn: Connection, device_id: str) -> None:
    conn.execute(text("UPDATE rate_limits SET hits = 0 WHERE key = :key"), {"key": _device_key(device_id)})


def unlock_user(conn: Connection, user_id: str) -> int:
    """Zero every lockout counter of the user: per IP, account-wide and per device. Returns the rows touched."""
    return conn.execute(
        text(
            "UPDATE rate_limits SET hits = 0 WHERE hits > 0 AND (key LIKE :ip_keys OR key = :acct_key"
            " OR key IN (SELECT 'lockdev:' || id FROM trusted_devices WHERE user_id = :user))"
        ),
        {"ip_keys": f"lock:{user_id}:%", "acct_key": _account_key(user_id), "user": user_id},
    ).rowcount
