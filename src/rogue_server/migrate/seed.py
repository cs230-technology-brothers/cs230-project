"""Step 4: the first admin, only while `users` is empty (architecture.md section 7), and the dev enrollment token."""

import logging

from argon2 import PasswordHasher
from sqlalchemy import Connection, text

from rogue_server.settings import Settings, weak
from rogue_server.tokens import parse_token

log = logging.getLogger("rogue.migrate")
MIN_PASSWORD = 12
MAX_PASSWORD = 128


class BootstrapError(Exception):
    """Carries variable names only."""

    def __init__(self, names: list[str]) -> None:
        super().__init__(", ".join(names))
        self.names = names


def bootstrap_admin(conn: Connection, settings: Settings, hasher: PasswordHasher | None = None) -> bool:
    """Returns True when an admin was created. Raises BootstrapError when one is needed and the settings fail."""
    if conn.execute(text("SELECT EXISTS (SELECT 1 FROM users)")).scalar():
        return False
    email = settings.rogue_bootstrap_admin_email.strip()
    secret = settings.rogue_bootstrap_admin_password
    password = secret.get_secret_value() if secret is not None else ""
    problems: list[str] = []
    if not email or "@" not in email or len(email) > 254:
        problems.append("ROGUE_BOOTSTRAP_ADMIN_EMAIL")
    if not (MIN_PASSWORD <= len(password) <= MAX_PASSWORD) or (
        not settings.development and weak(password, MIN_PASSWORD)
    ):
        problems.append("ROGUE_BOOTSTRAP_ADMIN_PASSWORD")
    if problems:
        raise BootstrapError(problems)
    digest = (hasher or PasswordHasher()).hash(password)  # argon2id with the library's RFC 9106 low-memory profile
    user_id = conn.execute(
        text(
            "INSERT INTO users (email, password_hash, role, must_change_password, password_changed_at)"
            " VALUES (:email, :hash, 'admin', true, now()) RETURNING id"
        ),
        {"email": email, "hash": digest},
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO audit_log (actor_type, action, target_type, target_id)"
            " VALUES ('system', 'user.bootstrap', 'user', :id)"
        ),
        {"id": str(user_id)},
    )
    log.info("bootstrap admin created")
    return True


def seed_dev_enroll_token(conn: Connection, settings: Settings) -> bool:
    """Development only: the `replay` host and its enrollment token, while no `replay` host exists.

    A re-run never revives a used token, because the host exists by then. Production refuses the variable.
    """
    secret = settings.rogue_dev_enroll_token
    if not settings.development or secret is None:
        return False
    parsed = parse_token(secret.get_secret_value())
    if parsed is None or parsed.kind != "rge":
        raise BootstrapError(["ROGUE_DEV_ENROLL_TOKEN"])
    if conn.execute(text("SELECT EXISTS (SELECT 1 FROM hosts WHERE kind = 'replay')")).scalar():
        return False
    host_id = conn.execute(text("INSERT INTO hosts (name, kind) VALUES ('replay', 'replay') RETURNING id")).scalar_one()
    conn.execute(
        text(
            "INSERT INTO enrollment_tokens (id, host_id, secret_sha256, expires_at)"
            " VALUES (:id, :host, :digest, now() + make_interval(hours => :ttl))"
        ),
        {"id": parsed.id, "host": host_id, "digest": parsed.digest, "ttl": settings.rogue_enrollment_ttl_hours},
    )
    conn.execute(
        text(
            "INSERT INTO audit_log (actor_type, action, target_type, target_id)"
            " VALUES ('system', 'enrollment.seeded', 'host', :id)"
        ),
        {"id": str(host_id)},
    )
    log.info("dev enrollment token seeded for the replay host")
    return True
