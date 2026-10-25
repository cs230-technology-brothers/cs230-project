"""Step 4: the first admin, only while `users` is empty (architecture.md section 7)."""

import logging

from argon2 import PasswordHasher
from sqlalchemy import Connection, text

from rogue_server.settings import Settings, weak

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
