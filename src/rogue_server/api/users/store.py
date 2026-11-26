"""User management: create, change role or disabled state, reset a password, unlock. Each write is one transaction with
its audit row.

A temporary password is generated here, hashed, and handed back once; only the hash is stored and the audit detail never
carries it. The last active admin cannot lose the role or be disabled: user changes take one advisory lock, so two
admins cannot demote each other at the same moment.
"""

import secrets
from typing import Any

from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import IntegrityError

from rogue_server.api.auth import lockout, passwords, session, trusted
from rogue_server.api.hosts.store import Actor
from rogue_server.api.ingest.auth import audit
from rogue_server.api.users.schema import MAX_USERS, AssignableUser, UserItem, UserWithPassword

USER_LOCK = 5_207_006


class UserNotFoundError(Exception):
    pass


class EmailTakenError(Exception):
    pass


class LastAdminError(Exception):
    pass


COLUMNS = f"""
    u.id, u.email, u.role, u.disabled, u.must_change_password, u.last_login_at, u.created_at,
    {lockout.LOCKED_SQL} AS locked
"""


def new_temporary_password() -> str:
    return secrets.token_urlsafe(15)  # 20 characters from [A-Za-z0-9_-]


def _item(row: Any) -> UserItem:
    status = (
        "disabled"
        if row.disabled
        else "locked"
        if row.locked
        else "must_change_password"
        if row.must_change_password
        else "active"
    )
    return UserItem(
        id=row.id,
        email=row.email,
        role=row.role,
        status=status,
        disabled=row.disabled,
        locked=row.locked,
        must_change_password=row.must_change_password,
        last_login_at=row.last_login_at,
        created_at=row.created_at,
    )


def _one(conn: Connection, user_id: str) -> UserItem:
    row = conn.execute(text(f"SELECT {COLUMNS} FROM users u WHERE u.id = :id"), {"id": user_id}).one_or_none()
    if row is None:
        raise UserNotFoundError
    return _item(row)


def _audit(conn: Connection, action: str, actor: Actor, user_id: str, detail: dict[str, Any] | None = None) -> None:
    audit(
        conn,
        action,
        actor_type=actor.type,
        actor_id=actor.id,
        target_type="user",
        target_id=user_id,
        ip=actor.ip,
        detail=detail,
    )


def _end_access(conn: Connection, user_id: str) -> None:
    """Sessions and remembered browsers both go: neither may outlive a disable or a reset."""
    session.revoke_user_sessions(conn, user_id)
    trusted.revoke_others(conn, user_id, None)


def list_users(engine: Engine) -> list[UserItem]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT {COLUMNS} FROM users u ORDER BY lower(u.email), u.id LIMIT :limit"), {"limit": MAX_USERS}
        ).all()
    return [_item(row) for row in rows]


def list_assignable(engine: Engine) -> list[AssignableUser]:
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT id, email FROM users WHERE NOT disabled ORDER BY lower(email), id LIMIT :limit"),
            {"limit": MAX_USERS},
        ).all()
    return [AssignableUser(id=row.id, email=row.email) for row in rows]


def create_user(engine: Engine, email: str, role: str, actor: Actor) -> UserWithPassword:
    temporary = new_temporary_password()
    digest = passwords.hash_password(temporary)
    try:
        with engine.begin() as conn:
            user_id = str(
                conn.execute(
                    text(
                        "INSERT INTO users (email, password_hash, role, must_change_password)"
                        " VALUES (:email, :hash, :role, true) RETURNING id"
                    ),
                    {"email": email, "hash": digest, "role": role},
                ).scalar_one()
            )
            _audit(conn, "user.created", actor, user_id, {"role": role})
            item = _one(conn, user_id)
    except IntegrityError:
        raise EmailTakenError from None
    return UserWithPassword(**item.model_dump(), temporary_password=temporary)


def update_user(engine: Engine, user_id: str, role: str | None, disabled: bool | None, actor: Actor) -> UserItem:
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": USER_LOCK})
        row = conn.execute(
            text("SELECT role, disabled FROM users WHERE id = :id FOR UPDATE"), {"id": user_id}
        ).one_or_none()
        if row is None:
            raise UserNotFoundError
        new_role = row.role if role is None else role
        new_disabled = row.disabled if disabled is None else disabled
        if (row.role, row.disabled) == (new_role, new_disabled):
            return _one(conn, user_id)
        if row.role == "admin" and not row.disabled and (new_role != "admin" or new_disabled):
            others = conn.execute(
                text("SELECT count(*) FROM users WHERE role = 'admin' AND NOT disabled AND id <> :id"), {"id": user_id}
            ).scalar_one()
            if others == 0:
                raise LastAdminError
        conn.execute(
            text("UPDATE users SET role = :role, disabled = :disabled WHERE id = :id"),
            {"role": new_role, "disabled": new_disabled, "id": user_id},
        )
        if new_role != row.role:
            _audit(conn, "user.role_changed", actor, user_id, {"from": row.role, "to": new_role})
        if new_disabled != row.disabled:
            if new_disabled:
                _end_access(conn, user_id)
            _audit(conn, "user.disabled" if new_disabled else "user.enabled", actor, user_id)
        return _one(conn, user_id)


def reset_password(engine: Engine, user_id: str, actor: Actor) -> UserWithPassword:
    temporary = new_temporary_password()
    digest = passwords.hash_password(temporary)
    with engine.begin() as conn:
        found = conn.execute(
            text("UPDATE users SET password_hash = :hash, must_change_password = true WHERE id = :id RETURNING id"),
            {"hash": digest, "id": user_id},
        ).one_or_none()
        if found is None:
            raise UserNotFoundError
        _end_access(conn, user_id)
        _audit(conn, "user.password_reset", actor, user_id)
        item = _one(conn, user_id)
    return UserWithPassword(**item.model_dump(), temporary_password=temporary)


def unlock(engine: Engine, user_id: str, actor: Actor) -> UserItem:
    with engine.begin() as conn:
        if conn.execute(text("SELECT 1 FROM users WHERE id = :id FOR UPDATE"), {"id": user_id}).one_or_none() is None:
            raise UserNotFoundError
        cleared = lockout.unlock_user(conn, user_id)
        _audit(conn, "user.unlocked", actor, user_id, {"counters_cleared": cleared})
        return _one(conn, user_id)
