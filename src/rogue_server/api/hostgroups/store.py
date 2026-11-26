"""Host groups: create, rename, delete, and put a host in one. Each write is one transaction with its audit row.

A group is deleted only when it has no hosts (`GroupNotEmptyError`); hosts are never moved implicitly, so a delete
cannot silently change which policy judges them. Deleting an empty group also removes its policy override; its
versions stay in `policies` as history. The audit detail has ids and lengths, never free text.
"""

from typing import Any

import psycopg.errors
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import IntegrityError

from rogue_server.api.hostgroups.schema import HostGroup
from rogue_server.api.hosts.store import Actor, HostNotFoundError
from rogue_server.api.ingest.auth import audit
from rogue_server.api.shared import PolicyRef

MAX_GROUPS = 200
GROUP_LOCK = 5_207_005  # serializes creates, so the cap holds


class GroupNotFoundError(Exception):
    pass


class NameTakenError(Exception):
    pass


class GroupNotEmptyError(Exception):
    pass


class TooManyGroupsError(Exception):
    pass


GROUPS_SQL = """
    SELECT g.id, g.name, g.description, g.created_at, u.email AS created_by_email,
           (SELECT count(*) FROM host_group_members m WHERE m.group_id = g.id) AS n_hosts,
           p.kind AS p_kind, p.preset AS p_preset, p.version AS p_version
    FROM host_groups g
    LEFT JOIN users u ON u.id = g.created_by
    LEFT JOIN active_policy a ON a.group_id = g.id
    LEFT JOIN policies p ON p.id = a.policy_id
"""


def _group(row: Any) -> HostGroup:
    override = None
    if row.p_kind is not None:
        name = row.p_preset.capitalize() if row.p_kind == "preset" else "Advanced"
        override = PolicyRef(name=name, version=row.p_version, kind=row.p_kind)
    return HostGroup(
        id=row.id,
        name=row.name,
        description=row.description,
        created_at=row.created_at,
        created_by=row.created_by_email,
        n_hosts=row.n_hosts,
        override=override,
    )


def _one(conn: Connection, group_id: str) -> HostGroup:
    row = conn.execute(text(f"{GROUPS_SQL} WHERE g.id = :id"), {"id": group_id}).one_or_none()
    if row is None:
        raise GroupNotFoundError
    return _group(row)


def list_groups(engine: Engine) -> list[HostGroup]:
    with engine.connect() as conn:
        rows = conn.execute(text(f"{GROUPS_SQL} ORDER BY lower(g.name), g.id LIMIT :limit"), {"limit": MAX_GROUPS})
        return [_group(r) for r in rows]


def exists(conn: Connection, group_id: str) -> bool:
    return conn.execute(text("SELECT 1 FROM host_groups WHERE id = :id"), {"id": group_id}).first() is not None


def _audit(
    conn: Connection, action: str, actor: Actor, target_type: str, target_id: str, detail: dict[str, Any]
) -> None:
    audit(
        conn,
        action,
        actor_type=actor.type,
        actor_id=actor.id,
        target_type=target_type,
        target_id=target_id,
        ip=actor.ip,
        detail=detail,
    )


def _taken(exc: IntegrityError) -> NameTakenError | None:
    return NameTakenError() if isinstance(exc.orig, psycopg.errors.UniqueViolation) else None


def create_group(engine: Engine, name: str, description: str, actor: Actor) -> HostGroup:
    try:
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": GROUP_LOCK})
            if conn.execute(text("SELECT count(*) FROM host_groups")).scalar_one() >= MAX_GROUPS:
                raise TooManyGroupsError
            group_id = str(
                conn.execute(
                    text("INSERT INTO host_groups (name, description, created_by) VALUES (:n, :d, :by) RETURNING id"),
                    {"n": name, "d": description, "by": actor.id},
                ).scalar_one()
            )
            _audit(
                conn,
                "host_group.created",
                actor,
                "host_group",
                group_id,
                {"name": name, "description_length": len(description)},
            )
            return _one(conn, group_id)
    except IntegrityError as exc:
        if (taken := _taken(exc)) is not None:
            raise taken from None
        raise


def update_group(engine: Engine, group_id: str, name: str | None, description: str | None, actor: Actor) -> HostGroup:
    try:
        with engine.begin() as conn:
            old = conn.execute(
                text("SELECT name, description FROM host_groups WHERE id = :id FOR UPDATE"), {"id": group_id}
            ).one_or_none()
            if old is None:
                raise GroupNotFoundError
            new_name = old.name if name is None else name
            new_description = old.description if description is None else description
            changed = [
                field
                for field, before, after in (
                    ("name", old.name, new_name),
                    ("description", old.description, new_description),
                )
                if before != after
            ]
            if changed:
                conn.execute(
                    text("UPDATE host_groups SET name = :n, description = :d WHERE id = :id"),
                    {"n": new_name, "d": new_description, "id": group_id},
                )
                detail: dict[str, Any] = {"fields": changed}
                if "name" in changed:
                    detail |= {"old_name": old.name, "new_name": new_name}
                _audit(conn, "host_group.updated", actor, "host_group", group_id, detail)
            return _one(conn, group_id)
    except IntegrityError as exc:
        if (taken := _taken(exc)) is not None:
            raise taken from None
        raise


def delete_group(engine: Engine, group_id: str, actor: Actor) -> None:
    with engine.begin() as conn:
        found = conn.execute(
            text("SELECT name FROM host_groups WHERE id = :id FOR UPDATE"), {"id": group_id}
        ).one_or_none()
        if found is None:
            raise GroupNotFoundError
        if conn.execute(text("SELECT 1 FROM host_group_members WHERE group_id = :id"), {"id": group_id}).first():
            raise GroupNotEmptyError
        override = conn.execute(
            text("DELETE FROM active_policy WHERE group_id = :id RETURNING policy_id"), {"id": group_id}
        ).scalar()
        conn.execute(text("DELETE FROM host_groups WHERE id = :id"), {"id": group_id})
        _audit(
            conn,
            "host_group.deleted",
            actor,
            "host_group",
            group_id,
            {"name": found.name, "override_policy_id": override},
        )


def set_host_group(engine: Engine, host_id: str, group_id: str | None, actor: Actor) -> None:
    """Put a host in a group, or take it out (`group_id` None). A host is in at most one group; moving it replaces
    the membership. No audit row when nothing changes."""
    with engine.begin() as conn:
        if conn.execute(text("SELECT 1 FROM hosts WHERE id = :id FOR UPDATE"), {"id": host_id}).first() is None:
            raise HostNotFoundError
        if group_id is not None and (
            conn.execute(text("SELECT 1 FROM host_groups WHERE id = :id FOR KEY SHARE"), {"id": group_id}).first()
            is None
        ):
            raise GroupNotFoundError
        before = conn.execute(
            text("SELECT group_id FROM host_group_members WHERE host_id = :h"), {"h": host_id}
        ).scalar()
        before_id = str(before) if before is not None else None
        if before_id == group_id:
            return
        if group_id is None:
            conn.execute(text("DELETE FROM host_group_members WHERE host_id = :h"), {"h": host_id})
        else:
            conn.execute(
                text(
                    "INSERT INTO host_group_members (host_id, group_id, assigned_by) VALUES (:h, :g, :by)"
                    " ON CONFLICT (host_id) DO UPDATE SET group_id = :g, assigned_by = :by, assigned_at = now()"
                ),
                {"h": host_id, "g": group_id, "by": actor.id},
            )
        _audit(conn, "host.group_changed", actor, "host", host_id, {"from_group": before_id, "to_group": group_id})
