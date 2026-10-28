"""Audit log queries (read only). Filters are bound parameters; the paging key is (ts, id), newest first."""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, text

from rogue_server.api import cursor
from rogue_server.api.audit.schema import AuditItem, AuditPage
from rogue_server.api.audit.summary import codes, summarize

FROM = """
    FROM audit_log a
    LEFT JOIN users au ON a.actor_type = 'user' AND au.id::text = a.actor_id
    LEFT JOIN users tu ON a.target_type = 'user' AND tu.id::text = a.target_id
    LEFT JOIN hosts th ON a.target_type = 'host' AND th.id::text = a.target_id
    LEFT JOIN host_groups tg ON a.target_type = 'host_group' AND tg.id::text = a.target_id
"""


def _like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_audit(
    engine: Engine,
    *,
    actor: str | None,
    action: str | None,
    target_type: str | None,
    target_id: str | None,
    since: datetime | None,
    until: datetime | None,
    after: str | None,
    limit: int,
) -> AuditPage:
    """`actor`: an id matches the actor id exactly, anything else is searched in the email of user actors."""
    where = ["true"]
    params: dict[str, Any] = {"limit": limit + 1}
    if actor:
        try:
            params["actor_id"] = str(UUID(actor))
            where.append("a.actor_id = :actor_id")
        except ValueError:
            params["actor_like"] = f"%{_like(actor)}%"
            where.append("au.email ILIKE :actor_like ESCAPE '\\'")
    if action:
        params["action_like"] = f"{_like(action)}%"
        where.append("a.action LIKE :action_like ESCAPE '\\'")
    if target_type:
        params["target_type"] = target_type
        where.append("a.target_type = :target_type")
    if target_id:
        params["target_id"] = target_id
        where.append("a.target_id = :target_id")
    if since:
        params["since"] = since
        where.append("a.ts >= :since")
    if until:
        params["until"] = until
        where.append("a.ts < :until")
    if after is not None:
        at, row_id = cursor.decode(after, cursor.timestamp, cursor.integer)
        params |= {"after_at": at, "after_id": row_id}
        where.append("(a.ts, a.id) < (:after_at, :after_id)")
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT a.id, a.ts, a.actor_type, a.actor_id, au.email AS actor_email, a.action, a.target_type,"
                " a.target_id, COALESCE(tu.email, th.name, tg.name) AS target_label, a.ip, a.detail"
                f" {FROM} WHERE {' AND '.join(where)} ORDER BY a.ts DESC, a.id DESC LIMIT :limit"
            ),
            params,
        ).all()
    page = rows[:limit]
    items = [
        AuditItem(
            id=r.id,
            when=r.ts,
            actor_type=r.actor_type,
            actor_id=r.actor_id,
            actor_email=r.actor_email,
            action=r.action,
            target_type=r.target_type,
            target_id=r.target_id,
            target_label=r.target_label,
            ip=r.ip,
            summary=summarize(r.action, r.detail),
            detail=codes(r.detail),
        )
        for r in page
    ]
    more = cursor.encode(page[-1].ts.isoformat(), page[-1].id) if len(rows) > limit else None
    return AuditPage(items=items, next_cursor=more)
