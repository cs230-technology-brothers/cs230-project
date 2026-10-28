"""Suppression rules: list, create, update, delete and preview. Each write is one transaction with its audit row.

The audit detail has ids, the effect, the pattern kind and lengths, never the pattern or the reason text. Preview
runs the same literal test as the worker (`rogue_server.suppression`): a session matches a pattern only when every
command that would be scored matches it.
"""

import threading
from typing import Any
from uuid import UUID

from psycopg.errors import QueryCanceled
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError

from rogue_server import suppression
from rogue_server.api.hosts.store import Actor
from rogue_server.api.ingest.auth import audit
from rogue_server.api.ingest.errors import IngestError
from rogue_server.api.suppressions.schema import Conditions, CreateRule, Preview, Rule, ScopeRef, UpdateRule

RULES_LOCK = 5_207_011  # serializes creates, so the cap holds
PREVIEW_SCAN = 5000  # candidate sessions looked at
PREVIEW_IDS = 100  # ids returned
STATEMENT_TIMEOUT_MS = 8000
CONCURRENT = 2  # previews at once, per process

_slots = threading.BoundedSemaphore(CONCURRENT)


class RuleNotFoundError(Exception):
    pass


class UnknownScopeError(Exception):
    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.what = what


class TooManyRulesError(Exception):
    pass


RULES_SQL = """
    SELECT r.id, r.name, r.host_id, h.name AS host_name, r.group_id, g.name AS group_name, r.uid, r.pattern,
           r.pattern_kind, r.effect, r.reason, r.expires_at, r.enabled, (r.enabled AND r.expires_at > now()) AS active,
           u.email AS created_by_email, r.created_at, r.hit_count, r.last_hit_at
    FROM suppression_rules r
    LEFT JOIN hosts h ON h.id = r.host_id
    LEFT JOIN host_groups g ON g.id = r.group_id
    LEFT JOIN users u ON u.id = r.created_by
"""


def _rule(row: Any) -> Rule:
    return Rule(
        id=row.id,
        name=row.name,
        host=ScopeRef(id=row.host_id, name=row.host_name) if row.host_id is not None else None,
        group=ScopeRef(id=row.group_id, name=row.group_name) if row.group_id is not None else None,
        uid=row.uid,
        pattern=row.pattern,
        pattern_kind=row.pattern_kind,
        effect=row.effect,
        reason=row.reason,
        expires_at=row.expires_at,
        enabled=row.enabled,
        active=row.active,
        created_by=row.created_by_email,
        created_at=row.created_at,
        hit_count=row.hit_count,
        last_hit_at=row.last_hit_at,
    )


def _one(conn: Connection, rule_id: str) -> Rule:
    row = conn.execute(text(f"{RULES_SQL} WHERE r.id = :id"), {"id": rule_id}).one_or_none()
    if row is None:
        raise RuleNotFoundError
    return _rule(row)


def list_rules(engine: Engine) -> list[Rule]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"{RULES_SQL} ORDER BY r.created_at DESC, r.id LIMIT :limit"), {"limit": suppression.MAX_RULES}
        )
        return [_rule(r) for r in rows]


def _audit(conn: Connection, action: str, actor: Actor, rule_id: str, detail: dict[str, Any]) -> None:
    audit(
        conn,
        action,
        actor_type=actor.type,
        actor_id=actor.id,
        target_type="suppression_rule",
        target_id=rule_id,
        ip=actor.ip,
        detail=detail,
    )


def _check_scope(conn: Connection, host_id: UUID | None, group_id: UUID | None) -> None:
    """Both must exist; the key-share lock keeps them from being deleted before the rule is in."""
    if (
        host_id is not None
        and conn.execute(text("SELECT 1 FROM hosts WHERE id = :id FOR KEY SHARE"), {"id": host_id}).first() is None
    ):
        raise UnknownScopeError("host")
    if (
        group_id is not None
        and conn.execute(text("SELECT 1 FROM host_groups WHERE id = :id FOR KEY SHARE"), {"id": group_id}).first()
        is None
    ):
        raise UnknownScopeError("group")


def create_rule(engine: Engine, body: CreateRule, actor: Actor) -> Rule:
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": RULES_LOCK})
        if conn.execute(text("SELECT count(*) FROM suppression_rules")).scalar_one() >= suppression.MAX_RULES:
            raise TooManyRulesError
        _check_scope(conn, body.host_id, body.group_id)
        rule_id = str(
            conn.execute(
                text(
                    "INSERT INTO suppression_rules (name, host_id, group_id, uid, pattern, pattern_kind, effect,"
                    " reason, expires_at, enabled, created_by) VALUES (:name, :host, :group, :uid, :pattern, :kind,"
                    " :effect, :reason, :expires, :enabled, :by) RETURNING id"
                ),
                {
                    "name": body.name,
                    "host": body.host_id,
                    "group": body.group_id,
                    "uid": body.uid,
                    "pattern": body.pattern,
                    "kind": body.pattern_kind,
                    "effect": body.effect,
                    "reason": body.reason,
                    "expires": body.expires_at,
                    "enabled": body.enabled,
                    "by": actor.id,
                },
            ).scalar_one()
        )
        _audit(
            conn,
            "suppression.created",
            actor,
            rule_id,
            {
                "name": body.name,
                "effect": body.effect,
                "host_id": str(body.host_id) if body.host_id else None,
                "group_id": str(body.group_id) if body.group_id else None,
                "uid": body.uid,
                "pattern_kind": body.pattern_kind,
                "pattern_length": len(body.pattern) if body.pattern else None,
                "reason_length": len(body.reason),
                "expires_at": body.expires_at.isoformat(),
                "enabled": body.enabled,
            },
        )
        return _one(conn, rule_id)


def update_rule(engine: Engine, rule_id: str, body: UpdateRule, actor: Actor) -> Rule:
    with engine.begin() as conn:
        old = conn.execute(
            text("SELECT name, effect, reason, expires_at, enabled FROM suppression_rules WHERE id = :id FOR UPDATE"),
            {"id": rule_id},
        ).one_or_none()
        if old is None:
            raise RuleNotFoundError
        new: dict[str, Any] = {f: getattr(body, f) for f in UpdateRule.model_fields if f in body.model_fields_set}
        changed = [f for f, v in new.items() if getattr(old, f) != v]
        if changed:
            conn.execute(
                text(
                    "UPDATE suppression_rules SET name = :name, effect = :effect, reason = :reason,"
                    " expires_at = :expires_at, enabled = :enabled WHERE id = :id"
                ),
                {**old._asdict(), **new, "id": rule_id},
            )
            detail: dict[str, Any] = {"fields": changed}
            for field in ("effect", "enabled"):
                if field in changed:
                    detail[f"old_{field}"], detail[f"new_{field}"] = getattr(old, field), new[field]
            if "expires_at" in changed:
                detail["old_expires_at"], detail["new_expires_at"] = (
                    old.expires_at.isoformat(),
                    new["expires_at"].isoformat(),
                )
            if "reason" in changed:
                detail["reason_length"] = len(new["reason"])
            _audit(conn, "suppression.updated", actor, rule_id, detail)
        return _one(conn, rule_id)


def delete_rule(engine: Engine, rule_id: str, actor: Actor) -> None:
    """Its hit rows go with it, and `session_scores.suppressed_by` becomes null; alerts keep their snapshot."""
    with engine.begin() as conn:
        found = conn.execute(
            text("DELETE FROM suppression_rules WHERE id = :id RETURNING name, effect, hit_count"), {"id": rule_id}
        ).one_or_none()
        if found is None:
            raise RuleNotFoundError
        _audit(
            conn,
            "suppression.deleted",
            actor,
            rule_id,
            {"name": found.name, "effect": found.effect, "hit_count": found.hit_count},
        )


def preview(engine: Engine, conditions: Conditions, days: int) -> Preview:
    """Sessions of the last `days` days (by last activity) that the conditions match now, newest first."""
    params: dict[str, Any] = {
        "days": days,
        "host": conditions.host_id,
        "group": conditions.group_id,
        "uid": conditions.uid,
        "scan": PREVIEW_SCAN,
    }
    candidates = """
        SELECT s.id, coalesce(s.last_event_at, s.started_at) AS at FROM sessions s
        LEFT JOIN host_group_members m ON m.host_id = s.host_id
        WHERE coalesce(s.last_event_at, s.started_at) >= now() - make_interval(days => :days)
          AND (CAST(:host AS uuid) IS NULL OR s.host_id = CAST(:host AS uuid))
          AND (CAST(:group AS uuid) IS NULL OR m.group_id = CAST(:group AS uuid))
          AND (CAST(:uid AS bigint) IS NULL OR s.uid = CAST(:uid AS bigint))
        ORDER BY at DESC, s.id DESC LIMIT :scan
    """
    if conditions.pattern is None:
        sql = f"WITH cand AS ({candidates}) SELECT id FROM cand ORDER BY at DESC, id DESC"
    else:
        hit = "starts_with(e.text, :pattern)" if conditions.pattern_kind == "prefix" else "strpos(e.text, :pattern) > 0"
        params |= {
            "pattern": conditions.pattern,
            "max_events": suppression.MAX_EVENTS,
            "max_chars": suppression.MAX_EVENT_CHARS,
        }
        sql = f"""
            WITH cand AS ({candidates})
            SELECT c.id FROM cand c JOIN events e ON e.session_pk = c.id
            WHERE e.kind IN ('typed_line', 'shell_c') AND e.nested_in IS NULL
            GROUP BY c.id, c.at
            HAVING count(*) <= :max_events
               AND bool_and(e.status <> 'quarantined' AND length(e.text) <= :max_chars AND {hit})
            ORDER BY c.at DESC, c.id DESC
        """
    if not _slots.acquire(blocking=False):
        raise IngestError(429, "preview_busy", {"Retry-After": "5"})
    try:
        with engine.connect() as conn:
            conn.execute(text("SET LOCAL transaction_read_only = on"))
            conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
            try:
                ids = [r.id for r in conn.execute(text(sql), params)]
                scanned = conn.execute(
                    text(f"WITH cand AS ({candidates}) SELECT count(*) FROM cand"), params
                ).scalar_one()
            except OperationalError as error:
                if not isinstance(error.orig, QueryCanceled):
                    raise
                raise IngestError(503, "preview_timeout", {"Retry-After": "30"}) from None
    finally:
        _slots.release()
    return Preview(
        days=days,
        matched=len(ids),
        limit=PREVIEW_IDS,
        session_ids=ids[:PREVIEW_IDS],
        truncated=scanned >= PREVIEW_SCAN,
    )
