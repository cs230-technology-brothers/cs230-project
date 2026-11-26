"""Notification rules, test emails and the delivery log. Each write is one transaction with its audit row.

The audit detail has ids, counts and the recipient addresses (who is told about alerts is what an audit trail is for),
never the SMTP settings. Delivery itself is the notifier's: this module only queues a test email.
"""

from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from rogue_server import notify
from rogue_server.api import cursor
from rogue_server.api.hosts.store import Actor
from rogue_server.api.ingest.auth import audit
from rogue_server.api.notifications import words
from rogue_server.api.notifications.schema import (
    CreateRule,
    Delivery,
    DeliveryCounts,
    DeliveryPage,
    DeliveryRule,
    Rule,
    RuleList,
    ScopeRef,
    Status,
    UpdateRule,
)
from rogue_server.api.shared import alert_title
from rogue_server.settings import Settings

RULES_LOCK = 5_207_012  # serializes creates, so the cap holds
TEST_LOCK = 5_207_013
TESTS_PER_HOUR = 5  # per admin
STATUS_WINDOW_HOURS = 24


class RuleNotFoundError(Exception):
    pass


class UnknownGroupError(Exception):
    pass


class TooManyRulesError(Exception):
    pass


class RecipientNotAllowedError(Exception):
    pass


class RateLimitedError(Exception):
    pass


RULES_SQL = """
    SELECT r.id, r.name, r.enabled, r.recipients, r.min_severity, r.group_id, g.name AS group_name, r.events, r.mode,
           r.digest_hour, r.include_commands, u.email AS created_by_email, r.created_at, r.updated_at
    FROM notification_rules r
    LEFT JOIN host_groups g ON g.id = r.group_id
    LEFT JOIN users u ON u.id = r.created_by
"""
EDITABLE = (
    "name",
    "enabled",
    "recipients",
    "min_severity",
    "group_id",
    "events",
    "mode",
    "digest_hour",
    "include_commands",
)


def _rule(row: Any) -> Rule:
    return Rule(
        id=row.id,
        name=row.name,
        enabled=row.enabled,
        recipients=list(row.recipients),
        min_severity=row.min_severity,
        group=ScopeRef(id=row.group_id, name=row.group_name) if row.group_id is not None else None,
        events=list(row.events),
        mode=row.mode,
        digest_hour=row.digest_hour,
        include_commands=row.include_commands,
        created_by=row.created_by_email,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _one(conn: Connection, rule_id: str) -> Rule:
    row = conn.execute(text(f"{RULES_SQL} WHERE r.id = :id"), {"id": rule_id}).one_or_none()
    if row is None:
        raise RuleNotFoundError
    return _rule(row)


def list_rules(engine: Engine) -> RuleList:
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"{RULES_SQL} ORDER BY r.created_at DESC, r.id LIMIT :limit"), {"limit": notify.MAX_RULES}
        )
        return RuleList(items=[_rule(r) for r in rows])


def _audit(conn: Connection, action: str, actor: Actor, target_type: str, target_id: str | None, detail: dict) -> None:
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


def _check_group(conn: Connection, group_id: UUID | None) -> None:
    """The key-share lock keeps the group from being deleted before the rule is in."""
    if (
        group_id is not None
        and conn.execute(text("SELECT 1 FROM host_groups WHERE id = :id FOR KEY SHARE"), {"id": group_id}).first()
        is None
    ):
        raise UnknownGroupError


def create_rule(engine: Engine, body: CreateRule, actor: Actor) -> Rule:
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": RULES_LOCK})
        if conn.execute(text("SELECT count(*) FROM notification_rules")).scalar_one() >= notify.MAX_RULES:
            raise TooManyRulesError
        _check_group(conn, body.group_id)
        rule_id = str(
            conn.execute(
                text(
                    "INSERT INTO notification_rules (name, enabled, recipients, min_severity, group_id, events, mode,"
                    " digest_hour, include_commands, created_by) VALUES (:name, :enabled, :recipients, :severity,"
                    " :group, :events, :mode, :hour, :commands, :by) RETURNING id"
                ),
                {
                    "name": body.name,
                    "enabled": body.enabled,
                    "recipients": body.recipients,
                    "severity": body.min_severity,
                    "group": body.group_id,
                    "events": body.events,
                    "mode": body.mode,
                    "hour": body.digest_hour,
                    "commands": body.include_commands,
                    "by": actor.id,
                },
            ).scalar_one()
        )
        _audit(
            conn,
            "notification_rule.created",
            actor,
            "notification_rule",
            rule_id,
            {
                "name": body.name,
                "enabled": body.enabled,
                "recipients": body.recipients,
                "min_severity": body.min_severity,
                "group_id": str(body.group_id) if body.group_id else None,
                "events": body.events,
                "mode": body.mode,
                "include_commands": body.include_commands,
            },
        )
        return _one(conn, rule_id)


def update_rule(engine: Engine, rule_id: str, body: UpdateRule, actor: Actor) -> Rule:
    with engine.begin() as conn:
        old = conn.execute(
            text(f"SELECT {', '.join(EDITABLE)} FROM notification_rules WHERE id = :id FOR UPDATE"), {"id": rule_id}
        ).one_or_none()
        if old is None:
            raise RuleNotFoundError
        new: dict[str, Any] = {f: getattr(body, f) for f in EDITABLE if f in body.model_fields_set}
        if "group_id" in new:
            _check_group(conn, new["group_id"])
        changed = [f for f, v in new.items() if getattr(old, f) != v]
        if changed:
            merged = {**old._asdict(), **new}
            # Turning a rule on, or changing what it matches, starts it from now: older events are not sent.
            restart = merged["enabled"] and not {"enabled", "min_severity", "group_id", "events"}.isdisjoint(changed)
            conn.execute(
                text(
                    "UPDATE notification_rules SET name = :name, enabled = :enabled, recipients = :recipients,"
                    " min_severity = :min_severity, group_id = :group_id, events = :events, mode = :mode,"
                    " digest_hour = :digest_hour, include_commands = :include_commands, updated_at = now(),"
                    " active_since = CASE WHEN :restart THEN now() ELSE active_since END WHERE id = :id"
                ),
                {**merged, "restart": restart, "id": rule_id},
            )
            detail: dict[str, Any] = {"fields": changed}
            for field in changed:
                if field != "name":
                    detail[f"old_{field}"] = _plain(getattr(old, field))
                    detail[f"new_{field}"] = _plain(new[field])
            _audit(conn, "notification_rule.updated", actor, "notification_rule", rule_id, detail)
        return _one(conn, rule_id)


def _plain(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    return list(value) if isinstance(value, list | tuple) else value


def delete_rule(engine: Engine, rule_id: str, actor: Actor) -> None:
    """Delivery rows keep the rule's name; its still-queued ones are skipped by the notifier."""
    with engine.begin() as conn:
        found = conn.execute(
            text("DELETE FROM notification_rules WHERE id = :id RETURNING name, recipients"), {"id": rule_id}
        ).one_or_none()
        if found is None:
            raise RuleNotFoundError
        _audit(
            conn,
            "notification_rule.deleted",
            actor,
            "notification_rule",
            rule_id,
            {"name": found.name, "recipients": list(found.recipients)},
        )


def queue_test(engine: Engine, recipient: str, actor: Actor, own_email: str) -> Delivery:
    """A test row for the notifier to send. Only an address already on a rule, or the admin's own, can get one, and an
    admin can queue `TESTS_PER_HOUR` an hour, so this cannot be used to send mail to arbitrary addresses."""
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": TEST_LOCK})
        known = (
            recipient.lower() == own_email.lower()
            or conn.execute(
                text(
                    "SELECT 1 FROM notification_rules r WHERE EXISTS"
                    " (SELECT 1 FROM unnest(r.recipients) a WHERE lower(a) = lower(:r)) LIMIT 1"
                ),
                {"r": recipient},
            ).first()
        )
        if not known:
            raise RecipientNotAllowedError
        recent = conn.execute(
            text(
                "SELECT count(*) FROM notification_outbox WHERE kind = 'test' AND requested_by = :by"
                " AND created_at > now() - interval '1 hour'"
            ),
            {"by": actor.id},
        ).scalar_one()
        if recent >= TESTS_PER_HOUR:
            raise RateLimitedError
        row = conn.execute(
            text(
                "INSERT INTO notification_outbox (kind, rule_name, recipient, requested_by, mode)"
                " VALUES ('test', 'Test email', :recipient, :by, 'immediate') RETURNING id, created_at"
            ),
            {"recipient": recipient, "by": actor.id},
        ).one()
        _audit(conn, "notification.test_requested", actor, "notification_outbox", str(row.id), {"recipient": recipient})
    return Delivery(
        id=row.id,
        title="Test email",
        kind="test",
        rule=DeliveryRule(id=None, name="Test email"),
        alert_id=None,
        event=None,
        host=None,
        severity=None,
        mode="immediate",
        status="queued",
        attempts=0,
        last_error=None,
        status_text=words.status_text("queued"),
        error_text=None,
        recipient=recipient,
        created_at=row.created_at,
        sent_at=None,
    )


def status(engine: Engine, settings: Settings, *, admin: bool) -> Status:
    """`host`, `port` and `security` are the SMTP server's address: admins only. An analyst sees `configured`."""
    with engine.connect() as conn:
        counts = {
            r.status: r.n
            for r in conn.execute(
                # A row being sent (`sending`, claimed by the notifier) is still `queued` to the API.
                text(
                    "SELECT CASE status WHEN 'sending' THEN 'queued' ELSE status END AS status, count(*) AS n"
                    " FROM notification_outbox WHERE created_at > now() - make_interval(hours => :hours)"
                    " OR status IN ('queued', 'sending') GROUP BY 1"
                ),
                {"hours": STATUS_WINDOW_HOURS},
            )
        }
        last = conn.execute(
            text(
                "SELECT (SELECT max(sent_at) FROM notification_outbox WHERE status = 'sent') AS sent,"
                " f.created_at AS failed_at, f.last_error"
                " FROM (SELECT 1) one LEFT JOIN LATERAL (SELECT created_at, last_error FROM notification_outbox"
                " WHERE status = 'failed' ORDER BY created_at DESC LIMIT 1) f ON true"
            )
        ).one()
    configured = settings.smtp_configured
    return Status(
        configured=configured,
        from_address=settings.rogue_smtp_from or None if configured else None,
        host=settings.rogue_smtp_host if configured and admin else None,
        port=settings.smtp_port if configured and admin else None,
        security=settings.rogue_smtp_security if configured and admin else None,
        max_per_rule_hour=settings.rogue_notify_max_per_rule_hour,
        window_hours=STATUS_WINDOW_HOURS,
        counts=DeliveryCounts(
            queued=counts.get("queued", 0),
            sent=counts.get("sent", 0),
            failed=counts.get("failed", 0),
            skipped=counts.get("skipped", 0),
        ),
        last_sent_at=last.sent,
        last_failed_at=last.failed_at,
        last_error=last.last_error,
        last_error_text=words.error_text(last.last_error),
    )


def deliveries(engine: Engine, after: str | None, limit: int) -> DeliveryPage:
    where, params = "true", {"limit": limit + 1}
    if after is not None:
        at, delivery_id = cursor.decode(after, cursor.timestamp, cursor.uuid)
        where = "(created_at, id) < (:at, :id)"
        params |= {"at": at, "id": delivery_id}
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, kind, rule_id, rule_name, alert_id, event, facts->>'host' AS host,"
                " facts->>'severity' AS severity, mode, status, attempts, last_error, recipient, created_at, sent_at"
                f" FROM notification_outbox WHERE {where} ORDER BY created_at DESC, id DESC LIMIT :limit"
            ),
            params,
        ).all()
    page = rows[:limit]
    hosts = [notify.clean_text(r.host, notify.MAX_HOST_IN_SUBJECT) if r.host else None for r in page]
    statuses: list[Any] = ["queued" if r.status == "sending" else r.status for r in page]
    items = [
        Delivery(
            id=r.id,
            title="Test email" if r.kind == "test" else alert_title(host),
            kind=r.kind,
            rule=DeliveryRule(id=r.rule_id, name=r.rule_name),
            alert_id=r.alert_id,
            event=r.event,
            host=host,
            severity=r.severity,
            mode=r.mode,
            status=status,
            attempts=r.attempts,
            last_error=r.last_error,
            status_text=words.status_text(status),
            error_text=words.error_text(r.last_error),
            recipient=r.recipient,
            created_at=r.created_at,
            sent_at=r.sent_at,
        )
        for r, host, status in zip(page, hosts, statuses, strict=True)
    ]
    more = cursor.encode(page[-1].created_at.isoformat(), str(page[-1].id)) if page and len(rows) > limit else None
    return DeliveryPage(items=items, next_cursor=more)
