"""The notifier loop: turn alert events into outbox rows, send them, and tidy up.

One tick, in order:
1. `settle`: queued rows that can no longer be sent (rule deleted or disabled, mail not configured) become `skipped`.
2. `enqueue`: one outbox row per (rule, alert event) that matches a rule. The UNIQUE (rule_id, alert_event_id) makes
   this safe to repeat and safe with two notifiers. An event from before the rule existed, from an analyst or older
   than `LOOKBACK` never matches.
3. `send_immediate`: one row per claim, taken with FOR UPDATE SKIP LOCKED. A rule over its hourly cap moves its
   queued rows to the digest.
4. `send_digests`: for each rule whose digest time has passed, one email for all its queued digest rows.
5. `housekeeping`: delivery rows past `RETENTION_DAYS` are deleted.

A send is three steps: claim (build the mail, mark the rows `sending` with a lease, commit), send with no
transaction open, then mark the rows sent, failed or queued again in a second transaction. If the notifier dies in
between, the lease runs out and `reclaim` puts the rows back (a row whose send did get out is then sent again: this
is at-least-once, and the window is the lease, not the SMTP call).

The database is the only input: the SMTP settings come from the environment, never from a row. Logs carry counts and
error codes only: no address, host name, subject or command text.
"""

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from typing import Any

from sqlalchemy import Connection, Engine, text

from rogue_server import notify
from rogue_server.notifier import render, smtp
from rogue_server.settings import Settings
from rogue_server.worker.health import WorkerHealth

log = logging.getLogger("rogue.notifier")

LOOKBACK = "3 days"
RETENTION_DAYS = 30
RETENTION_EVERY = 3600.0
MAX_IMMEDIATE_PER_TICK = 20
MAX_DIGEST_ROWS = 500
MAX_ATTEMPTS = 5
LEASE_SECONDS = 120  # well over the SMTP timeout (15 s) plus a TLS handshake and login
BACKOFF_SECONDS = (60, 300, 900, 3600)
SEVERITIES = "ARRAY['info', 'low', 'medium', 'high']"

# The latest digest time (UTC, today or yesterday) of rule `r`: rows created up to then belong in the next digest.
DIGEST_SLOT = (
    "(date_trunc('day', now() AT TIME ZONE 'UTC') + make_interval(hours => r.digest_hour::int)"
    " - CASE WHEN date_trunc('day', now() AT TIME ZONE 'UTC') + make_interval(hours => r.digest_hour::int)"
    " > now() AT TIME ZONE 'UTC' THEN interval '1 day' ELSE interval '0' END) AT TIME ZONE 'UTC'"
)

SETTLE_ALL = text(
    "UPDATE notification_outbox SET status = 'skipped', last_error = 'not_configured' WHERE status = 'queued'"
)
SETTLE_STALE = text(
    """
    UPDATE notification_outbox o SET status = 'skipped',
        last_error = CASE WHEN o.rule_id IS NULL THEN 'rule_deleted' ELSE 'rule_disabled' END
    WHERE o.status = 'queued' AND o.kind = 'alert'
      AND (o.rule_id IS NULL OR NOT EXISTS (SELECT 1 FROM notification_rules r WHERE r.id = o.rule_id AND r.enabled))
    """
)
RECLAIM = text(
    """
    UPDATE notification_outbox SET attempts = attempts + 1, lease_expires_at = NULL, last_error = 'lease_expired',
        status = CASE WHEN attempts + 1 >= :max_attempts THEN 'failed' ELSE 'queued' END,
        next_attempt_at = now()
    WHERE status = 'sending' AND lease_expires_at < now()
    """
)
# Only what the worker decided (no analyst action): an alert opened or reopened, or its severity raised.
ENQUEUE = text(
    f"""
    INSERT INTO notification_outbox (kind, rule_id, rule_name, alert_id, alert_event_id, event, facts, mode, status,
                                     last_error)
    SELECT 'alert', r.id, r.name, a.id, c.id, c.event,
           jsonb_build_object('host', h.name, 'uid', s.uid, 'severity', c.severity, 'opened_at', a.opened_at,
                              'policy', a.snapshot->>'policy_name'),
           CASE WHEN r.mode = 'daily_digest' THEN 'digest' ELSE 'immediate' END,
           CASE WHEN :configured THEN 'queued' ELSE 'skipped' END,
           CASE WHEN :configured THEN NULL ELSE 'not_configured' END
    FROM (
        SELECT e.id, e.alert_id, e.created_at,
               CASE e.kind WHEN 'opened' THEN 'opened' WHEN 'reopened' THEN 'reopened' ELSE 'severity_raised' END
                   AS event,
               coalesce(e.data->>'to', e.data->>'severity') AS severity
        FROM alert_events e
        WHERE e.created_at > now() - interval '{LOOKBACK}' AND e.actor_user_id IS NULL
          AND (e.kind IN ('opened', 'reopened')
               OR (e.kind = 'severity'
                   AND array_position({SEVERITIES}, e.data->>'to') > array_position({SEVERITIES}, e.data->>'from')))
    ) c
    JOIN alerts a ON a.id = c.alert_id
    JOIN sessions s ON s.id = a.session_pk
    JOIN hosts h ON h.id = s.host_id
    JOIN notification_rules r
      ON r.enabled AND c.created_at >= r.active_since AND c.event = ANY (r.events)
     AND array_position({SEVERITIES}, c.severity) >= array_position({SEVERITIES}, r.min_severity)
     AND (r.group_id IS NULL
          OR EXISTS (SELECT 1 FROM host_group_members m WHERE m.host_id = s.host_id AND m.group_id = r.group_id))
    ON CONFLICT (rule_id, alert_event_id) DO NOTHING
    """
)
CLAIM_IMMEDIATE = text(
    """
    SELECT id, kind, rule_id, rule_name, alert_id, event, facts, recipient, attempts
    FROM notification_outbox
    WHERE status = 'queued' AND mode = 'immediate' AND next_attempt_at <= now()
    ORDER BY next_attempt_at, created_at LIMIT 1 FOR UPDATE SKIP LOCKED
    """
)
RULE = text("SELECT recipients, include_commands FROM notification_rules WHERE id = :id AND enabled")
SENT_LAST_HOUR = text(
    "SELECT count(*) FROM notification_outbox"
    " WHERE rule_id = :rule AND mode = 'immediate'"
    " AND (status = 'sending' OR (status = 'sent' AND sent_at > now() - interval '1 hour'))"
)
ROLL_INTO_DIGEST = text(
    "UPDATE notification_outbox SET mode = 'digest'"
    " WHERE rule_id = :rule AND status = 'queued' AND mode = 'immediate' AND kind = 'alert'"
)
COMMANDS = text(
    """
    SELECT e.text FROM events e JOIN alerts a ON a.session_pk = e.session_pk
    WHERE a.id = :alert AND e.kind IN ('typed_line', 'shell_c') AND e.status = 'ok' AND e.nested_in IS NULL
      AND e.seq <= a.trigger_seq
    ORDER BY e.seq DESC LIMIT :limit
    """
)
DUE_RULES = text(
    f"""
    SELECT r.id FROM notification_rules r
    WHERE r.enabled AND EXISTS (
        SELECT 1 FROM notification_outbox o
        WHERE o.rule_id = r.id AND o.status = 'queued' AND o.mode = 'digest' AND o.next_attempt_at <= now()
          AND o.created_at <= {DIGEST_SLOT})
    """
)
CLAIM_DIGEST = text(
    f"""
    SELECT o.id, o.alert_id, o.event, o.facts, o.attempts, o.rule_name, r.recipients
    FROM notification_outbox o JOIN notification_rules r ON r.id = o.rule_id
    WHERE o.rule_id = :rule AND r.enabled AND o.status = 'queued' AND o.mode = 'digest'
      AND o.next_attempt_at <= now() AND o.created_at <= {DIGEST_SLOT}
    ORDER BY o.created_at LIMIT {MAX_DIGEST_ROWS} FOR UPDATE OF o SKIP LOCKED
    """
)
LEASE = text(
    """
    UPDATE notification_outbox SET status = 'sending', lease_expires_at = now() + make_interval(secs => :lease)
    WHERE id = ANY (CAST(:ids AS uuid[])) AND status = 'queued'
    """
)
# `:was` guards the move: a row whose lease was reclaimed meanwhile is not overwritten by a late finish.
MARK = text(
    """
    UPDATE notification_outbox SET status = :status, attempts = attempts + :attempt, last_error = :error,
        next_attempt_at = now() + make_interval(secs => :delay), lease_expires_at = NULL,
        sent_at = CASE WHEN :status = 'sent' THEN now() END
    WHERE id = ANY (CAST(:ids AS uuid[])) AND status = :was
    """
)
PURGE = text(
    "DELETE FROM notification_outbox WHERE status NOT IN ('queued', 'sending')"
    " AND created_at < now() - make_interval(days => :days)"
)


@dataclass
class Counts:
    enqueued: int = 0
    sent: int = 0
    failed: int = 0
    rolled: int = 0
    digests: int = 0
    skipped: int = 0
    reclaimed: int = 0

    def total(self) -> int:
        return self.enqueued + self.sent + self.failed + self.rolled + self.digests + self.skipped + self.reclaimed


@dataclass(frozen=True)
class Outgoing:
    """A claimed send: the rows (now `sending`), the message and the validated envelope recipients."""

    ids: list[Any]
    attempts: int
    message: EmailMessage
    recipients: list[str]
    digest: bool


class Notifier:
    def __init__(self, settings: Settings, engine: Engine, health: WorkerHealth) -> None:
        self.settings = settings
        self.engine = engine
        self.health = health
        self._last_retention: float | None = None  # monotonic time of the last purge; None until the first one

    def run(self, stop: threading.Event) -> None:
        self.health.set_model_loaded(True)  # no model here; the flag only says the process is ready
        log.info("notifier started (mail %s)", "configured" if self.settings.smtp_configured else "not configured")
        while not stop.is_set():
            try:
                counts = self.tick()
                if counts.total():
                    log.info(
                        "tick enqueued=%d sent=%d failed=%d rolled=%d digests=%d skipped=%d reclaimed=%d",
                        counts.enqueued,
                        counts.sent,
                        counts.failed,
                        counts.rolled,
                        counts.digests,
                        counts.skipped,
                        counts.reclaimed,
                    )
            except Exception as exc:  # a database outage must not kill the loop
                log.error("tick failed (%s)", type(exc).__name__)
            self.health.beat()
            stop.wait(self.settings.rogue_notify_poll_seconds)

    def tick(self) -> Counts:
        counts = Counts()
        with self.engine.begin() as conn:
            counts.reclaimed = conn.execute(RECLAIM, {"max_attempts": MAX_ATTEMPTS}).rowcount
            counts.skipped += conn.execute(SETTLE_STALE).rowcount
            if not self.settings.smtp_configured:
                counts.skipped += conn.execute(SETTLE_ALL).rowcount
            counts.enqueued = conn.execute(ENQUEUE, {"configured": self.settings.smtp_configured}).rowcount
        if self.settings.smtp_configured:
            self.send_immediate(counts)
            self.send_digests(counts)
        self.housekeeping()
        return counts

    # -- immediate ---------------------------------------------------------------------------------------------------

    def send_immediate(self, counts: Counts) -> None:
        for _ in range(MAX_IMMEDIATE_PER_TICK):
            with self.engine.begin() as conn:
                row = conn.execute(CLAIM_IMMEDIATE).one_or_none()
                if row is None:
                    return
                outgoing = self._immediate(conn, row, counts)
            if outgoing is not None:
                self._send(outgoing, counts)

    def _immediate(self, conn: Connection, row: Any, counts: Counts) -> Outgoing | None:
        if row.kind == "test":
            recipients, include_commands = [row.recipient], False
            mail = render.sample_mail()
        else:
            rule = conn.execute(RULE, {"id": row.rule_id}).one_or_none()
            if rule is None:
                self._mark(conn, [row.id], "skipped", "rule_disabled", attempt=0)
                counts.skipped += 1
                return None
            recipients, include_commands = list(rule.recipients), rule.include_commands
            sent = conn.execute(SENT_LAST_HOUR, {"rule": row.rule_id}).scalar_one()
            if sent >= self.settings.rogue_notify_max_per_rule_hour:
                counts.rolled += conn.execute(ROLL_INTO_DIGEST, {"rule": row.rule_id}).rowcount
                return None
            item = self._item(conn, row.alert_id, row.event, row.facts, include_commands)
            mail = render.alert_mail(item, self.settings.rogue_public_url, row.rule_name)
        return self._claim(conn, [row.id], row.attempts, mail, recipients, counts)

    # -- digest ------------------------------------------------------------------------------------------------------

    def send_digests(self, counts: Counts) -> None:
        with self.engine.connect() as conn:
            rules = list(conn.execute(DUE_RULES).scalars())
        for rule_id in rules:
            with self.engine.begin() as conn:
                rows = conn.execute(CLAIM_DIGEST, {"rule": rule_id}).all()
                if not rows:
                    continue
                items = [self._item(conn, r.alert_id, r.event, r.facts, False) for r in rows]
                mail = render.digest_mail(items, self.settings.rogue_public_url, rows[0].rule_name)
                outgoing = self._claim(
                    conn,
                    [r.id for r in rows],
                    max(r.attempts for r in rows),
                    mail,
                    list(rows[0].recipients),
                    counts,
                    digest=True,
                )
            if outgoing is not None:
                self._send(outgoing, counts)

    # -- shared ------------------------------------------------------------------------------------------------------

    def _item(
        self, conn: Connection, alert_id: Any, event: str, facts: dict[str, Any], include_commands: bool
    ) -> render.Item:
        commands: tuple[str, ...] = ()
        if include_commands:
            found = conn.execute(COMMANDS, {"alert": alert_id, "limit": notify.MAX_COMMANDS}).scalars().all()
            commands = tuple(reversed(found))
        opened = facts.get("opened_at")
        return render.Item(
            alert_id=str(alert_id),
            host=str(facts.get("host") or ""),
            uid=facts["uid"] if isinstance(facts.get("uid"), int) else None,
            severity=str(facts.get("severity") or "medium"),
            event=event,
            opened_at=datetime.fromisoformat(opened) if isinstance(opened, str) else None,
            policy=facts.get("policy") if isinstance(facts.get("policy"), str) else None,
            commands=commands,
        )

    def _claim(
        self,
        conn: Connection,
        ids: list[Any],
        attempts: int,
        mail: render.Mail,
        recipients: list[str],
        counts: Counts,
        digest: bool = False,
    ) -> Outgoing | None:
        """Check the envelope and build the message; a row that cannot be sent is marked now. Otherwise the rows become
        `sending` with a lease, and the caller commits before the send."""
        valid = []
        for address in recipients:
            try:
                valid.append(notify.check_address(address))
            except notify.AddressError:
                continue  # a row written some other way never reaches the SMTP envelope
        if not valid:
            self._mark(conn, ids, "failed", "no_recipients", attempt=1)
            counts.failed += len(ids)
            return None
        try:
            message = render.build_message(mail, self.settings.rogue_smtp_from)
        except ValueError:  # a header the policy refuses: not retryable
            self._fail(conn, ids, attempts, smtp.SendError("bad_message", permanent=True), counts)
            return None
        conn.execute(LEASE, {"ids": [str(i) for i in ids], "lease": LEASE_SECONDS})
        return Outgoing(ids, attempts, message, valid, digest)

    def _send(self, outgoing: Outgoing, counts: Counts) -> None:
        """The SMTP call, with no transaction open; the result is written in a new one."""
        try:
            outcome = smtp.send(self.settings, outgoing.message, outgoing.recipients)
        except smtp.SendError as exc:
            with self.engine.begin() as conn:
                self._fail(conn, outgoing.ids, outgoing.attempts, exc, counts, was="sending")
            return
        error = f"partial_refused_{outcome.refused}" if outcome.refused else None
        with self.engine.begin() as conn:
            self._mark(conn, outgoing.ids, "sent", error, attempt=1, was="sending")
        if outgoing.digest:
            counts.digests += 1
        counts.sent += len(outgoing.ids)

    def _fail(
        self,
        conn: Connection,
        ids: list[Any],
        attempts: int,
        exc: smtp.SendError,
        counts: Counts,
        was: str = "queued",
    ) -> None:
        if exc.permanent or attempts + 1 >= MAX_ATTEMPTS:
            self._mark(conn, ids, "failed", exc.code, attempt=1, was=was)
            counts.failed += len(ids)
        else:
            self._mark(conn, ids, "queued", exc.code, attempt=1, delay=BACKOFF_SECONDS[min(attempts, 3)], was=was)

    def _mark(
        self,
        conn: Connection,
        ids: list[Any],
        status: str,
        error: str | None,
        attempt: int,
        delay: float = 0.0,
        was: str = "queued",
    ) -> None:
        conn.execute(
            MARK,
            {
                "status": status,
                "attempt": attempt,
                "error": notify.clean_text(error, notify.MAX_ERROR) if error else None,
                "delay": delay,
                "ids": [str(i) for i in ids],
                "was": was,
            },
        )

    def housekeeping(self) -> None:
        # monotonic() counts from boot on Linux, so it is small on a host that has just started: compare only after
        # the first purge, which runs on the first tick.
        if self._last_retention is not None and time.monotonic() - self._last_retention < RETENTION_EVERY:
            return
        self._last_retention = time.monotonic()
        with self.engine.begin() as conn:
            removed = conn.execute(PURGE, {"days": RETENTION_DAYS}).rowcount
        if removed:
            log.info("deleted %d old delivery rows", removed)
