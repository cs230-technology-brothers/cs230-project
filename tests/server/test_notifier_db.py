"""The notifier against Postgres and an in-process SMTP server: which alert events a rule matches, that one event is one
mail, the hourly cap and the digest, what a failure leaves in the outbox, and what the notifier role can read."""

import json
import re
import secrets
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from rogue_server.migrate.roles import API, NOTIFIER, OWNER, WORKER
from rogue_server.notifier import service, smtp
from rogue_server.notifier.service import Notifier
from rogue_server.settings import Settings
from rogue_server.worker.health import WorkerHealth

from .cluster import Cluster, seed_session
from .fake_smtp import FakeSmtp

DENIED = psycopg.errors.InsufficientPrivilege
PUBLIC = "https://rogue.lab.test"


@pytest.fixture(scope="module")
def engines(migrated: Cluster) -> Iterator[tuple[Engine, Engine, Engine]]:
    api, notifier, owner = migrated.engine(API), migrated.engine(NOTIFIER), migrated.engine(OWNER)
    yield api, notifier, owner
    for engine in (api, notifier, owner):
        engine.dispose()


@pytest.fixture(autouse=True)
def clean(engines: tuple[Engine, Engine, Engine]) -> Iterator[None]:
    """Every test starts and ends without rules, deliveries or groups, so no other test's alert is mailed."""
    owner = engines[2]

    def wipe() -> None:
        with owner.begin() as conn:
            for table in ("notification_outbox", "notification_rules", "host_group_members", "host_groups"):
                conn.execute(text(f"DELETE FROM {table}"))
            conn.execute(text("DELETE FROM users WHERE email LIKE '%@notifier.test'"))

    wipe()
    yield
    wipe()


@pytest.fixture
def smtp_server() -> Iterator[FakeSmtp]:
    with FakeSmtp() as server:
        yield server


def notifier_for(migrated: Cluster, engine: Engine, server: FakeSmtp | None, **overrides: object) -> Notifier:
    fields: dict[str, object] = {"rogue_public_url": PUBLIC, "rogue_smtp_from": "rogue@lab.test"}
    if server is not None:
        fields |= {"rogue_smtp_host": "127.0.0.1", "rogue_smtp_port": server.port, "rogue_smtp_security": "none"}
    settings: Settings = migrated.settings(**{**fields, **overrides})
    return Notifier(settings, engine, WorkerHealth())


def add_rule(owner: Engine, **fields: Any) -> str:
    values: dict[str, Any] = {
        "name": f"rule-{secrets.token_hex(3)}",
        "recipients": ["soc@example.org"],
        "min_severity": "medium",
        "group_id": None,
        "events": ["opened", "severity_raised", "reopened"],
        "mode": "immediate",
        "digest_hour": 8,
        "include_commands": False,
        "enabled": True,
        **fields,
    }
    cols = ", ".join(values)
    marks = ", ".join(f":{k}" for k in values)
    with owner.begin() as conn:
        return str(
            conn.execute(
                text(f"INSERT INTO notification_rules ({cols}) VALUES ({marks}) RETURNING id"), values
            ).scalar_one()
        )


def add_alert(
    api: Engine, owner: Engine, severity: str = "high", events: list[tuple[str, str]] | None = None, **opened: Any
) -> tuple[str, int]:
    """An alert on a fresh session with its `opened` event; returns (alert id, session pk)."""
    kinds = events or [("typed_line", "ls"), ("typed_line", "cat /etc/hosts"), ("shell_c", "curl https://x.example")]
    session_pk, _ = seed_session(api, kinds)
    with owner.begin() as conn:
        alert_id = str(
            conn.execute(
                text(
                    "INSERT INTO alerts (session_pk, status, severity, trigger, trigger_seq, snapshot)"
                    " VALUES (:pk, 'new', :sev, 'rolling', :seq, CAST(:snap AS jsonb)) RETURNING id"
                ),
                {
                    "pk": session_pk,
                    "sev": severity,
                    "seq": len(kinds) - 1,
                    "snap": json.dumps({"policy_name": "Balanced"}),
                },
            ).scalar_one()
        )
    add_event(owner, alert_id, "opened", {"severity": severity, "trigger": "rolling"}, **opened)
    return alert_id, session_pk


def add_event(
    owner: Engine, alert_id: str, kind: str, data: dict[str, Any], analyst: bool = False, age: str = "0 seconds"
) -> int:
    with owner.begin() as conn:
        actor = (
            conn.execute(
                text("INSERT INTO users (email, role) VALUES (:e, 'analyst') RETURNING id"),
                {"e": f"{secrets.token_hex(4)}@notifier.test"},
            ).scalar_one()
            if analyst
            else None
        )
        return int(
            conn.execute(
                text(
                    "INSERT INTO alert_events (alert_id, kind, actor_user_id, data, created_at)"
                    " VALUES (:a, :k, :u, CAST(:d AS jsonb), now() - CAST(:age AS interval)) RETURNING id"
                ),
                {"a": alert_id, "k": kind, "u": actor, "d": json.dumps(data), "age": age},
            ).scalar_one()
        )


def raise_to(owner: Engine, alert_id: str, old: str, new: str) -> int:
    return add_event(owner, alert_id, "severity", {"from": old, "to": new})


def outbox(owner: Engine) -> list[Any]:
    with owner.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT rule_id, rule_name, alert_id, event, mode, status, attempts, last_error,"
                    " recipient, kind, sent_at"
                    " FROM notification_outbox ORDER BY created_at, id"
                )
            )
        )


def set_outbox(owner: Engine, sql: str, **params: Any) -> None:
    with owner.begin() as conn:
        conn.execute(text(sql), params)


def utc_hour(owner: Engine) -> int:
    with owner.connect() as conn:
        return int(conn.execute(text("SELECT extract(hour FROM now() AT TIME ZONE 'UTC')::int")).scalar_one())


# -- which events a rule matches -------------------------------------------------------------------


def test_an_opened_alert_is_one_mail_and_a_second_tick_adds_nothing(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    rule = add_rule(owner)
    alert_id, _ = add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    first = notifier.tick()
    again = notifier.tick()
    assert (first.enqueued, first.sent, again.enqueued, again.sent) == (1, 1, 0, 0)
    rows = outbox(owner)
    assert [(r.rule_id, r.alert_id, r.event, r.mode, r.status, r.attempts) for r in rows] == [
        (uuid.UUID(rule), uuid.UUID(alert_id), "opened", "immediate", "sent", 1)
    ]
    assert rows[0].sent_at is not None and rows[0].last_error is None
    assert len(smtp_server.state.messages) == 1
    mail = smtp_server.state.messages[0]
    assert mail.recipients == ["soc@example.org"] and mail.sender == "rogue@lab.test"
    assert f"{PUBLIC}/alerts/{alert_id}" in mail.body("plain")


def test_one_event_makes_one_row_per_rule_and_a_later_event_a_new_one(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner, name="a")
    add_rule(owner, name="b", recipients=["ops@example.org"])
    alert_id, _ = add_alert(api, owner, severity="medium")
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    assert sorted((r.rule_name, r.event) for r in outbox(owner)) == [("a", "opened"), ("b", "opened")]
    raise_to(owner, alert_id, "medium", "high")
    notifier.tick()
    notifier.tick()
    assert sorted((r.rule_name, r.event) for r in outbox(owner)) == [
        ("a", "opened"),
        ("a", "severity_raised"),
        ("b", "opened"),
        ("b", "severity_raised"),
    ]
    assert len(smtp_server.state.messages) == 4


def test_a_rule_matches_on_minimum_severity_event_kind_and_enabled(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    high_only = add_rule(owner, name="high only", min_severity="high")
    raised_only = add_rule(owner, name="raised only", events=["severity_raised"], min_severity="info")
    disabled = add_rule(owner, name="disabled", enabled=False)
    low_alert, _ = add_alert(api, owner, severity="low")
    high_alert, _ = add_alert(api, owner, severity="high")
    raise_to(owner, low_alert, "low", "medium")
    raise_to(owner, high_alert, "high", "low")  # a decrease never matches
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    got = {(r.rule_id, r.alert_id, r.event) for r in outbox(owner)}
    assert got == {
        (uuid.UUID(high_only), uuid.UUID(high_alert), "opened"),
        (uuid.UUID(raised_only), uuid.UUID(low_alert), "severity_raised"),
    }
    assert uuid.UUID(disabled) not in {r.rule_id for r in outbox(owner)}


def test_an_event_from_before_the_rule_or_from_an_analyst_never_matches(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    alert_id, _ = add_alert(api, owner, severity="medium", age="2 hours")
    add_event(owner, alert_id, "reopened", {}, analyst=True)
    add_event(owner, alert_id, "severity", {"from": "low", "to": "high"}, analyst=True)
    add_rule(owner)  # active_since is now: the 2-hour-old opened event predates it
    add_event(owner, alert_id, "note", {})
    add_event(owner, alert_id, "status", {"to": "triaged"})
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    assert outbox(owner) == []
    assert smtp_server.state.messages == []


def test_a_group_rule_matches_only_hosts_in_the_group(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    with owner.begin() as conn:
        group = str(conn.execute(text("INSERT INTO host_groups (name) VALUES ('lab-b') RETURNING id")).scalar_one())
    add_rule(owner, group_id=group)
    inside, inside_pk = add_alert(api, owner)
    outside, _ = add_alert(api, owner)
    set_outbox(
        owner,
        "INSERT INTO host_group_members (host_id, group_id) SELECT host_id, :g FROM sessions WHERE id = :pk",
        g=group,
        pk=inside_pk,
    )
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    assert [str(r.alert_id) for r in outbox(owner)] == [inside]
    assert outside


# -- content ---------------------------------------------------------------------------------------


def test_a_mail_has_no_command_text_unless_the_rule_opted_in(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner, name="plain")
    add_rule(owner, name="opted in", include_commands=True, recipients=["ops@example.org"])
    add_alert(api, owner, events=[("typed_line", f"echo {i}") for i in range(5)])
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    by_recipient = {m.recipients[0]: m for m in smtp_server.state.messages}
    plain, opted = by_recipient["soc@example.org"], by_recipient["ops@example.org"]
    for part in ("plain", "html"):
        assert "echo" not in plain.body(part)
    lines = [line for line in opted.body("plain").splitlines() if line.startswith("  $ ")]
    assert lines == ["  $ echo 2", "  $ echo 3", "  $ echo 4"]  # the three at and before the trigger, oldest first
    assert "echo" not in plain.raw.decode()


def test_the_host_name_never_adds_a_header(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    _, session_pk = add_alert(api, owner)
    set_outbox(
        owner,
        "UPDATE hosts SET name = 'web\r\nBcc: evil@example.org'"
        " WHERE id = (SELECT host_id FROM sessions WHERE id = :pk)",
        pk=session_pk,
    )
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    mail = smtp_server.state.messages[0]
    assert mail.message["Bcc"] is None and "\n" not in str(mail.message["Subject"])
    assert mail.recipients == ["soc@example.org"]
    assert "soc@example.org" not in mail.raw.decode()  # the envelope only; `To:` is the sender


# -- the hourly cap and the digest -----------------------------------------------------------------


def test_over_the_hourly_cap_the_rest_roll_into_the_digest_and_leave_in_one_mail(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner, name="busy", digest_hour=utc_hour(owner))
    alerts = [add_alert(api, owner)[0] for _ in range(5)]
    notifier = notifier_for(migrated, notifier_engine, smtp_server, rogue_notify_max_per_rule_hour=2)
    counts = notifier.tick()
    assert (counts.enqueued, counts.sent, counts.rolled) == (5, 2, 3)
    assert len(smtp_server.state.messages) == 2
    assert sorted((r.mode, r.status) for r in outbox(owner)) == [("digest", "queued")] * 3 + [("immediate", "sent")] * 2
    notifier.tick()  # the digest time of today has not passed for rows created now
    assert len(smtp_server.state.messages) == 2
    set_outbox(
        owner, "UPDATE notification_outbox SET created_at = now() - interval '90 minutes' WHERE status = 'queued'"
    )
    counts = notifier.tick()
    assert (counts.digests, counts.sent) == (1, 3)
    digest = smtp_server.state.messages[-1]
    assert digest.message["Subject"] == "[Rogue] Alert digest: 3 alerts to review"
    assert sum(f"/alerts/{a}" in digest.body("plain") for a in alerts) == 3
    assert {(r.mode, r.status) for r in outbox(owner)} == {("digest", "sent"), ("immediate", "sent")}
    assert notifier.tick().total() == 0  # nothing is sent twice


def test_a_digest_rule_sends_nothing_before_its_hour_and_one_mail_after(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    hour = utc_hour(owner)
    later = add_rule(owner, name="later", mode="daily_digest", digest_hour=(hour + 1) % 24)
    now = add_rule(owner, name="now", mode="daily_digest", digest_hour=hour, recipients=["ops@example.org"])
    a, _ = add_alert(api, owner)
    b, _ = add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    assert {r.mode for r in outbox(owner)} == {"digest"} and len(outbox(owner)) == 4
    assert smtp_server.state.messages == []
    # Rows from 90 minutes ago are before this hour's digest time, and after the one the "later" rule last had.
    set_outbox(owner, "UPDATE notification_outbox SET created_at = now() - interval '90 minutes'")
    notifier.tick()
    assert [m.recipients for m in smtp_server.state.messages] == [["ops@example.org"]]
    body = smtp_server.state.messages[0].body("plain")
    assert "2 alerts to review" in body and f"/alerts/{a}" in body and f"/alerts/{b}" in body
    by_rule = {str(r.rule_id): r.status for r in outbox(owner)}
    assert (by_rule[now], by_rule[later]) == ("sent", "queued")
    assert later


# -- failures, retries and what is stored ----------------------------------------------------------


def test_a_refused_recipient_fails_the_row_with_a_code_and_no_server_text(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    smtp_server.state.mode = "reject_rcpt"
    counts = notifier_for(migrated, notifier_engine, smtp_server).tick()
    assert (counts.sent, counts.failed) == (0, 1)
    (row,) = outbox(owner)
    assert (row.status, row.last_error, row.attempts, row.sent_at) == ("failed", "recipients_refused", 1, None)
    assert "secret-mailbox" not in row.last_error


def test_a_temporary_failure_is_retried_later_and_gives_up_after_five_attempts(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    (row,) = outbox(owner)
    assert (row.status, row.last_error, row.attempts) == ("queued", "rejected_451", 1)
    assert notifier.tick().total() == 0  # backed off: not due yet
    set_outbox(owner, "UPDATE notification_outbox SET next_attempt_at = now(), attempts = 4")
    assert notifier.tick().failed == 1
    (row,) = outbox(owner)
    assert (row.status, row.last_error, row.attempts) == ("failed", "rejected_451", 5)
    smtp_server.state.mode = "ok"
    assert notifier.tick().sent == 0 and smtp_server.state.messages == []


def test_a_retry_that_succeeds_clears_the_row_and_the_error_is_never_the_library_text(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    smtp_server.state.mode = "data_554"
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    (row,) = outbox(owner)
    assert (row.status, row.last_error) == ("failed", "rejected_554")
    set_outbox(owner, "UPDATE notification_outbox SET status = 'queued', next_attempt_at = now()")
    smtp_server.state.mode = "ok"
    assert notifier.tick().sent == 1
    (row,) = outbox(owner)
    assert (row.status, row.last_error, row.attempts) == ("sent", None, 2)


def test_a_connection_failure_leaves_the_row_queued_with_a_code(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine]
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    with FakeSmtp() as dead:
        port = dead.port
    notifier = notifier_for(
        migrated, notifier_engine, None, rogue_smtp_host="127.0.0.1", rogue_smtp_port=port, rogue_smtp_security="none"
    )
    notifier.tick()
    (row,) = outbox(owner)
    assert (row.status, row.last_error, row.attempts) == ("queued", "connect_failed", 1)


# -- claim, send outside the transaction, mark ------------------------------------------------------


def row_during_send(owner: Engine) -> dict[str, Any]:
    """What another connection sees while the SMTP call runs: the row's state, and whether its lock is free."""
    with owner.begin() as conn:
        found = conn.execute(
            text(
                "SELECT status, lease_expires_at > now() AS leased, attempts FROM notification_outbox"
                " FOR UPDATE NOWAIT"  # raises if the notifier still holds the row inside a transaction
            )
        ).all()
    return {"rows": [(r.status, r.leased, r.attempts) for r in found]}


@pytest.mark.parametrize("digest", [False, True])
def test_the_smtp_call_runs_with_the_rows_claimed_and_no_lock_held(
    migrated: Cluster,
    engines: tuple[Engine, Engine, Engine],
    smtp_server: FakeSmtp,
    monkeypatch: pytest.MonkeyPatch,
    digest: bool,
) -> None:
    api, notifier_engine, owner = engines
    if digest:
        add_rule(owner, mode="daily_digest", digest_hour=utc_hour(owner))
    else:
        add_rule(owner)
    for _ in range(2 if digest else 1):
        add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    seen: list[dict[str, Any]] = []
    real_send = smtp.send

    def spy(settings: Settings, message: Any, recipients: list[str]) -> Any:
        seen.append(row_during_send(owner))
        return real_send(settings, message, recipients)

    monkeypatch.setattr(smtp, "send", spy)
    notifier.tick()
    if digest:
        set_outbox(
            owner, "UPDATE notification_outbox SET created_at = now() - interval '90 minutes' WHERE status = 'queued'"
        )
        notifier.tick()
    expected = 2 if digest else 1
    assert seen == [{"rows": [("sending", True, 0)] * expected}]
    assert {(r.status, r.attempts) for r in outbox(owner)} == {("sent", 1)}
    assert len(smtp_server.state.messages) == 1


def test_a_notifier_that_dies_after_claiming_leaves_the_row_until_the_lease_ends_then_it_is_sent_once(
    migrated: Cluster,
    engines: tuple[Engine, Engine, Engine],
    smtp_server: FakeSmtp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, smtp_server)

    def die(settings: Settings, message: Any, recipients: list[str]) -> Any:
        raise KeyboardInterrupt  # not an Exception: nothing in the notifier catches it

    with monkeypatch.context() as patch:
        patch.setattr(smtp, "send", die)
        with pytest.raises(KeyboardInterrupt):
            notifier.tick()
    (row,) = outbox(owner)
    assert (row.status, row.attempts, smtp_server.state.messages) == ("sending", 0, [])
    assert notifier.tick().total() == 0  # leased: another tick leaves it alone
    set_outbox(owner, "UPDATE notification_outbox SET lease_expires_at = now() - interval '1 second'")
    counts = notifier.tick()
    assert (counts.reclaimed, counts.sent) == (1, 1)
    (row,) = outbox(owner)
    assert (row.status, row.attempts, row.last_error) == ("sent", 2, None)
    assert len(smtp_server.state.messages) == 1


def test_a_lease_that_expires_on_the_last_attempt_fails_the_row(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"  # the first tick only has to leave a row behind
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    smtp_server.state.mode = "ok"
    set_outbox(
        owner,
        "UPDATE notification_outbox SET status = 'sending', attempts = 4,"
        " lease_expires_at = now() - interval '1 second'",
    )
    counts = notifier.tick()
    assert (counts.reclaimed, counts.failed + counts.sent) == (1, 0)
    (row,) = outbox(owner)
    assert (row.status, row.attempts, row.last_error) == ("failed", 5, "lease_expired")
    assert smtp_server.state.messages == []


def test_a_finish_after_the_lease_was_reclaimed_does_not_overwrite_the_row(
    migrated: Cluster,
    engines: tuple[Engine, Engine, Engine],
    smtp_server: FakeSmtp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    real_send = smtp.send

    def slow(settings: Settings, message: Any, recipients: list[str]) -> Any:
        set_outbox(  # another notifier reclaims this row while the send is still in flight
            owner,
            "UPDATE notification_outbox SET status = 'queued', lease_expires_at = NULL, last_error = 'lease_expired'",
        )
        return real_send(settings, message, recipients)

    monkeypatch.setattr(smtp, "send", slow)
    notifier.tick()
    (row,) = outbox(owner)
    assert (row.status, row.last_error) == ("queued", "lease_expired")


def test_the_lease_columns_are_checked_by_the_table(engines: tuple[Engine, Engine, Engine]) -> None:
    owner = engines[2]
    set_outbox(
        owner,
        "INSERT INTO notification_outbox (kind, rule_name, recipient, mode)"
        " VALUES ('test', 't', 'a@example.org', 'immediate')",
    )
    for bad in (
        "UPDATE notification_outbox SET status = 'sending'",  # no lease
        "UPDATE notification_outbox SET lease_expires_at = now()",  # a lease on a queued row
    ):
        with pytest.raises(IntegrityError), owner.begin() as conn:
            conn.execute(text(bad))


def test_a_recipient_written_around_the_api_never_reaches_the_envelope(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner, recipients=["<x@example.org>"])
    add_alert(api, owner)
    counts = notifier_for(migrated, notifier_engine, smtp_server).tick()
    assert counts.failed == 1 and smtp_server.state.messages == []
    assert outbox(owner)[0].last_error == "no_recipients"


@pytest.mark.parametrize("bad", ["a@example.org\nBcc: x@example.org", "a b@example.org", "a@example.org\r"])
def test_the_table_itself_refuses_a_recipient_with_white_space_or_a_control_character(
    engines: tuple[Engine, Engine, Engine], bad: str
) -> None:
    with pytest.raises(IntegrityError):
        add_rule(engines[2], recipients=[bad])


def test_a_test_email_goes_to_its_recipient_only(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    _, notifier_engine, owner = engines
    set_outbox(
        owner,
        "INSERT INTO notification_outbox (kind, rule_name, recipient, mode)"
        " VALUES ('test', 'Test email', :r, 'immediate')",
        r="admin@example.org",
    )
    add_rule(owner)
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    (mail,) = smtp_server.state.messages
    assert (mail.recipients, mail.message["Subject"]) == (["admin@example.org"], "[Rogue] Test email")
    assert [(r.kind, r.status) for r in outbox(owner)] == [("test", "sent")]


# -- mail not configured, rules changed ------------------------------------------------------------


def test_without_mail_configured_events_are_recorded_as_skipped_and_nothing_is_sent(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_rule(owner, name="digest", mode="daily_digest")
    add_alert(api, owner)
    notifier = notifier_for(migrated, notifier_engine, None)
    counts = notifier.tick()
    assert (counts.enqueued, counts.sent, counts.skipped) == (2, 0, 0)
    assert {(r.status, r.last_error) for r in outbox(owner)} == {("skipped", "not_configured")}
    assert notifier.tick().total() == 0
    assert smtp_server.state.messages == [] and smtp_server.state.commands == []


def test_rows_queued_before_mail_was_turned_off_are_skipped_not_sent_later(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"
    notifier_for(migrated, notifier_engine, smtp_server).tick()
    assert [r.status for r in outbox(owner)] == ["queued"]
    counts = notifier_for(migrated, notifier_engine, None).tick()
    assert counts.skipped == 1
    assert [(r.status, r.last_error) for r in outbox(owner)] == [("skipped", "not_configured")]


def test_a_queued_row_of_a_rule_that_was_disabled_or_deleted_is_skipped(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp
) -> None:
    api, notifier_engine, owner = engines
    kept = add_rule(owner, name="kept")
    gone = add_rule(owner, name="gone")
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    assert [r.status for r in outbox(owner)] == ["queued", "queued"]
    set_outbox(owner, "UPDATE notification_rules SET enabled = false WHERE id = :r", r=kept)
    set_outbox(owner, "DELETE FROM notification_rules WHERE id = :r", r=gone)
    smtp_server.state.mode = "ok"
    set_outbox(owner, "UPDATE notification_outbox SET next_attempt_at = now()")
    notifier.tick()
    assert sorted((r.rule_name, r.status, r.last_error) for r in outbox(owner)) == [
        ("gone", "skipped", "rule_deleted"),
        ("kept", "skipped", "rule_disabled"),
    ]
    assert smtp_server.state.messages == []


def test_delivery_rows_past_the_retention_are_deleted_and_queued_ones_stay(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner)
    add_alert(api, owner)
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    notifier.tick()
    set_outbox(owner, "UPDATE notification_outbox SET created_at = now() - interval '40 days'")
    set_outbox(
        owner,
        "UPDATE notification_outbox SET status = 'failed' WHERE id = (SELECT id FROM notification_outbox LIMIT 1)",
    )
    # A new process on a host that booted 10 s ago (monotonic() counts from boot, as on a fresh CI runner): its first
    # housekeeping still runs. Real clocks hide this on any machine that has been up for an hour.
    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: 10.0))
    fresh = notifier_for(migrated, notifier_engine, smtp_server)
    fresh.housekeeping()
    assert [r.status for r in outbox(owner)] == ["queued"]


# -- grants ----------------------------------------------------------------------------------------

BLIND = [
    "event_context",
    "session_context",
    "ingest_batches",
    "users",
    "host_tokens",
    "enrollment_tokens",
    "auth_sessions",
    "trusted_devices",
    "rate_limits",
    "audit_log",
    "scores",
    "session_scores",
    "suppression_rules",
    "host_groups",
]


@pytest.mark.parametrize("table", BLIND)
def test_the_notifier_cannot_read_context_tables_or_credentials(migrated: Cluster, table: str) -> None:
    with migrated.connect(NOTIFIER) as conn, pytest.raises(DENIED):
        conn.execute(f"SELECT * FROM {table}")  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("table", BLIND)
def test_the_notifier_cannot_even_count_them(migrated: Cluster, table: str) -> None:
    with migrated.connect(NOTIFIER) as conn, pytest.raises(DENIED):
        conn.execute(f"SELECT count(*) FROM {table}")  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT batch_id FROM events",
        "SELECT redactions FROM events",
        "SELECT truncated FROM events",
        "SELECT * FROM events",
        "SELECT session_id FROM sessions",
        "SELECT * FROM sessions",
        "SELECT * FROM hosts",
        "SELECT kind FROM hosts",
    ],
)
def test_the_notifier_reads_only_the_columns_an_email_uses(migrated: Cluster, statement: str) -> None:
    with migrated.connect(NOTIFIER) as conn, pytest.raises(DENIED):
        conn.execute(statement)  # ty: ignore[no-matching-overload]


def test_the_notifier_reads_what_a_mail_says_and_only_writes_the_outbox(migrated: Cluster) -> None:
    with migrated.connect(NOTIFIER) as conn:
        conn.execute("SELECT id, name FROM hosts")
        conn.execute("SELECT id, host_id, uid FROM sessions")
        conn.execute("SELECT id, session_pk, seq, kind, text, status, nested_in FROM events")
        conn.execute("SELECT * FROM alerts")
        conn.execute("SELECT * FROM alert_events")
        conn.execute("SELECT * FROM notification_rules")
        for statement in (
            "UPDATE notification_rules SET enabled = false",
            "DELETE FROM notification_rules",
            "INSERT INTO notification_rules (name, recipients, events) VALUES ('x', ARRAY['a@b.co'], ARRAY['opened'])",
            "UPDATE alerts SET status = 'closed'",
            "DELETE FROM alert_events",
            "UPDATE events SET text = 'x'",
            "UPDATE hosts SET name = 'x'",
        ):
            with pytest.raises(DENIED):
                conn.execute(statement)


@pytest.mark.parametrize("role", [WORKER])
def test_the_worker_cannot_touch_the_notification_tables(migrated: Cluster, role: str) -> None:
    for table in ("notification_rules", "notification_outbox"):
        with migrated.connect(role) as conn, pytest.raises(DENIED):
            conn.execute(f"SELECT 1 FROM {table}")


def test_the_api_can_queue_a_test_email_but_not_edit_the_log(migrated: Cluster) -> None:
    with migrated.connect(API) as conn:
        conn.execute("SELECT count(*) FROM notification_outbox")
        conn.execute(
            "INSERT INTO notification_outbox (kind, rule_name, recipient, mode)"
            " VALUES ('test', 'Test email', 'a@b.co', 'immediate')"
        )
        for statement in ("UPDATE notification_outbox SET status = 'sent'", "DELETE FROM notification_outbox"):
            with pytest.raises(DENIED):
                conn.execute(statement)
    with migrated.connect(OWNER) as conn:
        conn.execute("DELETE FROM notification_outbox")


def test_the_notifier_logs_no_address_host_or_subject(
    migrated: Cluster, engines: tuple[Engine, Engine, Engine], smtp_server: FakeSmtp, caplog: pytest.LogCaptureFixture
) -> None:
    api, notifier_engine, owner = engines
    add_rule(owner, recipients=["very.private@example.org"])
    add_alert(api, owner)
    smtp_server.state.mode = "data_451"
    notifier = notifier_for(migrated, notifier_engine, smtp_server)
    with caplog.at_level("DEBUG", logger="rogue.notifier"):
        notifier.tick()
    assert not re.search(r"very\.private|example\.org|echo|web-|test-", caplog.text)
