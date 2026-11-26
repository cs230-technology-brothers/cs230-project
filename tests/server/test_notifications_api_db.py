"""Notification routes: roles, CSRF, validation (recipients, header injection), audit, the status, the test email and
the delivery log. What the notifier does with a rule is in `test_notifier_db.py`."""

import json
import secrets
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from rogue_server import notify

from .auth_util import AuthApp
from .read_util import NOW, Seed

BASE = "/api/v1/notifications"
RULES = f"{BASE}/rules"


def unique(prefix: str = "rule") -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def body(**fields: Any) -> dict[str, Any]:
    return {"name": unique(), "recipients": ["soc@example.org"], **fields}


@pytest.fixture
def mail(authapp_mail: AuthApp) -> Iterator[AuthApp]:
    authapp_mail.q("DELETE FROM notification_outbox")
    authapp_mail.q("DELETE FROM notification_rules")
    yield authapp_mail
    authapp_mail.q("DELETE FROM notification_outbox")
    authapp_mail.q("DELETE FROM notification_rules")
    authapp_mail.q("DELETE FROM host_groups")


@pytest.fixture
def unconfigured(authapp: AuthApp) -> Iterator[AuthApp]:
    authapp.q("DELETE FROM notification_outbox")
    authapp.q("DELETE FROM notification_rules")
    yield authapp
    authapp.q("DELETE FROM notification_outbox")
    authapp.q("DELETE FROM notification_rules")


def create(app: AuthApp, who: tuple[Any, str, str], **fields: Any) -> dict[str, Any]:
    response = app.send(who[0], "POST", RULES, who[1], body(**fields))
    assert response.status_code == 201, response.text
    return response.json()


def test_an_admin_creates_a_rule_and_an_analyst_reads_it(mail: AuthApp) -> None:
    admin = mail.signed_in("admin")
    made = create(mail, admin, recipients=["A@Example.ORG", "a@example.org", "b@example.org"], min_severity="high")
    assert made["recipients"] == ["A@example.org", "b@example.org"]  # the domain is lower-cased; the duplicate dropped
    assert (made["enabled"], made["min_severity"], made["mode"], made["digest_hour"]) == (True, "high", "immediate", 8)
    assert (made["include_commands"], made["group"], made["created_by"]) == (False, None, admin[2])
    assert made["events"] == list(notify.RULE_EVENTS)
    listed = mail.signed_in("analyst")[0].get(RULES)
    assert listed.status_code == 200
    assert [r["id"] for r in listed.json()["items"]] == [made["id"]]


def test_reads_need_a_session_and_writes_need_an_admin(mail: AuthApp) -> None:
    made = create(mail, mail.signed_in("admin"))
    for path in (f"{BASE}/status", RULES, f"{BASE}/deliveries"):
        assert mail.new_client().get(path).status_code == 401
    assert mail.new_client().post(RULES, json=body()).status_code == 401
    analyst, csrf, _ = mail.signed_in("analyst")
    for path in (f"{BASE}/status", RULES, f"{BASE}/deliveries"):
        assert analyst.get(path).status_code == 200
    assert mail.send(analyst, "POST", RULES, csrf, body()).status_code == 403
    assert mail.send(analyst, "PATCH", f"{RULES}/{made['id']}", csrf, {"enabled": False}).status_code == 403
    assert mail.send(analyst, "DELETE", f"{RULES}/{made['id']}", csrf).status_code == 403
    assert mail.send(analyst, "POST", f"{BASE}/test", csrf, {"recipient": "soc@example.org"}).status_code == 403
    assert mail.q("SELECT count(*) AS n FROM notification_rules")[0].n == 1
    assert mail.signed_in("admin", must_change=True)[0].get(RULES).status_code == 403


def test_the_writes_need_the_csrf_token_and_a_same_origin_request(mail: AuthApp) -> None:
    client, csrf, _ = mail.signed_in("admin")
    made = create(mail, (client, csrf, ""))
    calls = [
        ("POST", RULES, body()),
        ("PATCH", f"{RULES}/{made['id']}", {"enabled": False}),
        ("DELETE", f"{RULES}/{made['id']}", None),
        ("POST", f"{BASE}/test", {"recipient": "soc@example.org"}),
    ]
    for method, path, payload in calls:
        assert mail.send(client, method, path, None, payload).status_code == 403
        assert mail.send(client, method, path, "wrong", payload).status_code == 403
        origin = {"Origin": "https://evil.test"}
        assert mail.send(client, method, path, csrf, payload, headers=origin).status_code == 403
    assert mail.q("SELECT count(*) AS n FROM notification_rules")[0].n == 1
    assert mail.q("SELECT count(*) AS n FROM notification_outbox")[0].n == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"name": ""},
        {"name": "x" * (notify.MAX_NAME + 1)},
        {"name": "a\nBcc: evil@example.org"},
        {"recipients": []},
        {"recipients": ["not-an-address"]},
        {"recipients": ["a@example.org\nBcc: evil@example.org"]},
        {"recipients": ["a@example.org\r\n"]},
        {"recipients": ["a@example.org, b@example.org"]},
        {"recipients": ["Mallory <a@example.org>"]},
        {"recipients": ['"a b"@example.org']},
        {"recipients": ["a@localhost"]},
        {"recipients": ["a@[10.0.0.1]"]},
        {"recipients": ["a@example.org\x00"]},
        {"recipients": [f"{'x' * 65}@example.org"]},
        {"recipients": [f"u{i}@example.org" for i in range(notify.MAX_RECIPIENTS + 1)]},
        {"recipients": "a@example.org"},
        {"recipients": [1]},
        {"min_severity": "critical"},
        {"events": []},
        {"events": ["closed"]},
        {"mode": "weekly"},
        {"digest_hour": 24},
        {"digest_hour": -1},
        {"digest_hour": "8"},
        {"include_commands": "yes"},
        {"enabled": None},
        {"group_id": "not-a-uuid"},
        {"extra": 1},
    ],
)
def test_a_bad_rule_is_refused(mail: AuthApp, bad: dict[str, Any]) -> None:
    client, csrf, _ = mail.signed_in("admin")
    response = mail.send(client, "POST", RULES, csrf, body(**bad))
    assert response.status_code == 422, bad
    assert response.json() == {"error": "invalid_request"}
    assert mail.q("SELECT count(*) AS n FROM notification_rules")[0].n == 0


def test_twenty_recipients_are_accepted(mail: AuthApp) -> None:
    made = create(mail, mail.signed_in("admin"), recipients=[f"u{i}@example.org" for i in range(notify.MAX_RECIPIENTS)])
    assert len(made["recipients"]) == notify.MAX_RECIPIENTS


def test_the_database_refuses_a_recipient_with_white_space(mail: AuthApp) -> None:
    with pytest.raises(Exception, match="notification_rules_check|check constraint"):
        mail.q(
            "INSERT INTO notification_rules (name, recipients, events)"
            " VALUES ('x', ARRAY[E'a@example.org\\nBcc: b@c.d'], ARRAY['opened'])"
        )


def test_a_rule_needs_a_real_group(mail: AuthApp) -> None:
    client, csrf, _ = mail.signed_in("admin")
    missing = mail.send(client, "POST", RULES, csrf, body(group_id=str(uuid.uuid4())))
    assert (missing.status_code, missing.json()) == (422, {"error": "unknown_group"})
    group_id = str(mail.q("INSERT INTO host_groups (name) VALUES (:n) RETURNING id", n=unique("g"))[0].id)
    made = create(mail, (client, csrf, ""), group_id=group_id)
    assert made["group"]["id"] == group_id
    widened = mail.send(client, "PATCH", f"{RULES}/{made['id']}", csrf, {"group_id": None})
    assert widened.status_code == 200 and widened.json()["group"] is None
    gone = mail.send(client, "PATCH", f"{RULES}/{made['id']}", csrf, {"group_id": str(uuid.uuid4())})
    assert (gone.status_code, gone.json()) == (422, {"error": "unknown_group"})


def test_a_rule_for_a_deleted_group_goes_with_it(mail: AuthApp) -> None:
    group_id = str(mail.q("INSERT INTO host_groups (name) VALUES (:n) RETURNING id", n=unique("g"))[0].id)
    create(mail, mail.signed_in("admin"), group_id=group_id)
    mail.q("DELETE FROM host_groups WHERE id = :g", g=group_id)
    assert mail.q("SELECT count(*) AS n FROM notification_rules")[0].n == 0


def test_the_number_of_rules_is_capped(mail: AuthApp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notify, "MAX_RULES", 2)
    who = mail.signed_in("admin")
    create(mail, who)
    create(mail, who)
    over = mail.send(who[0], "POST", RULES, who[1], body())
    assert (over.status_code, over.json()) == (409, {"error": "too_many_rules"})


def test_a_rule_is_updated(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    made = create(mail, who)
    path = f"{RULES}/{made['id']}"
    new_name = unique("renamed")
    patched = mail.send(
        who[0],
        "PATCH",
        path,
        who[1],
        {
            "name": new_name,
            "recipients": ["x@example.org"],
            "min_severity": "low",
            "events": ["reopened", "opened"],
            "mode": "daily_digest",
            "digest_hour": 17,
            "include_commands": True,
            "enabled": False,
        },
    )
    assert patched.status_code == 200, patched.text
    got = patched.json()
    assert (got["name"], got["recipients"], got["min_severity"], got["mode"], got["digest_hour"]) == (
        new_name,
        ["x@example.org"],
        "low",
        "daily_digest",
        17,
    )
    assert (got["events"], got["include_commands"], got["enabled"]) == (["opened", "reopened"], True, False)
    for bad in ({}, {"name": None}, {"recipients": None}, {"mode": "x"}, {"recipients": ["bad"]}, {"id": "x"}):
        assert mail.send(who[0], "PATCH", path, who[1], bad).status_code == 422, bad
    missing = f"{RULES}/{uuid.uuid4()}"
    assert mail.send(who[0], "PATCH", missing, who[1], {"enabled": True}).status_code == 404
    assert mail.send(who[0], "DELETE", missing, who[1]).status_code == 404


def test_turning_a_rule_on_starts_it_from_now(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    made = create(mail, who, enabled=False)
    mail.q("UPDATE notification_rules SET active_since = now() - interval '2 days' WHERE id = :i", i=made["id"])
    mail.send(who[0], "PATCH", f"{RULES}/{made['id']}", who[1], {"name": unique()})
    stale = mail.q("SELECT active_since < now() - interval '1 day' AS old FROM notification_rules")[0].old
    assert stale is True
    mail.send(who[0], "PATCH", f"{RULES}/{made['id']}", who[1], {"enabled": True})
    assert mail.q("SELECT active_since > now() - interval '1 minute' AS fresh FROM notification_rules")[0].fresh


def test_widening_an_enabled_rule_starts_it_from_now_too(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    made = create(mail, who, enabled=True, min_severity="high")
    path = f"{RULES}/{made['id']}"
    for change in ({"min_severity": "low"}, {"events": ["opened", "reopened"]}, {"events": ["opened"]}):
        mail.q("UPDATE notification_rules SET active_since = now() - interval '2 days' WHERE id = :i", i=made["id"])
        assert mail.send(who[0], "PATCH", path, who[1], change).status_code == 200
        fresh = mail.q("SELECT active_since > now() - interval '1 minute' AS fresh FROM notification_rules")[0].fresh
        assert fresh, change
    mail.q("UPDATE notification_rules SET active_since = now() - interval '2 days' WHERE id = :i", i=made["id"])
    mail.send(who[0], "PATCH", path, who[1], {"name": unique(), "include_commands": True})
    assert mail.q("SELECT active_since < now() - interval '1 day' AS old FROM notification_rules")[
        0
    ].old  # not matching


def test_a_rule_is_deleted(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    made = create(mail, who)
    assert mail.send(who[0], "DELETE", f"{RULES}/{made['id']}", who[1]).status_code == 204
    assert who[0].get(RULES).json() == {"items": []}


def test_every_write_is_audited_with_recipients_and_no_settings(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    made = create(mail, who, recipients=["audited@example.org"])
    mail.send(who[0], "PATCH", f"{RULES}/{made['id']}", who[1], {"mode": "daily_digest", "name": unique()})
    mail.send(who[0], "PATCH", f"{RULES}/{made['id']}", who[1], {"mode": "daily_digest"})  # no change, no row
    mail.send(who[0], "DELETE", f"{RULES}/{made['id']}", who[1])
    created = mail.audit("notification_rule.created", target_id=made["id"])
    updated = mail.audit("notification_rule.updated", target_id=made["id"])
    deleted = mail.audit("notification_rule.deleted", target_id=made["id"])
    assert (len(created), len(updated), len(deleted)) == (1, 1, 1)
    admin_id = str(mail.q("SELECT id FROM users WHERE email = :e", e=who[2])[0].id)
    assert (created[0].actor_type, created[0].actor_id) == ("user", admin_id)
    assert created[0].detail["recipients"] == ["audited@example.org"]
    assert set(updated[0].detail["fields"]) == {"name", "mode"}
    assert updated[0].detail["new_mode"] == "daily_digest"
    assert "mail.lab.test" not in str([created[0].detail, updated[0].detail, deleted[0].detail])


def test_a_denied_write_is_audited_as_denied(mail: AuthApp) -> None:
    client, csrf, _ = mail.signed_in("analyst")
    mail.send(client, "POST", RULES, csrf, body())
    assert mail.audit("authz.denied", target_id=f"POST {RULES}")


def test_an_analyst_sees_that_mail_is_configured_but_not_the_smtp_address(mail: AuthApp) -> None:
    got = mail.signed_in("analyst")[0].get(f"{BASE}/status").json()
    assert got["configured"] is True
    assert (got["from_address"], got["host"], got["port"], got["security"]) == ("rogue@lab.test", None, None, None)
    assert "mail.lab.test" not in str(got)


def test_the_status_says_what_is_configured_to_an_admin_without_credentials(mail: AuthApp) -> None:
    got = mail.signed_in("admin")[0].get(f"{BASE}/status").json()
    assert got["configured"] is True
    assert (got["from_address"], got["host"], got["port"], got["security"]) == (
        "rogue@lab.test",
        "mail.lab.test",
        587,
        "starttls",
    )
    assert set(got) == {
        "configured",
        "from_address",
        "host",
        "port",
        "security",
        "max_per_rule_hour",
        "window_hours",
        "counts",
        "last_sent_at",
        "last_failed_at",
        "last_error",
        "last_error_text",
    }
    assert got["counts"] == {"queued": 0, "sent": 0, "failed": 0, "skipped": 0}


def test_unconfigured_mail_keeps_rules_editable_and_sends_nothing(unconfigured: AuthApp) -> None:
    who = unconfigured.signed_in("admin")
    status = who[0].get(f"{BASE}/status").json()
    assert (status["configured"], status["from_address"], status["host"], status["port"]) == (False, None, None, None)
    made = create(unconfigured, who)
    assert unconfigured.send(who[0], "PATCH", f"{RULES}/{made['id']}", who[1], {"enabled": False}).status_code == 200
    test = unconfigured.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    assert (test.status_code, test.json()) == (409, {"error": "not_configured"})
    assert unconfigured.q("SELECT count(*) AS n FROM notification_outbox")[0].n == 0


def test_a_test_email_goes_only_to_a_rule_recipient_or_the_admin(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    create(mail, who, recipients=["soc@example.org"])
    for recipient in ("soc@example.org", "SOC@EXAMPLE.ORG", who[2]):
        sent = mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": recipient})
        assert sent.status_code == 202, sent.text
        assert (sent.json()["kind"], sent.json()["status"], sent.json()["recipient"]) == (
            "test",
            "queued",
            notify.check_address(recipient),
        )
    for other in ("stranger@example.org", "x@example.org\nBcc: y@example.org", "nonsense"):
        refused = mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": other})
        assert refused.status_code == 422
    assert refused.json() == {"error": "invalid_request"}
    stranger = mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": "stranger@example.org"})
    assert stranger.json() == {"error": "recipient_not_allowed"}
    assert mail.q("SELECT count(*) AS n FROM notification_outbox WHERE kind = 'test'")[0].n == 3
    assert len(mail.audit("notification.test_requested")) == 3


def test_test_emails_are_rate_limited_per_admin(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    for _ in range(5):
        assert mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]}).status_code == 202
    over = mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    assert (over.status_code, over.json()) == (429, {"error": "rate_limited"})
    assert int(over.headers["Retry-After"]) >= 1
    other = mail.signed_in("admin")
    assert mail.send(other[0], "POST", f"{BASE}/test", other[1], {"recipient": other[2]}).status_code == 202


def test_the_deliveries_are_paged_newest_first(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    for _ in range(3):
        mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    first = who[0].get(f"{BASE}/deliveries", params={"limit": 2}).json()
    assert len(first["items"]) == 2 and first["next_cursor"]
    second = who[0].get(f"{BASE}/deliveries", params={"limit": 2, "cursor": first["next_cursor"]}).json()
    assert len(second["items"]) == 1 and second["next_cursor"] is None
    ids = [d["id"] for d in first["items"] + second["items"]]
    assert len(set(ids)) == 3
    assert first["items"][0]["rule"] == {"id": None, "name": "Test email"}
    assert who[0].get(f"{BASE}/deliveries", params={"cursor": "garbage"}).json() == {"error": "invalid_cursor"}
    assert who[0].get(f"{BASE}/deliveries", params={"limit": 0}).status_code == 422
    assert who[0].get(f"{BASE}/deliveries", params={"limit": 201}).status_code == 422


def test_a_delivery_has_a_readable_title(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    seed = Seed(mail)
    host = seed.host(name="web-01")
    alert = seed.alert(seed.session(host, last=NOW), "high")
    event = mail.q(
        "INSERT INTO alert_events (alert_id, kind, data) VALUES (:a, 'opened', '{}') RETURNING id", a=uuid.UUID(alert)
    )[0].id
    mail.q(
        "INSERT INTO notification_outbox (kind, rule_name, alert_id, alert_event_id, event, facts, mode)"
        " VALUES ('alert', 'Rule', :a, :e, 'opened', CAST(:f AS jsonb), 'immediate')",
        a=uuid.UUID(alert),
        e=event,
        f=json.dumps({"host": "web-01", "severity": "high"}),
    )
    titles = {d["kind"]: d["title"] for d in who[0].get(f"{BASE}/deliveries").json()["items"]}
    assert titles == {"alert": "Possible AI agent on web-01", "test": "Test email"}


def test_a_failed_delivery_and_the_status_say_why_in_words_beside_the_code(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    mail.q("UPDATE notification_outbox SET status = 'failed', last_error = 'connect_failed'")
    (item,) = who[0].get(f"{BASE}/deliveries").json()["items"]
    assert (item["status"], item["status_text"]) == ("failed", "Failed")
    assert (item["last_error"], item["error_text"]) == ("connect_failed", "Couldn't connect to the mail server")
    status = who[0].get(f"{BASE}/status").json()
    assert (status["last_error"], status["last_error_text"]) == (
        "connect_failed",
        "Couldn't connect to the mail server",
    )
    mail.q("UPDATE notification_outbox SET status = 'queued', last_error = NULL")
    (item,) = who[0].get(f"{BASE}/deliveries").json()["items"]
    assert (item["status_text"], item["error_text"]) == ("Waiting to be sent", None)


def test_a_row_being_sent_is_queued_to_the_api(mail: AuthApp) -> None:
    who = mail.signed_in("admin")
    mail.send(who[0], "POST", f"{BASE}/test", who[1], {"recipient": who[2]})
    mail.q("UPDATE notification_outbox SET status = 'sending', lease_expires_at = now() + interval '2 minutes'")
    assert who[0].get(f"{BASE}/status").json()["counts"]["queued"] == 1
    (item,) = who[0].get(f"{BASE}/deliveries").json()["items"]
    assert (item["status"], item["last_error"]) == ("queued", None)
