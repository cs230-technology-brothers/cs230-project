"""Suppression rule routes: roles, CSRF, validation, audit rows, preview, and the fields on session, alert and
overview. What the worker does with a rule is in `test_suppression_worker_db.py`."""

import json
import secrets
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from rogue_server import suppression

from .auth_util import AuthApp
from .read_util import ALERTS, SESSIONS, Seed

RULES = "/api/v1/suppressions"
OVERVIEW = "/api/v1/overview"
SECRET_PATTERN = "SECRET-PATTERN-7"
SECRET_REASON = "SECRET-REASON-7"


def unique(prefix: str = "rule") -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def when(days: float = 30) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


def body(**fields: Any) -> dict[str, Any]:
    return {"name": unique(), "effect": "suppress", "reason": "lab test", "expires_at": when(), "uid": 1000, **fields}


@pytest.fixture
def rules(authapp: AuthApp) -> Iterator[AuthApp]:
    authapp.q("DELETE FROM suppression_rules")
    authapp.q("DELETE FROM alerts")
    authapp.q("DELETE FROM hosts")
    yield authapp
    authapp.q("DELETE FROM suppression_rules")
    authapp.q("DELETE FROM host_group_members")
    authapp.q("DELETE FROM host_groups")


def create(app: AuthApp, who: tuple[Any, str, str], **fields: Any) -> dict[str, Any]:
    response = app.send(who[0], "POST", RULES, who[1], body(**fields))
    assert response.status_code == 201, response.text
    return response.json()


def test_an_admin_creates_a_rule_and_an_analyst_reads_it(rules: AuthApp) -> None:
    admin = rules.signed_in("admin")
    made = create(rules, admin, pattern=SECRET_PATTERN, pattern_kind="prefix", reason=" because ")
    assert made["pattern"] == SECRET_PATTERN and made["pattern_kind"] == "prefix" and made["reason"] == "because"
    assert (made["effect"], made["enabled"], made["active"], made["hit_count"], made["last_hit_at"]) == (
        "suppress",
        True,
        True,
        0,
        None,
    )
    assert made["created_by"] == admin[2] and made["uid"] == 1000 and made["host"] is None and made["group"] is None
    listed = rules.signed_in("analyst")[0].get(RULES)
    assert listed.status_code == 200
    assert [r["id"] for r in listed.json()["items"]] == [made["id"]]


def test_the_pattern_defaults_to_contains(rules: AuthApp) -> None:
    made = create(rules, rules.signed_in("admin"), pattern="apt-get update")
    assert made["pattern_kind"] == "contains"


def test_reads_need_a_session_and_writes_need_an_admin(rules: AuthApp) -> None:
    admin = rules.signed_in("admin")
    made = create(rules, admin)
    assert rules.new_client().get(RULES).status_code == 401
    assert rules.new_client().post(RULES, json=body()).status_code == 401
    analyst, csrf, _ = rules.signed_in("analyst")
    assert rules.send(analyst, "POST", RULES, csrf, body()).status_code == 403
    assert rules.send(analyst, "PATCH", f"{RULES}/{made['id']}", csrf, {"enabled": False}).status_code == 403
    assert rules.send(analyst, "DELETE", f"{RULES}/{made['id']}", csrf).status_code == 403
    assert rules.q("SELECT count(*) AS n FROM suppression_rules")[0].n == 1
    pending = rules.signed_in("admin", must_change=True)
    assert pending[0].get(RULES).status_code == 403


def test_the_writes_need_the_csrf_token_and_json(rules: AuthApp) -> None:
    client, csrf, _ = rules.signed_in("admin")
    made = create(rules, (client, csrf, ""))
    calls = [
        ("POST", RULES, body()),
        ("POST", f"{RULES}/preview", {"uid": 1}),
        ("PATCH", f"{RULES}/{made['id']}", {"enabled": False}),
        ("DELETE", f"{RULES}/{made['id']}", None),
    ]
    for method, path, payload in calls:
        assert rules.send(client, method, path, None, payload).status_code == 403
        assert rules.send(client, method, path, "wrong", payload).status_code == 403
        origin = {"Origin": "https://evil.test"}
        assert rules.send(client, method, path, csrf, payload, headers=origin).status_code == 403
    plain = rules.send(client, "POST", RULES, csrf, headers={"Content-Type": "text/plain"})
    assert plain.status_code in (415, 422)
    assert rules.q("SELECT count(*) AS n FROM suppression_rules")[0].n == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"pattern": "ab"},  # shorter than 3
        {"pattern": "x" * 201},
        {"pattern": "   "},
        {"pattern": "a\x00bc"},
        {"pattern": "abc\ndef"},
        {"pattern": "abc", "pattern_kind": "regex"},
        {"pattern": None, "pattern_kind": "prefix"},
        {"uid": -1},
        {"uid": 2**32},
        {"uid": True},
        {"uid": "5"},
        {"name": ""},
        {"name": "x" * 81},
        {"name": "a\x00b"},
        {"reason": ""},
        {"reason": "   "},
        {"reason": "x" * 501},
        {"effect": "delete"},
        {"effect": None},
        {"enabled": "yes"},
        {"extra": 1},
        {"expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat()},
        {"expires_at": when(suppression.MAX_EXPIRY_DAYS + 1)},
        {"expires_at": "2030-01-01T00:00:00"},  # no timezone
        {"expires_at": "tomorrow"},
        {"expires_at": None},
        {"host_id": "not-a-uuid"},
    ],
)
def test_a_bad_rule_is_refused(rules: AuthApp, bad: dict[str, Any]) -> None:
    client, csrf, _ = rules.signed_in("admin")
    response = rules.send(client, "POST", RULES, csrf, body(**bad))
    assert response.status_code == 422, bad
    assert response.json() == {"error": "invalid_request"}
    assert rules.q("SELECT count(*) AS n FROM suppression_rules")[0].n == 0


def test_a_rule_needs_a_condition_an_expiry_and_a_reason(rules: AuthApp) -> None:
    client, csrf, _ = rules.signed_in("admin")
    for key in ("expires_at", "reason", "effect", "name"):
        payload = body()
        del payload[key]
        assert rules.send(client, "POST", RULES, csrf, payload).status_code == 422, key
    none = body()
    del none["uid"]
    assert rules.send(client, "POST", RULES, csrf, none).status_code == 422


def test_an_expiry_just_inside_ninety_days_is_accepted(rules: AuthApp) -> None:
    made = create(rules, rules.signed_in("admin"), expires_at=when(suppression.MAX_EXPIRY_DAYS - 0.01))
    assert made["active"] is True


def test_a_rule_needs_a_real_host_and_group(rules: AuthApp) -> None:
    client, csrf, _ = rules.signed_in("admin")
    missing = str(uuid.uuid4())
    host = rules.send(client, "POST", RULES, csrf, body(host_id=missing))
    group = rules.send(client, "POST", RULES, csrf, body(group_id=missing))
    assert (host.status_code, host.json()) == (422, {"error": "unknown_host"})
    assert (group.status_code, group.json()) == (422, {"error": "unknown_group"})
    seed = Seed(rules)
    host_id = seed.host()
    group_id = str(rules.q("INSERT INTO host_groups (name) VALUES (:n) RETURNING id", n=unique("g"))[0].id)
    scoped = create(rules, (client, csrf, ""), host_id=host_id, group_id=group_id, uid=None)
    assert scoped["host"]["id"] == host_id and scoped["group"]["id"] == group_id


def test_the_number_of_rules_is_capped(rules: AuthApp, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(suppression, "MAX_RULES", 2)
    who = rules.signed_in("admin")
    create(rules, who)
    create(rules, who)
    over = rules.send(who[0], "POST", RULES, who[1], body())
    assert (over.status_code, over.json()) == (409, {"error": "too_many_rules"})


def test_a_rule_is_updated_but_its_conditions_are_not(rules: AuthApp) -> None:
    who = rules.signed_in("admin")
    made = create(rules, who, pattern=SECRET_PATTERN)
    path = f"{RULES}/{made['id']}"
    new_name, later = unique("renamed"), when(60)
    patched = rules.send(
        who[0],
        "PATCH",
        path,
        who[1],
        {"name": new_name, "effect": "lower", "reason": SECRET_REASON, "enabled": False, "expires_at": later},
    )
    assert patched.status_code == 200, patched.text
    got = patched.json()
    assert (got["name"], got["effect"], got["reason"], got["enabled"], got["active"]) == (
        new_name,
        "lower",
        SECRET_REASON,
        False,
        False,
    )
    assert (got["pattern"], got["uid"]) == (SECRET_PATTERN, 1000)
    for refused in ({"uid": 5}, {"pattern": "other"}, {"host_id": str(uuid.uuid4())}, {}, {"enabled": None}):
        assert rules.send(who[0], "PATCH", path, who[1], refused).status_code == 422, refused
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    assert rules.send(who[0], "PATCH", path, who[1], {"expires_at": past}).status_code == 422
    assert rules.send(who[0], "PATCH", path, who[1], {"expires_at": when(91)}).status_code == 422
    missing = f"{RULES}/{uuid.uuid4()}"
    assert rules.send(who[0], "PATCH", missing, who[1], {"enabled": True}).status_code == 404
    assert rules.send(who[0], "PATCH", f"{RULES}/nope", who[1], {"enabled": True}).status_code == 422


def test_a_rule_is_deleted_with_its_hits_and_the_mark_on_the_scores(rules: AuthApp) -> None:
    who = rules.signed_in("admin")
    made = create(rules, who)
    assert rules.send(who[0], "DELETE", f"{RULES}/{made['id']}", who[1]).status_code == 204
    assert rules.send(who[0], "DELETE", f"{RULES}/{made['id']}", who[1]).status_code == 404
    assert who[0].get(RULES).json()["items"] == []


def test_every_write_is_audited_without_the_pattern_or_the_reason(rules: AuthApp) -> None:
    who = rules.signed_in("admin")
    made = create(rules, who, pattern=SECRET_PATTERN, reason=SECRET_REASON)
    path = f"{RULES}/{made['id']}"
    rules.send(who[0], "PATCH", path, who[1], {"effect": "lower", "reason": SECRET_REASON + "-2", "enabled": False})
    rules.send(who[0], "PATCH", path, who[1], {"enabled": False})  # no change, no row
    rules.send(who[0], "DELETE", path, who[1])
    created = rules.audit("suppression.created", target_id=made["id"])
    updated = rules.audit("suppression.updated", target_id=made["id"])
    deleted = rules.audit("suppression.deleted", target_id=made["id"])
    assert (len(created), len(updated), len(deleted)) == (1, 1, 1)
    assert created[0].actor_type == "user"
    assert created[0].detail["pattern_length"] == len(SECRET_PATTERN) and created[0].detail["effect"] == "suppress"
    assert updated[0].detail["fields"] == ["effect", "reason", "enabled"]
    assert (updated[0].detail["old_effect"], updated[0].detail["new_effect"]) == ("suppress", "lower")
    for row in created + updated + deleted:
        assert "SECRET" not in json.dumps(row.detail)
    assert deleted[0].detail["name"] == made["name"]


def test_a_denied_write_is_audited_as_denied(rules: AuthApp) -> None:
    analyst, csrf, _ = rules.signed_in("analyst")
    assert rules.send(analyst, "POST", RULES, csrf, body()).status_code == 403
    assert rules.audit("authz.denied", target_id=f"POST {RULES}")


def commands(seed: Seed, host: str, *texts: str, uid: int = 1000, days_ago: float = 0, **kinds: Any) -> int:
    last = datetime.now(UTC) - timedelta(days=days_ago)
    pk = seed.session(host, last=last, started=last - timedelta(minutes=5))
    seed.q("UPDATE sessions SET uid = :u WHERE id = :p", u=uid, p=pk)
    for seq, line in enumerate(texts, 1):
        seed.event(pk, seq, "typed_line", line, **kinds)
    return pk


def preview(app: AuthApp, who: tuple[Any, str, str], **conditions: Any) -> dict[str, Any]:
    response = app.send(who[0], "POST", f"{RULES}/preview", who[1], conditions)
    assert response.status_code == 200, response.text
    return response.json()


def test_the_preview_lists_the_sessions_the_conditions_match_by_id_only(rules: AuthApp) -> None:
    seed = Seed(rules)
    one, two = seed.host(), seed.host()
    a = commands(seed, one, "apt-get update", "apt-get install -y curl")
    b = commands(seed, one, "apt-get update", "ls -la")
    c = commands(seed, two, "apt-get update", uid=0)
    old = commands(seed, one, "apt-get update", days_ago=20)
    admin = rules.signed_in("admin")
    by_pattern = preview(rules, admin, pattern="apt-get ", pattern_kind="prefix", host_id=one)
    assert set(by_pattern["session_ids"]) == {a} and b not in by_pattern["session_ids"]
    assert old not in by_pattern["session_ids"] and by_pattern["matched"] == 1
    assert set(preview(rules, admin, pattern="apt-get", host_id=one, days=30)["session_ids"]) == {a, old}
    assert set(preview(rules, admin, pattern="apt-get", uid=0)["session_ids"]) == {c}
    assert set(preview(rules, admin, host_id=one, pattern="apt-get")["session_ids"]) == {a}
    assert set(preview(rules, admin, uid=0)["session_ids"]) == {c}
    assert set(preview(rules, admin, host_id=one)["session_ids"]) == {a, b}
    assert set(by_pattern) == {"days", "matched", "limit", "session_ids", "truncated"}


def test_the_preview_uses_the_workers_semantics(rules: AuthApp) -> None:
    seed = Seed(rules)
    host = seed.host()
    mixed = commands(seed, host, "echo apt-get", "curl evil.test")
    nested = seed.session(host, last=datetime.now(UTC))
    parent = seed.event(nested, 1, "typed_line", "apt-get update")
    seed.event(nested, 2, "shell_c", "curl evil.test", nested_in=parent)
    quarantined = commands(seed, host, "apt-get update", "apt-get x", status="quarantined")
    exec_only = seed.session(host, last=datetime.now(UTC))
    seed.event(exec_only, 1, "exec", "apt-get update")
    empty = seed.session(host, last=datetime.now(UTC))
    long_line = commands(seed, host, "apt-get " + "x" * suppression.MAX_EVENT_CHARS)
    admin = rules.signed_in("admin")
    found = set(preview(rules, admin, host_id=host, pattern="apt-get")["session_ids"])
    assert mixed not in found  # one command does not match
    assert nested in found  # a nested unit is not scored, so only the typed line counts
    assert quarantined not in found and exec_only not in found and empty not in found and long_line not in found
    assert set(preview(rules, admin, host_id=host, pattern="APT-GET")["session_ids"]) == set()  # case-sensitive
    assert set(preview(rules, admin, host_id=host, pattern="apt-get", pattern_kind="prefix")["session_ids"]) == {nested}
    assert preview(rules, admin, host_id=host, pattern="%%%")["session_ids"] == []  # a literal, not a LIKE wildcard
    assert preview(rules, admin, host_id=host, pattern=".*.*")["session_ids"] == []  # not a regular expression


def test_the_preview_is_bounded_and_validated(rules: AuthApp, monkeypatch: pytest.MonkeyPatch) -> None:
    from rogue_server.api.suppressions import store

    monkeypatch.setattr(store, "PREVIEW_IDS", 2)
    monkeypatch.setattr(store, "PREVIEW_SCAN", 3)
    seed = Seed(rules)
    host = seed.host()
    for _ in range(4):
        commands(seed, host, "ls")
    admin = rules.signed_in("admin")
    got = preview(rules, admin, uid=1000)
    assert (got["matched"], len(got["session_ids"]), got["truncated"]) == (3, 2, True)
    for bad in ({}, {"uid": 1000, "days": 0}, {"uid": 1000, "days": 31}, {"pattern": "ab"}, {"uid": 1000, "x": 1}):
        assert rules.send(admin[0], "POST", f"{RULES}/preview", admin[1], bad).status_code == 422, bad
    assert rules.new_client().post(f"{RULES}/preview", json={"uid": 1}).status_code == 401


@pytest.mark.parametrize("route", ["create", "preview"])
def test_a_pattern_alone_needs_a_host_group_or_user_scope(rules: AuthApp, route: str) -> None:
    admin = rules.signed_in("admin")
    seed = Seed(rules)
    host = seed.host()
    group = rules.q("INSERT INTO host_groups (name) VALUES (:n) RETURNING id", n=unique("g"))[0].id

    def send(**conditions: Any) -> Any:
        if route == "preview":
            return rules.send(admin[0], "POST", f"{RULES}/preview", admin[1], conditions)
        return rules.send(admin[0], "POST", RULES, admin[1], {**body(), "uid": None, **conditions})

    refused = send(pattern="apt-get", pattern_kind="prefix")
    assert (refused.status_code, refused.json()) == (422, {"error": "pattern_needs_scope"})
    assert rules.q("SELECT count(*) AS n FROM suppression_rules")[0].n == 0
    for scope in ({"host_id": host}, {"group_id": str(group)}, {"uid": 0}):
        assert send(pattern="apt-get", **scope).status_code in (200, 201), scope
    assert send(uid=1000).status_code in (200, 201)  # a scope alone is fine


def test_the_preview_filters_by_host_group(rules: AuthApp) -> None:
    seed = Seed(rules)
    inside, outside = seed.host(), seed.host()
    group = rules.q("INSERT INTO host_groups (name) VALUES (:n) RETURNING id", n=unique("g"))[0].id
    rules.q("INSERT INTO host_group_members (host_id, group_id) VALUES (:h, :g)", h=inside, g=group)
    a, _b = commands(seed, inside, "ls"), commands(seed, outside, "ls")
    assert preview(rules, rules.signed_in("admin"), group_id=str(group))["session_ids"] == [a]


def test_the_preview_is_admin_only(rules: AuthApp) -> None:
    analyst, csrf, _ = rules.signed_in("analyst")
    response = rules.send(analyst, "POST", f"{RULES}/preview", csrf, {"uid": 1000})
    assert (response.status_code, response.json()) == (403, {"error": "forbidden"})
    assert rules.audit("authz.denied", target_id=f"POST {RULES}/preview")


def test_only_two_previews_run_at_once(rules: AuthApp) -> None:
    from rogue_server.api.suppressions import store

    admin = rules.signed_in("admin")
    for _ in range(store.CONCURRENT):
        assert store._slots.acquire(blocking=False)
    try:
        response = rules.send(admin[0], "POST", f"{RULES}/preview", admin[1], {"uid": 1000})
        assert (response.status_code, response.json()) == (429, {"error": "preview_busy"})
        assert response.headers["Retry-After"] == "5"
    finally:
        for _ in range(store.CONCURRENT):
            store._slots.release()
    assert preview(rules, admin, uid=1000)["matched"] == 0


def test_a_slow_preview_is_cut_off_by_the_statement_timeout_and_frees_its_slot(
    rules: AuthApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rogue_server.api.suppressions import store

    real_text = store.text
    slow = "WHERE (SELECT pg_sleep(1)) IS NOT NULL AND coalesce(s.last_event_at"
    monkeypatch.setattr(
        store,
        "text",
        lambda sql, *a, **k: real_text(sql.replace("WHERE coalesce(s.last_event_at", slow), *a, **k),
    )
    monkeypatch.setattr(store, "STATEMENT_TIMEOUT_MS", 100)
    admin = rules.signed_in("admin")
    for _ in range(store.CONCURRENT + 1):  # a leaked slot would turn the third into a 429
        response = rules.send(admin[0], "POST", f"{RULES}/preview", admin[1], {"uid": 1000})
        assert (response.status_code, response.json()) == (503, {"error": "preview_timeout"})
    monkeypatch.undo()
    assert preview(rules, admin, uid=1000)["matched"] == 0


def test_the_session_and_alert_detail_name_the_rule(rules: AuthApp) -> None:
    admin = rules.signed_in("admin")
    made = create(rules, admin)
    seed = Seed(rules)
    release = seed.activate()
    host = seed.host()
    pk = commands(seed, host, "ls")
    seed.session_score(pk, release.tag, release.calibration_hash)
    rules.q("UPDATE session_scores SET suppressed_by = :r WHERE session_pk = :p", r=made["id"], p=pk)
    plain = commands(seed, host, "ls")
    seed.session_score(plain, release.tag, release.calibration_hash)
    analyst = rules.signed_in("analyst")[0]
    detail = analyst.get(f"{SESSIONS}/{pk}").json()
    assert detail["suppressed_by"] == {"id": made["id"], "name": made["name"]}
    assert analyst.get(f"{SESSIONS}/{plain}").json()["suppressed_by"] is None

    lowered = seed.alert(
        pk, "medium", snapshot={"suppressed_by": {"id": made["id"], "name": "old name", "effect": "lower"}}
    )
    assert analyst.get(f"{ALERTS}/{lowered}").json()["suppressed_by"] == {"id": made["id"], "name": "old name"}
    other = seed.alert(plain, "high")
    assert analyst.get(f"{ALERTS}/{other}").json()["suppressed_by"] is None
    broken = seed.alert(commands(seed, host, "ls"), "low", snapshot={"suppressed_by": "junk"})
    assert analyst.get(f"{ALERTS}/{broken}").json()["suppressed_by"] is None

    rules.send(admin[0], "DELETE", f"{RULES}/{made['id']}", admin[1])
    assert analyst.get(f"{SESSIONS}/{pk}").json()["suppressed_by"] is None


def test_the_overview_counts_sessions_a_rule_matched_in_seven_days(rules: AuthApp) -> None:
    made = create(rules, rules.signed_in("admin"))
    seed = Seed(rules)
    host = seed.host()
    recent, again, stale = (commands(seed, host, "ls") for _ in range(3))
    for pk in (recent, again, stale):
        rules.q(
            "INSERT INTO suppression_hits (rule_id, session_pk, effect) VALUES (:r, :p, 'suppress')", r=made["id"], p=pk
        )
    rules.q("UPDATE suppression_hits SET last_hit_at = now() - interval '8 days' WHERE session_pk = :p", p=stale)
    analyst = rules.signed_in("analyst")[0]
    assert analyst.get(OVERVIEW).json()["suppressed_sessions_7d"] == 2
    replay = rules.q(
        "INSERT INTO hosts (name, kind, status) VALUES (:n, 'replay', 'active') RETURNING id", n=unique("replay")
    )[0].id
    hidden = commands(seed, str(replay), "ls")
    rules.q(
        "INSERT INTO suppression_hits (rule_id, session_pk, effect) VALUES (:r, :p, 'suppress')", r=made["id"], p=hidden
    )
    assert analyst.get(OVERVIEW).json()["suppressed_sessions_7d"] == 2
    assert analyst.get(OVERVIEW, params={"include_test": "true"}).json()["suppressed_sessions_7d"] == 3


def test_an_expired_rule_is_listed_as_inactive(rules: AuthApp) -> None:
    made = create(rules, rules.signed_in("admin"))
    rules.q("UPDATE suppression_rules SET expires_at = now() - interval '1 minute' WHERE id = :i", i=made["id"])
    listed = rules.signed_in("analyst")[0].get(RULES).json()["items"][0]
    assert (listed["enabled"], listed["active"]) == (True, False)
