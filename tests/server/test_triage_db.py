"""Alert triage against Postgres: the queue, the detail, the lifecycle, verdicts and notes, with CSRF and the history
and audit rows each change leaves."""

import json
import uuid
from typing import Any

import pytest

from .auth_util import ORIGIN, AuthApp
from .read_util import ALERTS, SESSIONS, UNTRUSTED, World, pages

SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1, "info": 0}


def mine(items: list[dict[str, Any]], world: World) -> list[str]:
    ids = set(world.alerts.values())
    return [a["id"] for a in items if a["id"] in ids]


def test_the_queue_is_severity_then_age_with_a_new_count(authapp: AuthApp, world: World) -> None:
    client = authapp.signed_in("analyst")[0]
    items = pages(client, ALERTS, {"limit": 2})
    a = world.alerts
    assert mine(items, world) == [a["agent"], a["older"], a["remote"], a["human"]]  # high new, high old, medium, low
    ranks = [(SEVERITY_RANK[i["severity"]]) for i in items]
    assert ranks == sorted(ranks, reverse=True)
    assert len({i["id"] for i in items}) == len(items)  # no repeats across pages
    body = client.get(ALERTS).json()
    assert body["new_count"] == authapp.q("SELECT count(*) AS n FROM alerts WHERE status = 'new'")[0].n
    assert body["release"]["tag"] == world.release.tag

    new_only = pages(client, ALERTS, {"status": "new"})
    assert set(mine(new_only, world)) == {a["agent"], a["older"], a["remote"]}
    assert all(i["status"] == "new" for i in new_only)
    triaged = pages(client, ALERTS, {"status": ["triaged", "closed"]})
    assert mine(triaged, world) == [a["human"]]
    assert client.get(ALERTS, params={"status": "open"}).status_code == 422
    first = next(i for i in items if i["id"] == a["agent"])
    assert first["session"]["host"]["id"] and "heuristic" in first["session"]
    assert first["calibration_hash"] == world.release.calibration_hash
    assert first["title"] == f"Possible AI agent on {first['session']['host']['name']}"


def test_the_detail_has_the_snapshot_and_history(authapp: AuthApp, world: World) -> None:
    client = authapp.signed_in("analyst")[0]
    detail = client.get(f"{ALERTS}/{world.alerts['agent']}").json()
    snapshot = detail["snapshot"]
    assert snapshot["release_tag"] == world.release.tag and snapshot["runtime"] == "cpu-fp32"
    assert (snapshot["rolling"], snapshot["rolling_max"], snapshot["cusum"]) == (5.3333, 5.3333, 14.5)
    assert (snapshot["rolling_threshold"], snapshot["cusum_threshold"], snapshot["margin"]) == (2.0, 6.0, 1.2)
    assert snapshot["provisional"] is True and snapshot["calibration_hash"] == world.release.calibration_hash
    assert snapshot["kappa"] is None  # a field the worker did not write is null, never invented
    assert detail["history"] == [] and detail["session"]["id"] == world.agent
    assert detail["calibration_hash"] == world.release.calibration_hash
    assert detail["trigger"] == "rolling" and detail["trigger_seq"] == 4
    assert detail["title"] == f"Possible AI agent on {detail['session']['host']['name']}"
    bare = client.get(f"{ALERTS}/{world.alerts['older']}").json()["snapshot"]
    assert set(bare.values()) == {None}
    authapp.q("UPDATE alerts SET snapshot = CAST('[1, 2]' AS jsonb) WHERE id = :a", a=world.alerts["older"])
    assert client.get(f"{ALERTS}/{world.alerts['older']}").status_code == 200  # a malformed snapshot reads as empty


def test_unknown_and_malformed_alert_ids(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    missing = str(uuid.uuid4())
    assert client.get(f"{ALERTS}/{missing}").status_code == 404
    assert authapp.send(client, "PATCH", f"{ALERTS}/{missing}", csrf, {"status": "closed"}).status_code == 404
    assert authapp.send(client, "POST", f"{ALERTS}/{missing}/verdict", csrf, {"verdict": "agent"}).status_code == 404
    assert authapp.send(client, "POST", f"{ALERTS}/{missing}/notes", csrf, {"note": "x"}).status_code == 404
    assert client.get(f"{ALERTS}/not-a-uuid").status_code == 422


def triage_calls(alert: str) -> list[tuple[str, str, Any]]:
    return [
        ("PATCH", f"{ALERTS}/{alert}", {"status": "triaged"}),
        ("POST", f"{ALERTS}/{alert}/verdict", {"verdict": "agent"}),
        ("POST", f"{ALERTS}/{alert}/notes", {"note": "seen"}),
    ]


def test_triage_needs_a_csrf_token_json_and_a_same_origin_request(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    for method, path, body in triage_calls(alert):
        assert authapp.send(client, method, path, None, body).status_code == 403, path
        assert authapp.send(client, method, path, "x" * 43, body).status_code == 403, path
        assert (
            authapp.send(client, method, path, csrf, body, headers={"Origin": "https://evil.test"}).status_code == 403
        )
        cross = authapp.send(client, method, path, csrf, body, headers={"Sec-Fetch-Site": "cross-site"})
        assert cross.status_code == 403, path
        form = client.request(method, path, data={"x": "1"}, headers={"Origin": ORIGIN, "X-CSRF-Token": csrf})
        assert form.status_code == 415, path
        # another user's token does not work either
        _, other_csrf, _ = authapp.signed_in("analyst")
        assert authapp.send(client, method, path, other_csrf, body).status_code == 403
        anonymous = authapp.new_client()
        assert authapp.send(anonymous, method, path, csrf, body).status_code == 401
    assert authapp.q("SELECT status FROM alerts WHERE id = :a", a=alert)[0].status == "new"
    assert authapp.q("SELECT count(*) AS n FROM alert_events WHERE alert_id = :a", a=alert)[0].n == 0
    assert authapp.q("SELECT verdict FROM sessions WHERE id = :p", p=world.agent)[0].verdict is None


def test_the_lifecycle_new_triaged_closed_leaves_history_and_audit(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    path = f"{ALERTS}/{alert}"

    triaged = authapp.send(client, "PATCH", path, csrf, {"status": "triaged"})
    assert triaged.status_code == 200 and triaged.json()["status"] == "triaged"
    assert triaged.json()["closed_at"] is None and triaged.json()["closed_severity"] is None
    assert authapp.send(client, "PATCH", path, csrf, {"status": "triaged"}).status_code == 409
    closed = authapp.send(client, "PATCH", path, csrf, {"status": "closed"})
    body = closed.json()
    assert closed.status_code == 200 and body["status"] == "closed"
    assert body["closed_at"] is not None and body["closed_severity"] == "high"  # for the reopen rule
    assert authapp.send(client, "PATCH", path, csrf, {"status": "closed"}).status_code == 409
    assert authapp.send(client, "PATCH", path, csrf, {"status": "new"}).status_code == 422  # only the worker sets new

    history = body["history"]
    assert [(h["kind"], h["data"], h["actor_email"]) for h in history] == [
        ("status", {"from": "new", "to": "triaged"}, email),
        ("status", {"from": "triaged", "to": "closed"}, email),
    ]
    rows = authapp.audit("alert.status", target_id=alert)
    assert [r.detail for r in rows] == [{"from": "new", "to": "triaged"}, {"from": "triaged", "to": "closed"}]
    assert all((r.actor_type, r.target_type) == ("user", "alert") for r in rows)
    assert authapp.q("SELECT updated_at > opened_at AS moved FROM alerts WHERE id = :a", a=alert)[0].moved

    # any open state may close directly
    direct = world.alerts["older"]
    assert authapp.send(client, "PATCH", f"{ALERTS}/{direct}", csrf, {"status": "closed"}).json()["status"] == "closed"
    # the queue now filters it out of `new`
    new_ids = {a["id"] for a in pages(client, ALERTS, {"status": "new"})}
    assert alert not in new_ids and direct not in new_ids


def test_an_analyst_can_reopen_a_closed_alert_into_review(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    path = f"{ALERTS}/{alert}"
    assert authapp.send(client, "PATCH", path, csrf, {"status": "closed"}).status_code == 200
    reopened = authapp.send(client, "PATCH", path, csrf, {"status": "triaged"})
    body = reopened.json()
    assert reopened.status_code == 200 and body["status"] == "triaged" and body["closed_at"] is None
    assert [(h["kind"], h["data"], h["actor_email"]) for h in body["history"]] == [
        ("status", {"from": "new", "to": "closed"}, email),
        ("status", {"from": "closed", "to": "triaged"}, email),
    ]
    assert [r.detail for r in authapp.audit("alert.reopen", target_id=alert)] == [{"from": "closed", "to": "triaged"}]
    assert [r.detail for r in authapp.audit("alert.status", target_id=alert)] == [{"from": "new", "to": "closed"}]
    # it can be closed again, and the closing level is taken again
    again = authapp.send(client, "PATCH", path, csrf, {"status": "closed"})
    assert again.status_code == 200 and again.json()["closed_at"] is not None
    # an alert that is not closed has nothing to reopen
    open_alert = f"{ALERTS}/{world.alerts['older']}"
    assert authapp.send(client, "PATCH", open_alert, csrf, {"status": "triaged"}).status_code == 200
    assert authapp.send(client, "PATCH", open_alert, csrf, {"status": "triaged"}).status_code == 409


def test_status_bodies_are_validated(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    path = f"{ALERTS}/{world.alerts['agent']}"
    for body in (
        {"status": "new"},
        {"status": "open"},
        {"status": 1},
        {},
        {"status": "closed", "severity": "low"},
        [],
        "closed",
    ):
        assert authapp.send(client, "PATCH", path, csrf, body).status_code == 422, body
    assert authapp.q("SELECT status FROM alerts WHERE id = :a", a=world.alerts["agent"])[0].status == "new"


def test_a_verdict_sets_the_session_label_independent_of_status(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    path = f"{ALERTS}/{alert}/verdict"
    first = authapp.send(client, "POST", path, csrf, {"verdict": "mixed"})
    assert first.status_code == 200 and first.json()["session"]["verdict"] == "mixed"
    assert first.json()["status"] == "new"  # the verdict does not touch the lifecycle
    assert authapp.send(client, "POST", path, csrf, {"verdict": "mixed"}).status_code == 200  # no second entry
    final = authapp.send(client, "POST", path, csrf, {"verdict": "human"}).json()
    assert [(h["kind"], h["data"], h["actor_email"]) for h in final["history"]] == [
        ("verdict", {"verdict": "mixed", "previous": None}, email),
        ("verdict", {"verdict": "human", "previous": "mixed"}, email),
    ]
    assert authapp.q("SELECT verdict FROM sessions WHERE id = :p", p=world.agent)[0].verdict == "human"
    assert [r.detail for r in authapp.audit("alert.verdict", target_id=alert)] == [
        {"verdict": "mixed", "previous": None},
        {"verdict": "human", "previous": "mixed"},
    ]
    listed = pages(client, SESSIONS, {"host": world.host, "verdict": "human"})
    assert {s["id"] for s in listed} == {world.agent, world.human}
    for bad in ({"verdict": "robot"}, {"verdict": "none"}, {"verdict": None}, {}, {"verdict": "agent", "x": 1}):
        assert authapp.send(client, "POST", path, csrf, bad).status_code == 422, bad
    # a false positive is closed with verdict human: two calls, both kept
    assert authapp.send(client, "PATCH", f"{ALERTS}/{alert}", csrf, {"status": "closed"}).status_code == 200


def test_notes_are_limited_verbatim_and_kept_out_of_the_audit_log(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    second, second_csrf, second_email = authapp.signed_in("admin")
    alert = world.alerts["agent"]
    path = f"{ALERTS}/{alert}/notes"
    made = authapp.send(client, "POST", path, csrf, {"note": f"  {UNTRUSTED}  "})
    assert made.status_code == 201
    assert authapp.send(second, "POST", path, second_csrf, {"note": "x" * 500}).status_code == 201
    history = client.get(f"{ALERTS}/{alert}").json()["history"]
    assert [(h["kind"], h["actor_email"]) for h in history] == [("note", email), ("note", second_email)]
    assert history[0]["note"] == UNTRUSTED  # trimmed, otherwise verbatim
    assert len(history[1]["note"]) == 500 and history[0]["data"] == {}
    for bad in ("x" * 501, "", "   ", "bad\x00nul", 5, None, ["a"]):
        assert authapp.send(client, "POST", path, csrf, {"note": bad}).status_code == 422, repr(bad)[:20]
    assert authapp.send(client, "POST", path, csrf, {"note": "ok", "extra": 1}).status_code == 422
    assert len(client.get(f"{ALERTS}/{alert}").json()["history"]) == 2

    audited = json.dumps([dict(r._mapping, ts=None) for r in authapp.audit("alert.note", target_id=alert)])
    assert "script" not in audited and "REDACTED" not in audited and '"length": 500' in audited


def test_a_note_or_status_change_is_one_transaction(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    authapp.send(client, "POST", f"{ALERTS}/{alert}/notes", csrf, {"note": "one"})
    authapp.send(client, "PATCH", f"{ALERTS}/{alert}", csrf, {"status": "triaged"})
    assert authapp.q("SELECT count(*) AS n FROM alert_events WHERE alert_id = :a", a=alert)[0].n == 2
    assert len(authapp.audit("alert.note", target_id=alert)) == 1 == len(authapp.audit("alert.status", target_id=alert))


@pytest.mark.parametrize("role", ["analyst", "admin"])
def test_analysts_and_admins_may_triage(authapp: AuthApp, world: World, role: str) -> None:
    client, csrf, _ = authapp.signed_in(role)
    alert = world.alerts["remote"]
    assert authapp.send(client, "PATCH", f"{ALERTS}/{alert}", csrf, {"status": "triaged"}).status_code == 200
    forced = authapp.signed_in(role, must_change=True)
    assert authapp.send(forced[0], "PATCH", f"{ALERTS}/{alert}", forced[1], {"status": "closed"}).status_code == 403


def test_two_analysts_cannot_both_make_the_same_transition(authapp: AuthApp, world: World) -> None:
    first, first_csrf, _ = authapp.signed_in("analyst")
    second, second_csrf, _ = authapp.signed_in("analyst")
    path = f"{ALERTS}/{world.alerts['human']}"  # already triaged
    codes = [
        authapp.send(first, "PATCH", path, first_csrf, {"status": "closed"}).status_code,
        authapp.send(second, "PATCH", path, second_csrf, {"status": "closed"}).status_code,
    ]
    assert codes == [200, 409]
    assert len(authapp.audit("alert.status", target_id=world.alerts["human"])) == 1
