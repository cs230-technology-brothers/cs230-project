"""Alert assignment and bulk triage against Postgres: access and CSRF, history and audit rows, the assignee filter,
all-or-nothing bulk requests and their caps."""

import json
import uuid
from datetime import timedelta
from typing import Any

from .auth_util import AuthApp
from .read_util import ALERTS, NOW, Seed, World, pages

BULK = f"{ALERTS}/bulk"


def user_id(authapp: AuthApp, email: str) -> str:
    return str(authapp.q("SELECT id FROM users WHERE email = :e", e=email)[0].id)


def assignee_path(alert: str) -> str:
    return f"{ALERTS}/{alert}/assignee"


def state(authapp: AuthApp, ids: list[str]) -> list[tuple[str, str | None]]:
    rows = authapp.q("SELECT id, status, assignee_id FROM alerts WHERE id = ANY(:ids)", ids=[uuid.UUID(i) for i in ids])
    by_id = {str(r.id): (r.status, None if r.assignee_id is None else str(r.assignee_id)) for r in rows}
    return [by_id[i] for i in ids]


def bulk_audit(authapp: AuthApp, ids: list[str]) -> list[Any]:
    """The `alert.bulk` rows naming any of `ids` (the audit log keeps rows of other tests)."""
    return authapp.q(
        "SELECT * FROM audit_log WHERE action = 'alert.bulk' AND EXISTS ("
        "SELECT 1 FROM jsonb_array_elements_text(detail->'ids') x WHERE x = ANY(:ids)) ORDER BY id",
        ids=ids,
    )


def events(authapp: AuthApp, alert: str) -> list[Any]:
    return authapp.q("SELECT kind, data, note FROM alert_events WHERE alert_id = :a ORDER BY id", a=uuid.UUID(alert))


def test_assignment_routes_need_an_analyst_a_csrf_token_and_json(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    me = user_id(authapp, authapp.signed_in("analyst")[2])
    path, body = assignee_path(alert), {"user_id": me}
    assert authapp.send(authapp.new_client(), "PUT", path, csrf, body).status_code == 401
    assert authapp.send(client, "PUT", path, None, body).status_code == 403
    assert authapp.send(client, "PUT", path, "x" * 43, body).status_code == 403
    assert authapp.send(client, "PUT", path, csrf, body, headers={"Origin": "https://evil.test"}).status_code == 403
    assert authapp.send(client, "PUT", path, csrf, body, headers={"Content-Type": "text/plain"}).status_code == 415
    forced, forced_csrf, _ = authapp.signed_in("analyst", must_change=True)
    assert authapp.send(forced, "PUT", path, forced_csrf, body).status_code == 403
    assert state(authapp, [alert]) == [("new", None)]
    assert events(authapp, alert) == [] and authapp.audit("alert.assigned", target_id=alert) == []


def test_an_alert_is_assigned_reassigned_and_cleared_with_history_and_audit(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    other_email = authapp.signed_in("admin")[2]
    me, other = user_id(authapp, email), user_id(authapp, other_email)
    alert = world.alerts["agent"]
    path = assignee_path(alert)

    detail = authapp.send(client, "PUT", path, csrf, {"user_id": me})
    assert detail.status_code == 200 and detail.json()["assignee"] == {"id": me, "email": email}
    assert detail.json()["status"] == "new"  # assigning does not touch the lifecycle
    assert authapp.send(client, "PUT", path, csrf, {"user_id": me}).status_code == 200  # nothing changes, nothing kept
    moved = authapp.send(client, "PUT", path, csrf, {"user_id": other})
    assert moved.json()["assignee"] == {"id": other, "email": other_email}
    cleared = authapp.send(client, "PUT", path, csrf, {"user_id": None})
    assert cleared.status_code == 200 and cleared.json()["assignee"] is None

    history = cleared.json()["history"]
    assert [(h["kind"], h["data"], h["actor_email"]) for h in history] == [
        ("assignee", {"from": None, "to": email}, email),
        ("assignee", {"from": email, "to": other_email}, email),
        ("assignee", {"from": other_email, "to": None}, email),
    ]
    rows = authapp.audit("alert.assigned", target_id=alert)
    assert [r.detail for r in rows] == [h["data"] for h in history]
    assert all((r.actor_type, r.target_type, r.actor_id) == ("user", "alert", me) for r in rows)
    assert authapp.send(client, "PUT", path, csrf, {"user_id": None}).status_code == 200
    assert len(events(authapp, alert)) == 3  # clearing twice adds nothing

    listed = next(a for a in pages(client, ALERTS, {}) if a["id"] == world.alerts["older"])
    assert listed["assignee"] is None


def test_only_an_existing_active_user_can_be_assigned(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    alert = world.alerts["agent"]
    path = assignee_path(alert)
    gone = user_id(authapp, authapp.signed_in("analyst")[2])
    authapp.q("UPDATE users SET disabled = true WHERE id = :i", i=gone)
    for who in (gone, str(uuid.uuid4())):
        response = authapp.send(client, "PUT", path, csrf, {"user_id": who})
        assert (response.status_code, response.json()) == (422, {"error": "invalid_assignee"})
    for bad in ({}, {"user_id": "not-a-uuid"}, {"user_id": 5}, {"user_id": gone, "x": 1}, [], "x"):
        assert authapp.send(client, "PUT", path, csrf, bad).status_code == 422, bad
    missing = str(uuid.uuid4())
    assert authapp.send(client, "PUT", assignee_path(missing), csrf, {"user_id": None}).status_code == 404
    assert state(authapp, [alert]) == [("new", None)] and authapp.audit("alert.assigned", target_id=alert) == []


def test_the_queue_filters_by_assignee(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    other_client, _, other_email = authapp.signed_in("analyst")
    me, other = user_id(authapp, email), user_id(authapp, other_email)
    a = world.alerts
    authapp.send(client, "PUT", assignee_path(a["agent"]), csrf, {"user_id": me})
    authapp.send(client, "PUT", assignee_path(a["remote"]), csrf, {"user_id": other})
    ours = set(a.values())

    def ids(who: Any, **params: str) -> set[str]:
        return {i["id"] for i in pages(who, ALERTS, params)} & ours

    assert ids(client, assignee="me") == {a["agent"]} and ids(other_client, assignee="me") == {a["remote"]}
    assert ids(client, assignee="none") == {a["older"], a["human"]}
    assert ids(client, assignee=other) == {a["remote"]}
    assert ids(client, assignee=other, status="new") == {a["remote"]}
    assert ids(client, assignee="me", status="closed") == set()
    mine = next(i for i in pages(client, ALERTS, {"assignee": "me"}) if i["id"] == a["agent"])
    assert mine["assignee"] == {"id": me, "email": email}
    for bad in ("someone", "ME", "1", f"{me}x", "none,me"):
        assert client.get(ALERTS, params={"assignee": bad}).status_code == 422, bad
    assert ids(client) == ours  # no filter lists everything


def bulk_world(world: World) -> list[str]:
    """Three new alerts and the triaged one, in a fixed order."""
    a = world.alerts
    return [a["agent"], a["older"], a["remote"], a["human"]]


def test_bulk_needs_an_analyst_a_csrf_token_and_json(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    ids = bulk_world(world)[:2]
    body = {"ids": ids, "action": "close", "verdict": "human"}
    assert authapp.send(authapp.new_client(), "POST", BULK, csrf, body).status_code == 401
    assert authapp.send(client, "POST", BULK, None, body).status_code == 403
    assert authapp.send(client, "POST", BULK, "x" * 43, body).status_code == 403
    assert authapp.send(client, "POST", BULK, csrf, body, headers={"Origin": "https://evil.test"}).status_code == 403
    cross = authapp.send(client, "POST", BULK, csrf, body, headers={"Sec-Fetch-Site": "cross-site"})
    assert cross.status_code == 403
    assert authapp.send(client, "POST", BULK, csrf, body, headers={"Content-Type": "text/plain"}).status_code == 415
    other_csrf = authapp.signed_in("analyst")[1]
    assert authapp.send(client, "POST", BULK, other_csrf, body).status_code == 403
    forced, forced_csrf, _ = authapp.signed_in("analyst", must_change=True)
    assert authapp.send(forced, "POST", BULK, forced_csrf, body).status_code == 403
    assert state(authapp, ids) == [("new", None)] * 2
    assert bulk_audit(authapp, ids) == [] and all(events(authapp, i) == [] for i in ids)


def test_bulk_start_review_moves_each_alert_with_an_event_and_one_audit_row(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    ids = bulk_world(world)[:3]
    done = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "start_review", "note": " shift handover "})
    assert done.status_code == 200, done.text
    assert [(r["id"], r["status"], r["assignee"], r["changed"]) for r in done.json()["results"]] == [
        (i, "triaged", None, True) for i in ids
    ]
    assert state(authapp, ids) == [("triaged", None)] * 3
    for alert in ids:
        assert [(e.kind, e.data, e.note) for e in events(authapp, alert)] == [
            ("status", {"from": "new", "to": "triaged", "bulk": True}, "shift handover")
        ]
        actor = authapp.q(
            "SELECT u.email FROM alert_events e JOIN users u ON u.id = e.actor_user_id WHERE alert_id = :a",
            a=uuid.UUID(alert),
        )
        assert actor[0].email == email
    rows = bulk_audit(authapp, ids)
    assert len(rows) == 1 and (rows[0].actor_type, rows[0].target_type) == ("user", "alert")
    assert rows[0].detail == {"action": "start_review", "total": 3, "ids": ids, "length": 14}
    assert "handover" not in json.dumps(rows[0].detail)

    again = authapp.send(client, "POST", BULK, csrf, {"ids": ids[:1], "action": "start_review"})
    assert again.status_code == 409  # already in review


def test_bulk_close_sets_the_verdict_and_the_closing_level(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    ids = bulk_world(world)
    done = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "close", "verdict": "human"})
    assert done.status_code == 200, done.text
    assert [r["status"] for r in done.json()["results"]] == ["closed"] * 4
    rows = authapp.q(
        "SELECT a.status, a.closed_severity = a.severity AS level, a.closed_at IS NOT NULL AS closed, s.verdict"
        " FROM alerts a JOIN sessions s ON s.id = a.session_pk WHERE a.id = ANY(:ids)",
        ids=[uuid.UUID(i) for i in ids],
    )
    assert all((r.status, r.level, r.closed, r.verdict) == ("closed", True, True, "human") for r in rows)
    assert [e.data for e in events(authapp, world.alerts["agent"])] == [
        {"from": "new", "to": "closed", "bulk": True, "verdict": "human", "previous": None}
    ]
    assert events(authapp, world.alerts["human"])[0].data["from"] == "triaged"
    detail = client.get(f"{ALERTS}/{ids[0]}").json()
    assert detail["status"] == "closed" and detail["session"]["verdict"] == "human"
    assert bulk_audit(authapp, ids)[0].detail == {"action": "close", "total": 4, "ids": ids, "verdict": "human"}

    reopened = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "start_review"})
    assert reopened.status_code == 200 and [r["status"] for r in reopened.json()["results"]] == ["triaged"] * 4
    assert (
        authapp.q(
            "SELECT count(*) AS n FROM alerts WHERE id = ANY(:i) AND closed_at IS NULL", i=[uuid.UUID(i) for i in ids]
        )[0].n
        == 4
    )
    assert events(authapp, world.alerts["agent"])[-1].data == {
        "from": "closed",
        "to": "triaged",
        "bulk": True,
        "reopened": True,
    }
    reopens = authapp.audit("alert.reopen")
    assert sorted(str(r.target_id) for r in reopens) == sorted(ids)
    assert all(r.detail == {"from": "closed", "to": "triaged", "bulk": True} for r in reopens)


def test_bulk_assign_sets_and_clears_the_assignee(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    other_email = authapp.signed_in("analyst")[2]
    me, other = user_id(authapp, email), user_id(authapp, other_email)
    ids = bulk_world(world)
    authapp.send(client, "PUT", assignee_path(ids[0]), csrf, {"user_id": me})
    done = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "assign", "user_id": me, "note": "mine"})
    assert done.status_code == 200, done.text
    results = done.json()["results"]
    assert [r["changed"] for r in results] == [False, True, True, True]  # the first already was
    assert all(r["assignee"] == {"id": me, "email": email} for r in results)
    assert state(authapp, ids) == [("new", me), ("new", me), ("new", me), ("triaged", me)]
    assert [(e.kind, e.data, e.note) for e in events(authapp, ids[1])] == [
        ("assignee", {"from": None, "to": email, "bulk": True}, "mine")
    ]
    assert len(events(authapp, ids[0])) == 1  # only the single assignment
    assert bulk_audit(authapp, ids)[0].detail == {
        "action": "assign",
        "total": 4,
        "ids": ids,
        "to": email,
        "length": 4,
    }

    moved = authapp.send(client, "POST", BULK, csrf, {"ids": ids[:2], "action": "assign", "user_id": other})
    assert [r["assignee"]["email"] for r in moved.json()["results"]] == [other_email] * 2
    cleared = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "assign", "user_id": None})
    assert cleared.status_code == 200 and all(r["assignee"] is None for r in cleared.json()["results"])
    assert state(authapp, ids) == [("new", None), ("new", None), ("new", None), ("triaged", None)]
    assert events(authapp, ids[1])[-1].data == {"from": other_email, "to": None, "bulk": True}


def test_bulk_is_all_or_nothing(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    a = world.alerts
    missing = str(uuid.uuid4())
    ids = [a["agent"], a["human"], missing, a["older"]]  # `human` is triaged already
    before = state(authapp, [a["agent"], a["human"], a["older"]])
    response = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "start_review"})
    assert response.status_code == 409
    assert response.json() == {
        "error": "bulk_failed",
        "failures": [{"id": a["human"], "error": "invalid_transition"}, {"id": missing, "error": "not_found"}],
    }
    assert state(authapp, [a["agent"], a["human"], a["older"]]) == before
    assert all(events(authapp, i) == [] for i in (a["agent"], a["human"], a["older"]))
    assert bulk_audit(authapp, ids) == []

    closing = authapp.send(
        client, "POST", BULK, csrf, {"ids": [a["agent"], missing], "action": "close", "verdict": "agent"}
    )
    assert closing.status_code == 409
    assert authapp.q("SELECT verdict FROM sessions WHERE id = :p", p=world.agent)[0].verdict is None
    assert state(authapp, [a["agent"]]) == [("new", None)]

    # an assignee that cannot be assigned fails the request, whatever the alerts
    gone = user_id(authapp, authapp.signed_in("analyst")[2])
    authapp.q("UPDATE users SET disabled = true WHERE id = :i", i=gone)
    for who in (gone, str(uuid.uuid4())):
        refused = authapp.send(client, "POST", BULK, csrf, {"ids": [a["agent"]], "action": "assign", "user_id": who})
        assert (refused.status_code, refused.json()) == (422, {"error": "invalid_assignee"})
    assert state(authapp, [a["agent"]]) == [("new", None)] and bulk_audit(authapp, [a["agent"]]) == []

    ok = authapp.send(
        client, "POST", BULK, csrf, {"ids": [a["agent"], a["older"]], "action": "close", "verdict": "mixed"}
    )
    assert ok.status_code == 200  # the same alerts succeed once the bad ones are left out


def test_bulk_bodies_are_validated(authapp: AuthApp, world: World) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    one = [world.alerts["agent"]]
    me = user_id(authapp, authapp.signed_in("analyst")[2])
    bad: list[Any] = [
        {"ids": [], "action": "start_review"},
        {"ids": one * 2, "action": "start_review"},
        {"ids": [str(uuid.uuid4()) for _ in range(101)], "action": "start_review"},
        {"ids": ["not-a-uuid"], "action": "start_review"},
        {"ids": one, "action": "delete"},
        {"ids": one, "action": "close"},
        {"ids": one, "action": "close", "verdict": "robot"},
        {"ids": one, "action": "assign"},
        {"ids": one, "action": "assign", "user_id": "x"},
        {"ids": one, "action": "start_review", "verdict": "human"},
        {"ids": one, "action": "start_review", "note": ""},
        {"ids": one, "action": "start_review", "note": "x" * 501},
        {"ids": one, "action": "start_review", "note": "a\x00b"},
        {"ids": one, "action": "assign", "user_id": me, "extra": 1},
        {"action": "start_review"},
        {"ids": one},
        {"ids": "x", "action": "start_review"},
        [],
        "start_review",
    ]
    for body in bad:
        response = authapp.send(client, "POST", BULK, csrf, body)
        assert response.status_code == 422, str(body)[:80]
        assert response.json() == {"error": "invalid_request"}
    assert state(authapp, one) == [("new", None)] and bulk_audit(authapp, one) == []


def test_bulk_takes_exactly_one_hundred_alerts(authapp: AuthApp, world: World) -> None:
    client, csrf, email = authapp.signed_in("analyst")
    seed = Seed(authapp)
    host = seed.host()
    ids = [seed.alert(seed.session(host, last=NOW), "low", opened=NOW - timedelta(minutes=n)) for n in range(100)]
    me = user_id(authapp, email)
    done = authapp.send(client, "POST", BULK, csrf, {"ids": ids, "action": "assign", "user_id": me})
    assert done.status_code == 200 and [r["id"] for r in done.json()["results"]] == ids
    assert authapp.q("SELECT count(*) AS n FROM alerts WHERE assignee_id = :u", u=uuid.UUID(me))[0].n == 100
    assert (
        authapp.q(
            "SELECT count(*) AS n FROM alert_events WHERE kind = 'assignee' AND actor_user_id = :u", u=uuid.UUID(me)
        )[0].n
        == 100
    )
    assert len(bulk_audit(authapp, ids)) == 1
    over = authapp.send(client, "POST", BULK, csrf, {"ids": [*ids, str(uuid.uuid4())], "action": "start_review"})
    assert over.status_code == 422
