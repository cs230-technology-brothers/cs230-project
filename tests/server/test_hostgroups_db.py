"""Host group routes: CRUD, roles, CSRF, audit rows, delete semantics and putting a host in a group."""

import secrets
from collections.abc import Iterator
from typing import Any

import pytest

from .auth_util import AuthApp

GROUPS = "/api/v1/host-groups"
HOSTS = "/api/v1/hosts"


def unique(prefix: str = "grp") -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


@pytest.fixture
def groups(authapp: AuthApp) -> Iterator[AuthApp]:
    yield authapp
    authapp.q("DELETE FROM host_group_members")
    authapp.q("DELETE FROM active_policy WHERE group_id IS NOT NULL")
    authapp.q("DELETE FROM host_groups")


def make_group(authapp: AuthApp, who: tuple[Any, str, str], **body: Any) -> dict[str, Any]:
    response = authapp.send(who[0], "POST", GROUPS, who[1], {"name": unique(), **body})
    assert response.status_code == 201, response.text
    return response.json()


def make_host(authapp: AuthApp, who: tuple[Any, str, str]) -> str:
    return authapp.send(who[0], "POST", HOSTS, who[1], {"name": unique("lab")}).json()["host_id"]


def put_group(authapp: AuthApp, who: tuple[Any, str, str], host_id: str, group_id: str | None) -> Any:
    return authapp.send(who[0], "PUT", f"{HOSTS}/{host_id}/group", who[1], {"group_id": group_id})


def test_an_admin_creates_a_group_and_an_analyst_reads_it(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    name = unique()
    created = groups.send(who[0], "POST", GROUPS, who[1], {"name": name, "description": " Dev boxes "})
    assert created.status_code == 201
    body = created.json()
    assert (body["name"], body["description"], body["n_hosts"], body["override"]) == (name, "Dev boxes", 0, None)
    assert body["created_by"] == who[2]

    analyst = groups.signed_in("analyst")[0]
    listed = analyst.get(GROUPS).json()["items"]
    assert [g["id"] for g in listed if g["name"] == name] == [body["id"]]
    assert "command" not in str(listed)


def test_reads_need_a_session_and_writes_need_an_admin(groups: AuthApp) -> None:
    assert groups.new_client().get(GROUPS).status_code == 401
    admin = groups.signed_in("admin")
    group = make_group(groups, admin)
    analyst, csrf, _ = groups.signed_in("analyst")
    assert groups.send(analyst, "POST", GROUPS, csrf, {"name": unique()}).status_code == 403
    assert groups.send(analyst, "PATCH", f"{GROUPS}/{group['id']}", csrf, {"name": unique()}).status_code == 403
    assert groups.send(analyst, "DELETE", f"{GROUPS}/{group['id']}", csrf).status_code == 403
    host = make_host(groups, admin)
    assert groups.send(analyst, "PUT", f"{HOSTS}/{host}/group", csrf, {"group_id": group["id"]}).status_code == 403
    assert groups.q("SELECT count(*) AS n FROM host_group_members")[0].n == 0
    assert groups.new_client().post(GROUPS, json={"name": unique()}).status_code == 401


def test_the_writes_need_the_csrf_token_and_json(groups: AuthApp) -> None:
    client, csrf, _ = groups.signed_in("admin")
    group = make_group(groups, (client, csrf, ""))
    host = make_host(groups, (client, csrf, ""))
    calls = [
        ("POST", GROUPS, {"name": unique()}),
        ("PATCH", f"{GROUPS}/{group['id']}", {"name": unique()}),
        ("DELETE", f"{GROUPS}/{group['id']}", None),
        ("PUT", f"{HOSTS}/{host}/group", {"group_id": group["id"]}),
    ]
    for method, path, body in calls:
        assert groups.send(client, method, path, None, body).status_code == 403
        assert groups.send(client, method, path, "wrong", body).status_code == 403
        assert groups.send(client, method, path, csrf, body, headers={"Origin": "https://evil.test"}).status_code == 403
    assert groups.send(client, "POST", GROUPS, csrf, headers={"Content-Type": "text/plain"}).status_code in (415, 422)
    assert groups.q("SELECT count(*) AS n FROM host_groups WHERE id = :g", g=group["id"])[0].n == 1
    assert groups.q("SELECT count(*) AS n FROM host_group_members")[0].n == 0


def test_names_are_validated_and_unique_ignoring_case(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    name = unique("Prod")
    make_group(groups, who, name=name)
    clash = groups.send(who[0], "POST", GROUPS, who[1], {"name": name.lower()})
    assert (clash.status_code, clash.json()) == (409, {"error": "name_taken"})
    for bad in ("", " ", "-lead", "a" * 65, "x/y", "<b>", 7):
        assert groups.send(who[0], "POST", GROUPS, who[1], {"name": bad}).status_code == 422, bad
    for body in ({"name": unique(), "description": "x" * 501}, {"name": unique(), "description": "a\x00b"}):
        assert groups.send(who[0], "POST", GROUPS, who[1], body).status_code == 422
    assert groups.send(who[0], "POST", GROUPS, who[1], {"name": unique(), "extra": 1}).status_code == 422


def test_a_group_is_renamed_and_described_and_the_audit_row_has_no_free_text(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    group = make_group(groups, who)
    other = make_group(groups, who)
    new = unique("renamed")
    updated = groups.send(
        who[0], "PATCH", f"{GROUPS}/{group['id']}", who[1], {"name": new, "description": "SECRET-DESC"}
    )
    assert updated.status_code == 200
    assert (updated.json()["name"], updated.json()["description"]) == (new, "SECRET-DESC")
    taken = groups.send(who[0], "PATCH", f"{GROUPS}/{group['id']}", who[1], {"name": other["name"]})
    assert (taken.status_code, taken.json()) == (409, {"error": "name_taken"})
    assert groups.send(who[0], "PATCH", f"{GROUPS}/{group['id']}", who[1], {}).status_code == 422
    missing = groups.send(who[0], "PATCH", f"{GROUPS}/00000000-0000-4000-8000-000000000000", who[1], {"name": unique()})
    assert missing.status_code == 404
    assert groups.send(who[0], "PATCH", f"{GROUPS}/not-a-uuid", who[1], {"name": unique()}).status_code == 422

    rows = groups.audit("host_group.updated", target_id=group["id"])
    assert len(rows) == 1 and rows[0].detail["fields"] == ["name", "description"]
    assert "SECRET-DESC" not in str(rows[0].detail)
    created = groups.audit("host_group.created", target_id=group["id"])[0]
    assert (created.actor_type, created.detail["name"]) == ("user", group["name"])


def test_a_patch_that_changes_nothing_writes_no_audit_row(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    group = make_group(groups, who)
    same = groups.send(who[0], "PATCH", f"{GROUPS}/{group['id']}", who[1], {"name": group["name"]})
    assert same.status_code == 200
    assert groups.audit("host_group.updated", target_id=group["id"]) == []


def test_a_host_is_put_in_moved_and_taken_out_of_a_group(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    one, two = make_group(groups, who), make_group(groups, who)
    host = make_host(groups, who)
    assert who[0].get(f"{HOSTS}/{host}").json()["group"] is None

    put = put_group(groups, who, host, one["id"])
    assert put.status_code == 200 and put.json()["group"] == {"id": one["id"], "name": one["name"]}
    assert put_group(groups, who, host, one["id"]).status_code == 200  # no change, no second audit row
    moved = put_group(groups, who, host, two["id"])
    assert moved.json()["group"]["id"] == two["id"]
    counts = {g["id"]: g["n_hosts"] for g in who[0].get(GROUPS).json()["items"]}
    assert (counts[one["id"]], counts[two["id"]]) == (0, 1)
    assert who[0].get(f"{HOSTS}/{host}").json()["group"]["name"] == two["name"]
    listed = [h for h in who[0].get(HOSTS).json()["items"] if h["id"] == host]
    assert listed and listed[0]["group"]["id"] == two["id"]

    out = put_group(groups, who, host, None)
    assert out.status_code == 200 and out.json()["group"] is None
    changes = groups.audit("host.group_changed", target_id=host)
    assert [(r.detail["from_group"], r.detail["to_group"]) for r in changes] == [
        (None, one["id"]),
        (one["id"], two["id"]),
        (two["id"], None),
    ]


def test_putting_a_host_in_a_group_needs_both_to_exist(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    group = make_group(groups, who)
    host = make_host(groups, who)
    nobody = "00000000-0000-4000-8000-000000000000"
    gone_group = put_group(groups, who, host, nobody)
    assert (gone_group.status_code, gone_group.json()) == (404, {"error": "group_not_found"})
    assert put_group(groups, who, nobody, group["id"]).status_code == 404
    assert groups.send(who[0], "PUT", f"{HOSTS}/{host}/group", who[1], {}).status_code == 422
    assert groups.send(who[0], "PUT", f"{HOSTS}/{host}/group", who[1], {"group_id": "x"}).status_code == 422
    assert (
        groups.send(who[0], "PUT", f"{HOSTS}/{host}/group", who[1], {"group_id": group["id"], "x": 1}).status_code
        == 422
    )
    assert groups.q("SELECT count(*) AS n FROM host_group_members")[0].n == 0


def test_a_group_with_hosts_cannot_be_deleted_and_an_empty_one_can(groups: AuthApp) -> None:
    who = groups.signed_in("admin")
    group = make_group(groups, who)
    host = make_host(groups, who)
    put_group(groups, who, host, group["id"])

    refused = groups.send(who[0], "DELETE", f"{GROUPS}/{group['id']}", who[1])
    assert (refused.status_code, refused.json()) == (409, {"error": "group_not_empty"})
    assert groups.audit("host_group.deleted", target_id=group["id"]) == []
    assert who[0].get(f"{HOSTS}/{host}").json()["group"]["id"] == group["id"]

    put_group(groups, who, host, None)
    deleted = groups.send(who[0], "DELETE", f"{GROUPS}/{group['id']}", who[1])
    assert deleted.status_code == 204 and deleted.content == b""
    assert groups.send(who[0], "DELETE", f"{GROUPS}/{group['id']}", who[1]).status_code == 404
    row = groups.audit("host_group.deleted", target_id=group["id"])[0]
    assert (row.actor_type, row.detail["name"], row.detail["override_policy_id"]) == ("user", group["name"], None)
    assert all(g["id"] != group["id"] for g in who[0].get(GROUPS).json()["items"])


def test_the_group_cap_holds(groups: AuthApp, monkeypatch: pytest.MonkeyPatch) -> None:
    from rogue_server.api.hostgroups import store

    who = groups.signed_in("admin")
    make_group(groups, who)
    monkeypatch.setattr(store, "MAX_GROUPS", groups.q("SELECT count(*) AS n FROM host_groups")[0].n)
    full = groups.send(who[0], "POST", GROUPS, who[1], {"name": unique()})
    assert (full.status_code, full.json()) == (409, {"error": "too_many_groups"})
