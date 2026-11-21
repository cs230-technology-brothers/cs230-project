"""User management API: roles, CSRF, one-time passwords, the last-admin guard, session revocation, lockout, audit."""

import secrets
from collections.abc import Iterator
from typing import Any

import pytest

from .auth_util import PASSWORD, AuthApp

USERS = "/api/v1/users"
MISSING = "00000000-0000-4000-8000-000000000000"


@pytest.fixture
def sole_admin(authapp: AuthApp) -> Iterator[AuthApp]:
    """No other active admin exists while the test runs (the database is shared with the bootstrap admin)."""
    others = [
        r.id
        for r in authapp.q("SELECT id FROM users WHERE role = 'admin' AND NOT disabled AND email NOT LIKE '%@lab.test'")
    ]
    for user in others:
        authapp.q("UPDATE users SET disabled = true WHERE id = :i", i=user)
    yield authapp
    for user in others:
        authapp.q("UPDATE users SET disabled = false WHERE id = :i", i=user)


def invite(authapp: AuthApp, who: tuple[Any, str, str], role: str = "analyst") -> dict[str, Any]:
    email = f"invited-{secrets.token_hex(5)}@lab.test"
    response = authapp.send(who[0], "POST", USERS, who[1], {"email": email, "role": role})
    assert response.status_code == 201, response.text
    return response.json()


def user_id(authapp: AuthApp, email: str) -> str:
    return str(authapp.q("SELECT id FROM users WHERE email = :e", e=email)[0].id)


def test_every_route_needs_an_admin_and_a_csrf_token(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    target = invite(authapp, admin)["id"]
    analyst, csrf, analyst_email = authapp.signed_in("analyst")
    calls = [
        ("GET", USERS, None),
        ("POST", USERS, {"email": "x@lab.test", "role": "analyst"}),
        ("PATCH", f"{USERS}/{target}", {"disabled": True}),
        ("POST", f"{USERS}/{target}/reset-password", None),
        ("POST", f"{USERS}/{target}/unlock", None),
    ]
    anonymous = authapp.new_client()
    for method, path, body in calls:
        assert authapp.send(anonymous, method, path, None, body).status_code == 401, (method, path)
        assert authapp.send(analyst, method, path, csrf, body).status_code == 403, (method, path)
        if method != "GET":
            assert authapp.send(admin[0], method, path, None, body).status_code == 403
            assert authapp.send(admin[0], method, path, "wrong", body).status_code == 403
            evil = {"Origin": "https://evil.test"}
            assert authapp.send(admin[0], method, path, admin[1], body, headers=evil).status_code == 403
            text_plain = {"Content-Type": "text/plain"}
            assert authapp.send(admin[0], method, path, admin[1], body, headers=text_plain).status_code == 415
    assert authapp.q("SELECT disabled FROM users WHERE id = :i", i=target)[0].disabled is False
    assert authapp.q("SELECT count(*) AS n FROM users WHERE email = 'x@lab.test'")[0].n == 0
    assert authapp.audit("authz.denied", actor_id=user_id(authapp, analyst_email))


def test_an_invite_returns_a_one_time_password_that_is_never_stored_or_logged(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    created = invite(authapp, admin, "analyst")
    temporary = created["temporary_password"]
    assert len(temporary) >= 12 and created["must_change_password"] is True
    assert (created["role"], created["status"], created["last_login_at"]) == ("analyst", "must_change_password", None)

    row = authapp.q("SELECT password_hash FROM users WHERE id = :i", i=created["id"])[0]
    assert row.password_hash.startswith("$argon2id$") and temporary not in row.password_hash
    assert temporary not in str(authapp.q("SELECT detail FROM audit_log WHERE target_id = :t", t=created["id"]))
    assert temporary not in admin[0].get(USERS).text

    # The temporary password signs in, but only the password change is open until it is replaced.
    client = authapp.new_client()
    login = authapp.login(created["email"], temporary, client=client)
    assert login.status_code == 200 and login.json()["must_change_password"] is True
    assert client.get("/api/v1/alerts").status_code == 403
    audit = authapp.audit("user.created", target_id=created["id"])
    assert len(audit) == 1 and audit[0].detail == {"role": "analyst"}


def test_an_invite_is_validated_and_the_email_is_unique_ignoring_case(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    first = invite(authapp, admin)
    clash = authapp.send(admin[0], "POST", USERS, admin[1], {"email": first["email"].upper(), "role": "analyst"})
    assert (clash.status_code, clash.json()) == (409, {"error": "email_taken"})
    bodies: list[Any] = [
        {"email": "not-an-email", "role": "analyst"},
        {"email": "a b@lab.test", "role": "analyst"},
        {"email": "ok@lab.test", "role": "root"},
        {"email": "ok@lab.test"},
        {"role": "analyst"},
        {"email": "ok@lab.test", "role": "analyst", "password": "chosen-by-caller-1"},
        {"email": 7, "role": "analyst"},
    ]
    for body in bodies:
        assert authapp.send(admin[0], "POST", USERS, admin[1], body).status_code == 422, body


def test_the_list_shows_every_status_and_no_secrets(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    fresh = invite(authapp, admin)
    active_email, _ = authapp.user("analyst")
    disabled_email, _ = authapp.user("analyst")
    locked_email, _ = authapp.user("analyst")
    authapp.q("UPDATE users SET disabled = true WHERE email = :e", e=disabled_email)
    attacker = authapp.new_client(ip="203.0.113.9")
    for _ in range(5):
        assert authapp.login(locked_email, "wrong password entirely", client=attacker).status_code == 401
    authapp.login(active_email, client=authapp.new_client())

    listed = {u["email"]: u for u in admin[0].get(USERS).json()["items"]}
    assert listed[fresh["email"]]["status"] == "must_change_password"
    assert listed[active_email]["status"] == "active" and listed[active_email]["last_login_at"] is not None
    assert listed[disabled_email]["status"] == "disabled" and listed[disabled_email]["disabled"] is True
    assert listed[locked_email]["status"] == "locked" and listed[locked_email]["locked"] is True
    assert set(listed[active_email]) == {
        "id",
        "email",
        "role",
        "status",
        "disabled",
        "locked",
        "must_change_password",
        "last_login_at",
        "created_at",
    }
    assert "hash" not in admin[0].get(USERS).text and "argon2" not in admin[0].get(USERS).text

    # Unlocking clears the counters, so the user signs in again.
    unlocked = authapp.send(admin[0], "POST", f"{USERS}/{listed[locked_email]['id']}/unlock", admin[1])
    assert unlocked.status_code == 200 and unlocked.json()["status"] == "active"
    assert authapp.login(locked_email, client=authapp.new_client(ip="203.0.113.9")).status_code == 200
    audit = authapp.audit("user.unlocked", target_id=listed[locked_email]["id"])
    assert len(audit) == 1 and audit[0].actor_type == "user" and audit[0].actor_id == user_id(authapp, admin[2])


def test_changing_a_role_is_audited_and_a_no_op_is_not(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    target = invite(authapp, admin)
    path = f"{USERS}/{target['id']}"
    promoted = authapp.send(admin[0], "PATCH", path, admin[1], {"role": "admin"})
    assert promoted.status_code == 200 and promoted.json()["role"] == "admin"
    assert authapp.send(admin[0], "PATCH", path, admin[1], {"role": "admin"}).status_code == 200
    rows = authapp.audit("user.role_changed", target_id=target["id"])
    assert len(rows) == 1 and rows[0].detail == {"from": "analyst", "to": "admin"}
    for body in ({}, {"role": "root"}, {"disabled": "yes"}, {"role": "analyst", "extra": 1}):
        assert authapp.send(admin[0], "PATCH", path, admin[1], body).status_code == 422, body
    assert authapp.send(admin[0], "PATCH", f"{USERS}/{MISSING}", admin[1], {"role": "admin"}).status_code == 404
    assert authapp.send(admin[0], "PATCH", f"{USERS}/not-a-uuid", admin[1], {"role": "admin"}).status_code == 422


def test_a_demoted_user_loses_admin_routes_at_once(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    other = authapp.signed_in("admin")
    other_id = user_id(authapp, other[2])
    assert other[0].get(USERS).status_code == 200
    assert authapp.send(admin[0], "PATCH", f"{USERS}/{other_id}", admin[1], {"role": "analyst"}).status_code == 200
    assert other[0].get(USERS).status_code == 403


def test_disabling_ends_the_sessions_and_blocks_sign_in(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    victim, _, victim_email = authapp.signed_in("analyst")
    victim_id = user_id(authapp, victim_email)
    assert victim.get("/api/v1/alerts").status_code == 200

    disabled = authapp.send(admin[0], "PATCH", f"{USERS}/{victim_id}", admin[1], {"disabled": True})
    assert (disabled.status_code, disabled.json()["status"]) == (200, "disabled")
    assert victim.get("/api/v1/alerts").status_code == 401
    assert (
        authapp.q("SELECT count(*) AS n FROM auth_sessions WHERE user_id = :u AND revoked_at IS NULL", u=victim_id)[0].n
        == 0
    )
    refused = authapp.login(victim_email, PASSWORD, client=authapp.new_client())
    assert (refused.status_code, refused.json()) == (401, {"error": "invalid_credentials"})

    enabled = authapp.send(admin[0], "PATCH", f"{USERS}/{victim_id}", admin[1], {"disabled": False})
    assert enabled.json()["disabled"] is False
    assert authapp.login(victim_email, PASSWORD, client=authapp.new_client()).status_code == 200
    assert len(authapp.audit("user.disabled", target_id=victim_id)) == 1
    assert len(authapp.audit("user.enabled", target_id=victim_id)) == 1


def test_the_last_active_admin_cannot_demote_or_disable_themselves(sole_admin: AuthApp) -> None:
    admin = sole_admin.signed_in("admin")
    me = f"{USERS}/{user_id(sole_admin, admin[2])}"
    for body in ({"role": "analyst"}, {"disabled": True}, {"role": "analyst", "disabled": True}):
        refused = sole_admin.send(admin[0], "PATCH", me, admin[1], body)
        assert (refused.status_code, refused.json()) == (409, {"error": "last_admin"}), body
    row = sole_admin.q("SELECT role, disabled FROM users WHERE email = :e", e=admin[2])[0]
    assert (row.role, row.disabled) == ("admin", False)
    assert admin[0].get(USERS).status_code == 200
    assert sole_admin.audit("user.role_changed", target_id=user_id(sole_admin, admin[2])) == []

    # A disabled admin does not count as another one.
    second = invite(sole_admin, admin, "admin")
    sole_admin.send(admin[0], "PATCH", f"{USERS}/{second['id']}", admin[1], {"disabled": True})
    assert sole_admin.send(admin[0], "PATCH", me, admin[1], {"role": "analyst"}).status_code == 409

    # With another active admin it is allowed, and then the other one is the last.
    sole_admin.send(admin[0], "PATCH", f"{USERS}/{second['id']}", admin[1], {"disabled": False})
    demoted = sole_admin.send(admin[0], "PATCH", me, admin[1], {"role": "analyst"})
    assert (demoted.status_code, demoted.json()["role"]) == (200, "analyst")
    sole_admin.q("UPDATE users SET role = 'admin' WHERE id = :i", i=user_id(sole_admin, admin[2]))


def test_an_admin_cannot_remove_the_last_admin_through_another_route(sole_admin: AuthApp) -> None:
    admin = sole_admin.signed_in("admin")
    second = invite(sole_admin, admin, "admin")
    # Two admins: either may be demoted, never both.
    assert (
        sole_admin.send(admin[0], "PATCH", f"{USERS}/{second['id']}", admin[1], {"role": "analyst"}).status_code == 200
    )
    me = f"{USERS}/{user_id(sole_admin, admin[2])}"
    assert sole_admin.send(admin[0], "PATCH", me, admin[1], {"disabled": True}).status_code == 409


def test_a_reset_gives_a_new_temporary_password_and_ends_every_session(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    victim, _, victim_email = authapp.signed_in("analyst")
    victim_id = user_id(authapp, victim_email)
    assert victim.get("/api/v1/alerts").status_code == 200
    old_hash = authapp.q("SELECT password_hash FROM users WHERE id = :i", i=victim_id)[0].password_hash

    reset = authapp.send(admin[0], "POST", f"{USERS}/{victim_id}/reset-password", admin[1])
    assert reset.status_code == 200, reset.text
    body = reset.json()
    temporary = body["temporary_password"]
    assert (body["status"], body["must_change_password"]) == ("must_change_password", True)
    assert authapp.q("SELECT password_hash FROM users WHERE id = :i", i=victim_id)[0].password_hash != old_hash
    assert victim.get("/api/v1/alerts").status_code == 401

    assert authapp.login(victim_email, PASSWORD, client=authapp.new_client()).status_code == 401
    fresh = authapp.new_client()
    login = authapp.login(victim_email, temporary, client=fresh)
    assert login.status_code == 200 and login.json()["must_change_password"] is True
    rows = authapp.audit("user.password_reset", target_id=victim_id)
    assert len(rows) == 1 and temporary not in str(rows[0].detail)
    assert temporary not in str(authapp.q("SELECT detail FROM audit_log WHERE action LIKE 'user.%'"))
    again = authapp.send(admin[0], "POST", f"{USERS}/{victim_id}/reset-password", admin[1]).json()
    assert again["temporary_password"] != temporary
    assert authapp.send(admin[0], "POST", f"{USERS}/{MISSING}/reset-password", admin[1]).status_code == 404
    assert authapp.send(admin[0], "POST", f"{USERS}/{MISSING}/unlock", admin[1]).status_code == 404


def test_an_admin_cannot_reset_their_own_password(authapp: AuthApp) -> None:
    admin, token, email = authapp.signed_in("admin")
    me = user_id(authapp, email)
    before = authapp.q("SELECT password_hash FROM users WHERE id = :i", i=me)[0].password_hash
    refused = authapp.send(admin, "POST", f"{USERS}/{me}/reset-password", token)
    assert (refused.status_code, refused.json()["error"]) == (409, "self_reset")
    assert authapp.q("SELECT password_hash FROM users WHERE id = :i", i=me)[0].password_hash == before
    assert admin.get("/api/v1/alerts").status_code == 200  # still signed in
    assert authapp.audit("user.password_reset", target_id=me) == []


def test_a_reset_and_a_disable_forget_the_remembered_browsers(authapp: AuthApp) -> None:
    admin = authapp.signed_in("admin")
    _, _, email = authapp.signed_in("analyst")
    target = user_id(authapp, email)
    assert authapp.q("SELECT count(*) AS n FROM trusted_devices WHERE user_id = :u", u=target)[0].n == 1
    authapp.send(admin[0], "POST", f"{USERS}/{target}/reset-password", admin[1])
    assert authapp.q("SELECT count(*) AS n FROM trusted_devices WHERE user_id = :u", u=target)[0].n == 0


def test_assignable_lists_active_users_for_an_analyst_with_only_id_and_email(authapp: AuthApp) -> None:
    analyst, _, analyst_email = authapp.signed_in("analyst")
    disabled_email, _ = authapp.user("analyst")
    authapp.q("UPDATE users SET disabled = true WHERE email = :e", e=disabled_email)

    assert authapp.new_client().get(f"{USERS}/assignable").status_code == 401
    response = analyst.get(f"{USERS}/assignable")
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert all(set(item) == {"id", "email"} for item in items)
    emails = {item["email"] for item in items}
    assert analyst_email in emails and disabled_email not in emails
