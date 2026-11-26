"""Host routes: create, enroll with the issued token, revoke, rename and read, over the https test app."""

import secrets
import uuid

import pytest

from .auth_util import AuthApp

HOSTS = "/api/v1/hosts"
SECRET_KEYS = {"secret_sha256", "token", "secret", "token_id", "password_hash"}


def unique(prefix: str = "lab") -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def walk(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in walk(v)}
    if isinstance(value, list):
        return {k for v in value for k in walk(v)}
    return set()


def test_create_enroll_use_revoke_and_the_old_token_dies(authapp: AuthApp) -> None:
    client, csrf, email = authapp.signed_in("admin")
    name = unique()
    created = authapp.send(client, "POST", HOSTS, csrf, {"name": name})
    assert created.status_code == 201
    host_id, token = created.json()["host_id"], created.json()["enrollment_token"]
    assert token.startswith("rge_") and "expires_at" in created.json()

    pending = client.get(f"{HOSTS}/{host_id}").json()
    assert (pending["status"], pending["enrollment_token"]["status"]) == ("pending", "unused")

    enrolled = authapp.app.enroll(token)
    assert enrolled.status_code == 200
    host_token = enrolled.json()["host_token"]
    assert authapp.app.config(host_token).status_code == 200
    assert authapp.app.enroll(token).status_code == 401  # single use
    assert client.get(f"{HOSTS}/{host_id}").json()["status"] == "active"

    revoked = authapp.send(client, "POST", f"{HOSTS}/{host_id}/revoke", csrf)
    assert revoked.status_code == 200 and revoked.json()["host_tokens"] == 1
    assert authapp.app.config(host_token).status_code == 401
    after = client.get(f"{HOSTS}/{host_id}").json()
    assert (after["status"], after["host_token"]["status"]) == ("pending", "none")

    actions = [r.action for r in authapp.q("SELECT action FROM audit_log WHERE target_id = :h ORDER BY id", h=host_id)]
    assert actions[:2] == ["host.created", "enrollment.issued"] and actions[-1] == "host.revoked"
    created_row = authapp.audit("host.created", target_id=host_id)[0]
    assert (created_row.actor_type, created_row.detail) == ("user", {})
    assert authapp.q("SELECT 1 FROM users WHERE id = :a", a=created_row.actor_id)


def test_a_new_enrollment_token_replaces_the_unused_one_and_revoke_kills_it(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    made = authapp.send(client, "POST", HOSTS, csrf, {"name": unique()}).json()
    host_id, first = made["host_id"], made["enrollment_token"]
    created = authapp.send(client, "POST", f"{HOSTS}/{host_id}/enrollment-tokens", csrf)
    assert created.status_code == 201
    second = created.json()["enrollment_token"]
    third = authapp.send(client, "POST", f"{HOSTS}/{host_id}/enrollment-tokens", csrf).json()["enrollment_token"]
    assert authapp.app.enroll(first).status_code == 401
    assert authapp.app.enroll(second).status_code == 401
    revoked = authapp.send(client, "POST", f"{HOSTS}/{host_id}/revoke", csrf)
    assert revoked.json() == {"host_tokens": 0, "enrollment_tokens": 1}
    assert authapp.app.enroll(third).status_code == 401


def test_a_disabled_host_gets_no_new_enrollment_token(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    host_id = authapp.send(client, "POST", HOSTS, csrf, {"name": unique()}).json()["host_id"]
    authapp.q("UPDATE hosts SET status = 'disabled' WHERE id = :h", h=host_id)
    response = authapp.send(client, "POST", f"{HOSTS}/{host_id}/enrollment-tokens", csrf)
    assert response.status_code == 409 and response.json() == {"error": "host_disabled"}


def test_names_are_unique_and_validated(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    name = unique()
    assert authapp.send(client, "POST", HOSTS, csrf, {"name": name}).status_code == 201
    dup = authapp.send(client, "POST", HOSTS, csrf, {"name": name})
    assert dup.status_code == 409 and dup.json() == {"error": "name_taken"}
    for body in ({"name": ""}, {"name": "a" * 65}, {"name": "-lead"}, {"name": "bad/slash"}, {"name": 5}, {}):
        assert authapp.send(client, "POST", HOSTS, csrf, body).status_code == 422, body
    assert authapp.send(client, "POST", HOSTS, csrf, {"name": unique(), "kind": "replay"}).status_code == 422


def test_patch_renames_and_audits_the_old_and_new_names(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    first, second = unique("one"), unique("two")
    host_id = authapp.send(client, "POST", HOSTS, csrf, {"name": first}).json()["host_id"]
    other = authapp.send(client, "POST", HOSTS, csrf, {"name": second}).json()["host_id"]
    new_name = unique("renamed")
    renamed = authapp.send(client, "PATCH", f"{HOSTS}/{host_id}", csrf, {"name": new_name})
    assert renamed.status_code == 200 and renamed.json()["name"].startswith("renamed-")
    clash = authapp.send(client, "PATCH", f"{HOSTS}/{other}", csrf, {"name": renamed.json()["name"]})
    assert clash.status_code == 409
    assert (
        authapp.send(client, "PATCH", f"{HOSTS}/{host_id}", csrf, {"name": "x", "status": "active"}).status_code == 422
    )
    assert authapp.audit("host.updated", target_id=host_id)[0].detail == {
        "fields": ["name"],
        "old_name": first,
        "new_name": new_name,
    }
    assert len(authapp.audit("host.updated", target_id=other)) == 0  # the 409 rename was rolled back, not audited


def test_unknown_hosts_are_404_and_bad_ids_422(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    missing = str(uuid.uuid4())
    assert client.get(f"{HOSTS}/{missing}").status_code == 404
    assert authapp.send(client, "POST", f"{HOSTS}/{missing}/revoke", csrf).status_code == 404
    assert authapp.send(client, "POST", f"{HOSTS}/{missing}/enrollment-tokens", csrf).status_code == 404
    assert authapp.send(client, "PATCH", f"{HOSTS}/{missing}", csrf, {"name": "x"}).status_code == 404
    assert client.get(f"{HOSTS}/not-a-uuid").status_code == 422


def test_admin_routes_need_a_csrf_token(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    host_id = authapp.send(client, "POST", HOSTS, csrf, {"name": unique()}).json()["host_id"]
    for method, path, body in (
        ("POST", HOSTS, {"name": unique()}),
        ("POST", f"{HOSTS}/{host_id}/enrollment-tokens", None),
        ("POST", f"{HOSTS}/{host_id}/revoke", None),
        ("PATCH", f"{HOSTS}/{host_id}", {"name": unique()}),
    ):
        assert authapp.send(client, method, path, None, body).status_code == 403, path


def test_reads_expose_no_secrets_and_page_by_name(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("analyst")
    admin, admin_csrf, _ = authapp.signed_in("admin")
    host_id = authapp.app.enrolled()[0]
    created = authapp.send(admin, "POST", HOSTS, admin_csrf, {"name": unique()}).json()
    listing = client.get(HOSTS)
    assert listing.status_code == 200
    detail = client.get(f"{HOSTS}/{created['host_id']}")
    text = listing.text + detail.text
    assert created["enrollment_token"] not in text
    assert not walk(listing.json()) & SECRET_KEYS and not walk(detail.json()) & SECRET_KEYS
    assert set(detail.json()["enrollment_token"]) == {"status", "expires_at"}
    assert set(detail.json()["host_token"]) == {"status", "expires_at"}
    assert "rgh_" not in text and "rge_" not in text
    assert host_id in {h["id"] for h in client.get(f"{HOSTS}?limit=200").json()["items"]}
    page = client.get(f"{HOSTS}?limit=1").json()
    assert len(page["items"]) == 1 and page["next_cursor"] == page["items"][0]["name"]
    rest = client.get(HOSTS, params={"limit": 1, "after": page["next_cursor"]}).json()
    assert rest["items"][0]["name"] > page["items"][0]["name"]
    for bad in ({"limit": 0}, {"limit": 201}):
        assert client.get(HOSTS, params=bad).status_code == 422


@pytest.mark.parametrize(("method", "path"), [("GET", HOSTS), ("POST", HOSTS)])
def test_hosts_routes_need_a_session(authapp: AuthApp, method: str, path: str) -> None:
    response = authapp.new_client().request(method, path, json={"name": "x"} if method == "POST" else None)
    assert response.status_code == 401
