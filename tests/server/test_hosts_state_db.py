"""Host `state`, `cause` and `first_seen_at` (what the Hosts page and the Add-host wizard read)."""

import secrets
from datetime import UTC, datetime, timedelta

import pytest

from .auth_util import AuthApp
from .read_util import HOSTS, NOW, Seed


def replay_host(seed: Seed, *, status: str = "active") -> str:
    host = seed.host(status=status)
    seed.q("UPDATE hosts SET kind = 'replay' WHERE id = :h", h=host)
    return host


def state(authapp: AuthApp, host: str) -> dict:
    response = authapp.signed_in("analyst")[0].get(f"{HOSTS}/{host}")
    assert response.status_code == 200
    return response.json()


def test_every_state_has_a_plain_cause(authapp: AuthApp) -> None:
    seed = Seed(authapp)
    seed.activate()
    healthy = seed.host()
    # The server's own clock, read now: NOW was fixed at import and a slow collection makes it minutes old.
    silent = seed.host(seen=datetime.now(UTC) - timedelta(minutes=30))
    never_reported = seed.host(seen=None)
    warning = seed.host(capture_stats={"lost": 2})
    not_enrolled = seed.host(status="pending", seen=None)
    disabled = seed.host(status="disabled")

    hosts = {
        "healthy": healthy,
        "silent": silent,
        "never_reported": never_reported,
        "warning": warning,
        "not_enrolled": not_enrolled,
        "disabled": disabled,
    }
    got = {name: state(authapp, h) for name, h in hosts.items()}
    assert {k: v["state"] for k, v in got.items()} == {
        "healthy": "healthy",
        "silent": "silent",
        "never_reported": "silent",
        "warning": "warning",
        "not_enrolled": "not_enrolled",
        "disabled": "disabled",
    }
    assert got["healthy"]["cause"] == "Reporting normally."
    assert got["silent"]["cause"].startswith("No report for 30 min.")
    assert got["never_reported"]["cause"].startswith("Nothing received yet.")
    assert "Capture lost 2" in got["warning"]["cause"]
    assert got["not_enrolled"]["cause"].startswith("No sensor has enrolled yet.")
    assert got["not_enrolled"]["first_seen_at"] is None
    assert got["disabled"]["cause"] == "Reports are not accepted from this host."
    assert all(v["cause"] for v in got.values())


def test_a_replay_host_is_a_test_unless_disabled(authapp: AuthApp) -> None:
    seed = Seed(authapp)
    for status in ("active", "pending"):
        host = state(authapp, replay_host(seed, status=status))
        assert host["state"] == "test" and host["cause"] == "Replayed demo data. No sensor is expected."
    assert state(authapp, replay_host(seed, status="disabled"))["state"] == "disabled"


def test_enrolling_flips_not_enrolled_to_connected_and_revoking_to_revoked(authapp: AuthApp) -> None:
    client, csrf, _ = authapp.signed_in("admin")
    created = authapp.send(client, "POST", HOSTS, csrf, {"name": f"wiz-{secrets.token_hex(4)}"}).json()
    host_id = created["host_id"]

    waiting = client.get(f"{HOSTS}/{host_id}").json()
    assert (waiting["state"], waiting["first_seen_at"]) == ("not_enrolled", None)

    assert authapp.app.enroll(created["enrollment_token"]).status_code == 200
    connected = client.get(f"{HOSTS}/{host_id}").json()
    assert connected["state"] == "healthy" and connected["first_seen_at"] is not None

    authapp.send(client, "POST", f"{HOSTS}/{host_id}/revoke", csrf)
    revoked = client.get(f"{HOSTS}/{host_id}").json()
    assert revoked["state"] == "revoked" and revoked["cause"].startswith("Its token was revoked")
    assert revoked["first_seen_at"] == connected["first_seen_at"]


def test_a_pending_host_with_a_revoked_token_is_revoked_not_never_enrolled(authapp: AuthApp) -> None:
    seed = Seed(authapp)
    host = seed.host(status="pending", seen=None)
    seed.q(
        "INSERT INTO host_tokens (id, host_id, secret_sha256, status, expires_at)"
        " VALUES (:i, :h, :d, 'revoked', now() + interval '1 day')",
        i=secrets.token_hex(8),
        h=host,
        d=b"\x00" * 32,
    )
    assert state(authapp, host)["state"] == "revoked"


def test_the_list_carries_the_same_fields_and_counts(authapp: AuthApp) -> None:
    seed = Seed(authapp)
    seed.activate()
    name = f"count-{secrets.token_hex(3)}"
    host = seed.host(name=name)
    session = seed.session(host, last=NOW)
    seed.alert(session, "high")
    seed.alert(seed.session(host, last=NOW), "low", "closed")
    client = authapp.signed_in("analyst")[0]
    items = client.get(HOSTS, params={"after": name[:-1], "limit": 200}).json()["items"]
    mine = next(h for h in items if h["id"] == host)
    assert (mine["n_sessions"], mine["open_alerts"], mine["state"]) == (2, 1, "healthy")
    assert mine == client.get(f"{HOSTS}/{host}").json()


@pytest.mark.parametrize("path", [HOSTS, f"{HOSTS}/00000000-0000-0000-0000-000000000000"])
def test_state_routes_still_need_a_session(authapp: AuthApp, path: str) -> None:
    assert authapp.new_client().get(path).status_code == 401
