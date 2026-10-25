"""Trusted-device cookies, the per-device lockout bucket and the per-session password guard (ADR 0005)."""

import hashlib

from fastapi.testclient import TestClient

from rogue_server.api.auth import lockout, session, trusted
from rogue_server.api.auth.lockout import ACCOUNT_LIMIT, LOCK_AFTER

from .auth_util import NEW_PASSWORD, PASSWORD, AuthApp

WRONG = "wrong password 12"
TRUSTED_IP = "198.51.100.7"


def _trusted_client(authapp: AuthApp, email: str, ip: str = TRUSTED_IP) -> TestClient:
    client = authapp.new_client(ip)
    assert authapp.login(email, client=client).status_code == 200
    assert client.cookies.get(trusted.COOKIE) is not None
    return client


def _device_rows(authapp: AuthApp, email: str) -> list[bytes]:
    rows = authapp.q(
        "SELECT d.token_sha256 FROM trusted_devices d JOIN users u ON u.id = d.user_id WHERE u.email = :e", e=email
    )
    return [bytes(r.token_sha256) for r in rows]


def test_the_device_cookie_is_hardened_and_only_its_hash_is_stored(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    response = authapp.login(email)
    cookies = [c for c in response.headers.get_list("set-cookie") if c.startswith(f"{trusted.COOKIE}=")]
    assert len(cookies) == 1
    attributes = {p.strip().lower() for p in cookies[0].split(";")[1:]}
    assert {"secure", "httponly", "path=/", "samesite=strict"} <= attributes
    assert not any(a.startswith("domain") for a in attributes)
    assert f"max-age={authapp.app.settings.rogue_device_cookie_days * 86400}" in attributes
    raw = authapp.client.cookies.get(trusted.COOKIE)
    assert raw is not None
    assert _device_rows(authapp, email) == [hashlib.sha256(raw.encode()).digest()]
    assert raw not in " ".join(str(tuple(r)) for r in authapp.q("SELECT * FROM trusted_devices"))


def test_the_device_cookie_lifetime_follows_the_setting(authapp_week: AuthApp) -> None:
    email, _ = authapp_week.user()
    response = authapp_week.login(email)
    cookie = next(c for c in response.headers.get_list("set-cookie") if c.startswith(f"{trusted.COOKIE}="))
    assert f"max-age={7 * 86400}" in cookie.lower()
    (row,) = authapp_week.q(
        "SELECT expires_at - now() AS left FROM trusted_devices d JOIN users u ON u.id = d.user_id WHERE u.email = :e",
        e=email,
    )
    assert 6.9 * 86400 < row.left.total_seconds() <= 7 * 86400


def test_a_trusted_device_logs_in_while_untrusted_attempts_trip_the_backstop_and_the_ip_lock(authapp: AuthApp) -> None:
    email, _ = authapp.user("admin")
    owner = _trusted_client(authapp, email)
    for n in range(ACCOUNT_LIMIT // LOCK_AFTER):  # 10 IPs x 5 failures
        stranger = authapp.new_client(f"203.0.113.{n + 10}")
        for _ in range(LOCK_AFTER):
            authapp.login(email, WRONG, client=stranger)
    stranger = authapp.new_client(TRUSTED_IP)  # the owner's own IP, now locked for untrusted attempts
    for _ in range(LOCK_AFTER):
        authapp.login(email, WRONG, client=stranger)
    assert authapp.audit("login.account_backstop")
    assert authapp.login(email, client=authapp.new_client(TRUSTED_IP)).status_code == 401  # untrusted: locked twice
    response = authapp.login(email, client=owner)
    assert response.status_code == 200
    assert authapp.audit("login.success")[-1].detail == {"trusted_device": True}


def test_a_trusted_device_is_not_limited_by_the_per_ip_login_rate(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    for _ in range(12):  # past LOGIN_PER_IP_MINUTE from the same IP
        assert authapp.login(email, client=owner).status_code == 200
    assert authapp.login(email, WRONG, client=authapp.new_client(TRUSTED_IP)).status_code == 401


def test_a_trusted_device_locks_on_its_own_bucket_and_loses_its_cookie(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    old = owner.cookies.get(trusted.COOKIE)
    assert old is not None
    for _ in range(LOCK_AFTER - 1):
        assert authapp.login(email, WRONG, client=owner).status_code == 401
    assert len(_device_rows(authapp, email)) == 1
    last = authapp.login(email, WRONG, client=owner)
    assert last.status_code == 401 and last.json() == {"error": "invalid_credentials"}
    assert f"{trusted.COOKIE}=" in last.headers["set-cookie"] and "max-age=0" in last.headers["set-cookie"].lower()
    assert _device_rows(authapp, email) == []
    assert owner.cookies.get(trusted.COOKIE) is None
    assert authapp.audit("login.device_locked")
    # The old cookie value is now unknown, so it is untrusted: it gets no pass over a locked IP.
    for _ in range(LOCK_AFTER):
        authapp.login(email, WRONG, client=authapp.new_client(TRUSTED_IP))
    replay = authapp.new_client(TRUSTED_IP)
    replay.cookies.set(trusted.COOKIE, old, domain="testserver.local")
    assert authapp.login(email, client=replay).status_code == 401
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked"}


def test_trusted_failures_do_not_touch_the_ip_or_account_counters(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    for _ in range(LOCK_AFTER - 1):
        authapp.login(email, WRONG, client=owner)
    assert authapp.q("SELECT 1 FROM rate_limits WHERE key LIKE 'lockacct:%' AND hits > 0") == []
    assert authapp.q("SELECT 1 FROM rate_limits WHERE key LIKE 'lock:%' AND hits > 0") == []
    assert authapp.login(email, client=owner).status_code == 200  # 4 failures, then the right password


def test_an_unknown_device_cookie_is_untrusted(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    stranger = authapp.new_client("203.0.113.9")
    stranger.cookies.set(trusted.COOKIE, "A" * 43, domain="testserver.local")
    for _ in range(LOCK_AFTER):
        assert authapp.login(email, WRONG, client=stranger).status_code == 401
    assert [r.hits for r in authapp.q("SELECT hits FROM rate_limits WHERE key LIKE 'lock:%'")] == [LOCK_AFTER]
    assert authapp.login(email, client=stranger).status_code == 401  # locked like any other untrusted client


def test_a_malformed_device_cookie_is_untrusted(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    client = authapp.new_client("203.0.113.9")
    client.cookies.set(trusted.COOKIE, "not a token'; --", domain="testserver.local")
    assert authapp.login(email, WRONG, client=client).status_code == 401
    assert authapp.login(email, client=client).status_code == 200


def test_another_users_device_cookie_gives_no_advantage(authapp: AuthApp) -> None:
    victim_email, _ = authapp.user()
    other_email, _ = authapp.user()
    other = _trusted_client(authapp, other_email, "198.51.100.20")
    borrowed = other.cookies.get(trusted.COOKIE)
    assert borrowed is not None
    thief = authapp.new_client("203.0.113.9")
    thief.cookies.set(trusted.COOKIE, borrowed, domain="testserver.local")
    for _ in range(LOCK_AFTER):
        authapp.login(victim_email, WRONG, client=thief)
    assert authapp.login(victim_email, client=thief).status_code == 401  # locked like an untrusted client
    assert len(_device_rows(authapp, other_email)) == 1  # the real owner's device is untouched
    assert authapp.login(other_email, client=other).status_code == 200


def test_a_password_change_revokes_the_other_devices_and_keeps_the_current_one(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    laptop = _trusted_client(authapp, email, "198.51.100.30")
    phone = _trusted_client(authapp, email, "198.51.100.31")
    assert len(_device_rows(authapp, email)) == 2
    csrf = laptop.get("/api/v1/auth/session").json()["csrf_token"]
    response = authapp.send(
        laptop, "POST", "/api/v1/auth/password", csrf, {"current_password": PASSWORD, "new_password": NEW_PASSWORD}
    )
    assert response.status_code == 200
    kept = laptop.cookies.get(trusted.COOKIE)
    assert kept is not None
    assert _device_rows(authapp, email) == [hashlib.sha256(kept.encode()).digest()]
    # The phone's cookie is unknown now: with its IP locked for untrusted attempts it gets no pass.
    for _ in range(LOCK_AFTER):
        authapp.login(email, WRONG, client=authapp.new_client("198.51.100.31"))
    assert authapp.login(email, NEW_PASSWORD, client=phone).status_code == 401
    assert authapp.login(email, NEW_PASSWORD, client=laptop).status_code == 200


def test_the_device_cap_evicts_the_least_recently_used(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    first = _trusted_client(authapp, email, "198.51.100.100")
    first_raw = first.cookies.get(trusted.COOKIE)
    second = _trusted_client(authapp, email, "198.51.100.99")
    second_raw = second.cookies.get(trusted.COOKIE)
    assert first_raw is not None and second_raw is not None
    clients = [_trusted_client(authapp, email, f"198.51.100.{101 + n}") for n in range(trusted.MAX_DEVICES - 3)]
    assert len(_device_rows(authapp, email)) == trusted.MAX_DEVICES - 1
    assert authapp.login(email, client=first).status_code == 200  # the oldest device is now the most recently used
    _trusted_client(authapp, email, "198.51.100.150")
    _trusted_client(authapp, email, "198.51.100.151")
    rows = _device_rows(authapp, email)
    assert len(rows) == trusted.MAX_DEVICES
    assert hashlib.sha256(first_raw.encode()).digest() in rows
    assert hashlib.sha256(second_raw.encode()).digest() not in rows
    newest = clients[-1].cookies.get(trusted.COOKIE)
    assert newest is not None and hashlib.sha256(newest.encode()).digest() in rows


def test_attempts_are_counted_before_the_password_is_checked(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    (device,) = authapp.q(
        "SELECT d.id FROM trusted_devices d JOIN users u ON u.id = d.user_id WHERE u.email = :e", e=email
    )
    for _ in range(LOCK_AFTER):  # five requests already past the lookup and waiting on the password hash
        lockout.reserve_device_attempt(authapp.app.api, str(device.id))
    response = authapp.login(email, client=owner)  # even the right password is refused unverified
    assert response.status_code == 401 and f"{trusted.COOKIE}=" in response.headers["set-cookie"]
    assert _device_rows(authapp, email) == []
    assert authapp.audit("login.device_locked")
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked", "trusted_device": True}


def test_a_successful_trusted_login_clears_the_device_count(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    for _ in range(2):
        for _ in range(LOCK_AFTER - 1):
            assert authapp.login(email, WRONG, client=owner).status_code == 401
        assert authapp.login(email, client=owner).status_code == 200
    assert len(_device_rows(authapp, email)) == 1


def test_a_disabled_user_on_a_trusted_device_is_audited_as_disabled(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    authapp.q("UPDATE users SET disabled = true WHERE email = :e", e=email)
    assert authapp.login(email, client=owner).status_code == 401
    assert authapp.audit("login.failure")[-1].detail == {"reason": "disabled", "trusted_device": True}


def test_an_expired_device_is_untrusted(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    owner = _trusted_client(authapp, email)
    authapp.q("UPDATE trusted_devices SET expires_at = now() - interval '1 minute'")
    for _ in range(LOCK_AFTER):
        authapp.login(email, WRONG, client=authapp.new_client(TRUSTED_IP))
    assert authapp.login(email, client=owner).status_code == 401


def _session_clones(authapp: AuthApp, client: TestClient, ips: list[str]) -> list[TestClient]:
    """Clients on other IPs that present the same session cookie, like a thief who rotates addresses."""
    raw = client.cookies.get(session.COOKIE)
    assert raw is not None
    clones = []
    for ip in ips:
        clone = authapp.new_client(ip)
        clone.cookies.set(session.COOKIE, raw, domain="testserver.local")
        clones.append(clone)
    return clones


def test_five_wrong_current_passwords_revoke_the_session_whatever_the_ip(authapp: AuthApp) -> None:
    client, csrf, email = authapp.signed_in()
    thieves = _session_clones(authapp, client, [f"203.0.113.{n + 1}" for n in range(5)])
    codes = [
        authapp.send(
            thief, "POST", "/api/v1/auth/password", csrf, {"current_password": WRONG, "new_password": NEW_PASSWORD}
        ).status_code
        for thief in thieves
    ]
    assert codes == [403, 403, 403, 403, 401]  # one wrong guess per IP, and still revoked at 5
    assert client.get("/api/v1/auth/session").status_code == 401
    assert authapp.audit("password.session_revoked")


def test_password_guesses_with_a_stolen_session_do_not_lock_the_real_user_out(authapp: AuthApp) -> None:
    client, csrf, email = authapp.signed_in()
    (thief,) = _session_clones(authapp, client, ["203.0.113.50"])
    for _ in range(LOCK_AFTER):
        authapp.send(
            thief, "POST", "/api/v1/auth/password", csrf, {"current_password": WRONG, "new_password": NEW_PASSWORD}
        )
    assert authapp.q("SELECT 1 FROM rate_limits WHERE key LIKE 'lock%' AND hits > 0") == []
    assert authapp.login(email, client=authapp.new_client("198.51.100.77")).status_code == 200
    assert authapp.login(email, client=authapp.new_client("203.0.113.50")).status_code == 200


def test_the_session_guess_count_is_per_session(authapp: AuthApp) -> None:
    client, csrf, email = authapp.signed_in()
    for _ in range(LOCK_AFTER - 1):
        authapp.send(
            client, "POST", "/api/v1/auth/password", csrf, {"current_password": WRONG, "new_password": NEW_PASSWORD}
        )
    other = authapp.new_client("198.51.100.90")
    authapp.login(email, client=other)  # another session of the same user starts at zero
    csrf2 = other.get("/api/v1/auth/session").json()["csrf_token"]
    response = authapp.send(
        other, "POST", "/api/v1/auth/password", csrf2, {"current_password": WRONG, "new_password": NEW_PASSWORD}
    )
    assert response.status_code == 403 and other.get("/api/v1/auth/session").status_code == 200
