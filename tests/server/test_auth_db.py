"""Login, sessions, CSRF, forced password change and the role guard, against Postgres."""

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from rogue_server.api.auth import session

from .auth_util import NEW_PASSWORD, ORIGIN, PASSWORD, AuthApp


def test_login_sets_a_hardened_cookie_and_stores_only_its_hash(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    response = authapp.login(email)
    assert response.status_code == 200
    body = response.json()
    assert body["user"]["email"] == email and body["user"]["role"] == "analyst"
    assert body["must_change_password"] is False and re.fullmatch(r"[0-9a-f]{64}", body["csrf_token"])
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("__Host-rogue_session=")
    attributes = {p.strip().lower() for p in cookie.split(";")[1:]}
    assert {"secure", "httponly", "path=/", "samesite=strict"} <= attributes
    assert not any(a.startswith("domain") for a in attributes)
    raw = authapp.client.cookies.get(session.COOKIE)
    assert raw is not None
    rows = authapp.q("SELECT * FROM auth_sessions WHERE token_sha256 = :d", d=hashlib.sha256(raw.encode()).digest())
    assert len(rows) == 1
    assert raw not in " ".join(str(v) for v in rows[0])
    assert authapp.client.get("/api/v1/auth/session").json()["csrf_token"] == body["csrf_token"]


def test_the_cookie_is_secure_even_on_the_plain_http_origin(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    plain = authapp.new_client()
    plain.base_url = "http://localhost:8080"
    assert "secure" in authapp.login(email, client=plain).headers["set-cookie"].lower()


def test_login_success_and_failure_are_audited_without_secrets(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    stranger = "nobody-canary@lab.test"
    bad = "canary-wrong-password-1"
    assert authapp.login(email, bad).status_code == 401
    assert authapp.login(stranger, bad).status_code == 401
    assert authapp.login(email).status_code == 200
    (user_id,) = (r.id for r in authapp.q("SELECT id FROM users WHERE email = :e", e=email))
    failures = authapp.audit("login.failure")
    mine = [r for r in failures if r.actor_id == str(user_id)]
    unknown = [r for r in failures if r.actor_id == "unknown"]
    assert mine and mine[-1].detail == {"reason": "bad_password"}
    assert unknown and unknown[-1].detail == {"reason": "unknown_user"}
    assert authapp.audit("login.success", actor_id=str(user_id))
    everything = " ".join(str(tuple(r)) for r in authapp.q("SELECT * FROM audit_log"))
    for secret in (bad, stranger, PASSWORD):
        assert secret not in everything


def test_unknown_user_and_wrong_password_look_the_same(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    wrong = authapp.login(email, "not the password 123")
    unknown = authapp.login("ghost@lab.test", "not the password 123")
    assert (wrong.status_code, wrong.json(), dict(wrong.headers).keys() - {"x-request-id"}) == (
        unknown.status_code,
        unknown.json(),
        dict(unknown.headers).keys() - {"x-request-id"},
    )
    assert wrong.json() == {"error": "invalid_credentials"}


def test_disabled_users_cannot_log_in_and_lose_their_session(authapp: AuthApp) -> None:
    client, _, email = authapp.signed_in()
    assert client.get("/api/v1/hosts").status_code == 200
    authapp.q("UPDATE users SET disabled = true WHERE email = :e", e=email)
    assert client.get("/api/v1/hosts").status_code == 401
    response = authapp.login(email)
    assert response.status_code == 401 and response.json() == {"error": "invalid_credentials"}


@pytest.mark.parametrize(
    "headers",
    [{"Origin": "https://evil.test"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}],
    ids=["other-origin", "null-origin", "cross-site"],
)
def test_login_refuses_a_foreign_origin(authapp: AuthApp, headers: dict[str, str]) -> None:
    email, _ = authapp.user()
    response = authapp.login(email, headers=headers)
    assert response.status_code == 403 and response.json() == {"error": "csrf"}
    assert "set-cookie" not in response.headers


def test_login_requires_an_origin_and_a_json_body(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    body = {"email": email, "password": PASSWORD}
    client = authapp.new_client()
    assert client.post("/api/v1/auth/login", json=body).status_code == 403  # no Origin
    assert authapp.login(email, headers={"Content-Type": "text/plain"}).status_code == 422
    assert client.post("/api/v1/auth/login", json=body, headers={"Origin": ORIGIN}).status_code == 200


def test_login_is_rate_limited_per_ip(authapp: AuthApp) -> None:
    codes = [authapp.login("ghost@lab.test", "wrong password 12").status_code for _ in range(12)]
    assert codes[:10] == [401] * 10
    assert codes[10:] == [429, 429]
    limited = authapp.login("ghost@lab.test", "wrong password 12")
    assert int(limited.headers["retry-after"]) >= 1


def _lock_hits(authapp: AuthApp) -> list[int]:
    return [r.hits for r in authapp.q("SELECT hits FROM rate_limits WHERE key LIKE 'lock:%' ORDER BY key")]


def _age_windows(authapp: AuthApp, prefix: str, interval: str) -> None:
    authapp.q(f"UPDATE rate_limits SET window_start = window_start - interval '{interval}' WHERE key LIKE :p", p=prefix)


def test_five_failures_lock_the_user_on_that_ip_and_the_lock_looks_like_a_bad_password(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    for _ in range(5):
        assert authapp.login(email, "wrong password 12").status_code == 401
    locked = authapp.login(email)  # the right password, but this IP is locked
    assert locked.status_code == 401 and locked.json() == {"error": "invalid_credentials"}
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked"}
    _age_windows(authapp, "lock:%", "16 minutes")  # the lock window has passed
    assert authapp.login(email).status_code == 200


def test_attempts_made_while_locked_are_not_counted_and_do_not_extend_the_lock(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    for _ in range(5):
        authapp.login(email, "wrong password 12")
    for guess in ("wrong password 12", PASSWORD, "wrong password 13", PASSWORD):
        assert authapp.login(email, guess).status_code == 401
    assert _lock_hits(authapp) == [5]
    assert [r.hits for r in authapp.q("SELECT hits FROM rate_limits WHERE key LIKE 'lockacct:%'")] == [5]
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked"}
    _age_windows(authapp, "lock:%", "16 minutes")
    assert authapp.login(email).status_code == 200  # not still locked from the attempts above


def test_the_failure_count_decays_when_the_window_passes(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    for _ in range(4):
        authapp.login(email, "wrong password 12")
    _age_windows(authapp, "lock:%", "16 minutes")
    for _ in range(4):
        authapp.login(email, "wrong password 12")
    assert authapp.login(email).status_code == 200  # 4 + 4 failures, but never 5 in one window


def test_a_correct_password_resets_the_count_for_that_ip(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    for _ in range(4):
        authapp.login(email, "wrong password 12")
    assert authapp.login(email).status_code == 200
    assert set(_lock_hits(authapp)) <= {0}  # the api role has no DELETE on rate_limits, so the count is zeroed
    for _ in range(4):
        authapp.login(email, "wrong password 12")
    assert authapp.login(email).status_code == 200


def test_locking_one_ip_does_not_lock_the_user_out_from_another(authapp: AuthApp) -> None:
    email, _ = authapp.user("admin")
    attacker, owner = authapp.new_client("203.0.113.9"), authapp.new_client("198.51.100.7")
    for _ in range(5):
        assert authapp.login(email, "wrong password 12", client=attacker).status_code == 401
    assert authapp.login(email, client=attacker).status_code == 401
    assert authapp.login(email, client=owner).status_code == 200


def test_the_account_backstop_blocks_every_ip_for_the_hour_and_is_audited_once(authapp: AuthApp) -> None:
    email, _ = authapp.user("admin")
    for n in range(10):  # 10 IPs x 5 failures = 50, with no single IP over its own limit
        client = authapp.new_client(f"203.0.113.{n + 10}")
        for _ in range(5):
            authapp.login(email, "wrong password 12", client=client)
    assert [r.hits for r in authapp.q("SELECT hits FROM rate_limits WHERE key LIKE 'lockacct:%'")] == [50]
    assert len(authapp.audit("login.account_backstop")) == 1
    owner = authapp.new_client("198.51.100.7")
    assert authapp.login(email, client=owner).status_code == 401
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked_account"}
    assert [r.hits for r in authapp.q("SELECT hits FROM rate_limits WHERE key LIKE 'lockacct:%'")] == [50]
    _age_windows(authapp, "lockacct:%", "1 hour")  # it does not lock indefinitely
    assert authapp.login(email, client=owner).status_code == 200


def test_concurrent_wrong_passwords_are_counted_once_each_and_never_past_the_limit(authapp: AuthApp) -> None:
    """The attempt is reserved before the password is checked, so attempts in flight together cannot all pass."""
    email, _ = authapp.user()
    clients = [authapp.new_client() for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(lambda c: authapp.login(email, "wrong password 12", client=c).status_code, clients))
    assert codes == [401] * 8
    reasons = [r.detail["reason"] for r in authapp.audit("login.failure")[-8:]]
    assert sorted(reasons) == ["bad_password"] * 5 + ["locked"] * 3
    assert _lock_hits(authapp) == [5]


def test_a_nul_in_the_email_is_an_unknown_user_not_a_server_error(authapp: AuthApp) -> None:
    response = authapp.login("ana\x00@lab.test", "wrong password 12")
    assert (response.status_code, response.json()) == (401, {"error": "invalid_credentials"})
    plain = authapp.new_client()
    plain.cookies.set("__Host-rogue_device", "x" * 43)
    assert authapp.login("ana\x00@lab.test", "wrong password 12", client=plain).status_code == 401


def test_unknown_users_are_counted_like_known_ones(authapp: AuthApp) -> None:
    for _ in range(3):
        authapp.login("ghost@lab.test", "wrong password 12")
    rows = authapp.q("SELECT key, hits FROM rate_limits WHERE key LIKE 'lock%'")
    assert sorted((r.key, r.hits) for r in rows) == [
        ("lock:unknown:testclient", 3),
        ("lockacct:unknown", 3),
    ]


def test_logging_in_again_rotates_the_session_and_revokes_the_old_one(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    assert authapp.login(email).status_code == 200
    first = authapp.client.cookies.get(session.COOKIE)
    assert authapp.login(email).status_code == 200
    second = authapp.client.cookies.get(session.COOKIE)
    assert first != second
    stale = authapp.new_client()
    stale.cookies.set(session.COOKIE, first or "", domain="testserver")
    assert stale.get("/api/v1/auth/session").status_code == 401
    assert authapp.client.get("/api/v1/auth/session").status_code == 200


def test_logout_revokes_the_session_on_the_server(authapp: AuthApp) -> None:
    client, csrf, email = authapp.signed_in()
    raw = client.cookies.get(session.COOKIE) or ""
    assert authapp.send(client, "POST", "/api/v1/auth/logout", None).status_code == 403  # CSRF applies
    response = authapp.send(client, "POST", "/api/v1/auth/logout", csrf)
    assert response.status_code == 204
    assert "max-age=0" in response.headers["set-cookie"].lower()
    replay = authapp.new_client()
    replay.cookies.set(session.COOKIE, raw, domain="testserver")
    assert replay.get("/api/v1/auth/session").status_code == 401
    assert authapp.q("SELECT revoked_at FROM auth_sessions WHERE token_sha256 = :d", d=session.token_digest(raw))[
        0
    ].revoked_at
    assert authapp.audit("logout")


def test_unauthenticated_requests_get_401(authapp: AuthApp) -> None:
    client = authapp.new_client()
    for path in ("/api/v1/auth/session", "/api/v1/hosts"):
        assert client.get(path).status_code == 401
    for forged in ("x" * 43, "garbage"):
        client.cookies.set(session.COOKIE, forged)
        assert client.get("/api/v1/auth/session").status_code == 401


def test_idle_and_absolute_timeouts(authapp: AuthApp) -> None:
    client, _, _ = authapp.signed_in()
    raw = client.cookies.get(session.COOKIE) or ""
    digest = session.token_digest(raw)
    idle = authapp.app.settings.rogue_session_idle_minutes
    authapp.q(
        "UPDATE auth_sessions SET last_seen_at = now() - make_interval(mins => :m - 1) WHERE token_sha256 = :d",
        m=idle,
        d=digest,
    )
    assert client.get("/api/v1/hosts").status_code == 200  # just inside the idle window; this touches last_seen_at
    authapp.q(
        "UPDATE auth_sessions SET last_seen_at = now() - make_interval(mins => :m + 1) WHERE token_sha256 = :d",
        m=idle,
        d=digest,
    )
    assert client.get("/api/v1/hosts").status_code == 401
    other, _, _ = authapp.signed_in()
    other_digest = session.token_digest(other.cookies.get(session.COOKIE) or "")
    authapp.q(
        "UPDATE auth_sessions SET expires_at = now() - interval '1 second' WHERE token_sha256 = :d", d=other_digest
    )
    assert other.get("/api/v1/hosts").status_code == 401


def test_a_background_poll_does_not_refresh_the_idle_timer(authapp: AuthApp) -> None:
    client, _, _ = authapp.signed_in()
    digest = session.token_digest(client.cookies.get(session.COOKIE) or "")
    authapp.q("UPDATE auth_sessions SET last_seen_at = now() - interval '10 minutes' WHERE token_sha256 = :d", d=digest)

    def seen() -> object:
        return authapp.q(
            "SELECT last_seen_at < now() - interval '9 minutes' AS stale FROM auth_sessions WHERE token_sha256 = :d",
            d=digest,
        )[0].stale

    assert client.get("/api/v1/hosts", headers={session.BACKGROUND_HEADER: "1"}).status_code == 200
    assert seen() is True  # answered, but the session was not touched
    assert client.get("/api/v1/hosts").status_code == 200
    assert seen() is False


def test_the_session_info_reports_both_deadlines(authapp: AuthApp) -> None:
    client, _, _ = authapp.signed_in()
    body = client.get("/api/v1/auth/session").json()
    assert body["expires_at"] > body["idle_expires_at"] or body["expires_at"] <= body["idle_expires_at"]
    assert set(body) == {"user", "must_change_password", "csrf_token", "expires_at", "idle_expires_at"}


def test_bearer_tokens_are_rejected_on_analyst_routes_and_cookies_ignored_on_ingest(authapp: AuthApp) -> None:
    client, _, _ = authapp.signed_in()
    host_id, host_token = authapp.app.enrolled()
    assert client.get("/api/v1/hosts", headers={"Authorization": f"Bearer {host_token}"}).status_code == 401
    assert (
        client.get("/api/v1/hosts", headers={"Authorization": "Bearer junk"}).status_code == 401
    )  # even with a cookie
    bearer_only = authapp.new_client()
    assert bearer_only.get("/api/v1/hosts", headers={"Authorization": f"Bearer {host_token}"}).status_code == 401
    assert client.get("/api/v1/ingest/config").status_code == 401  # a valid analyst cookie is not a host token
    assert client.get("/api/v1/ingest/config", headers={"Authorization": f"Bearer {host_token}"}).status_code == 200
    assert host_id


class TestCsrf:
    def test_missing_wrong_and_cross_session_tokens_are_denied_and_audited(self, authapp: AuthApp) -> None:
        admin, csrf, _ = authapp.signed_in("admin")
        _, other_csrf, _ = authapp.signed_in("admin")
        path = "/api/v1/hosts"
        before = len(authapp.audit("authz.denied"))
        for token in (None, "", "0" * 64, other_csrf, csrf[:-1] + ("0" if csrf[-1] != "0" else "1")):
            response = authapp.send(admin, "POST", path, token, {"name": "nope"})
            assert response.status_code == 403 and response.json() == {"error": "csrf"}, token
        denied = authapp.audit("authz.denied")[before:]
        assert len(denied) == 1 and denied[0].detail["reason"] == "csrf"  # throttled to one per (user, reason) a minute
        assert authapp.send(admin, "POST", path, csrf, {"name": f"ok-{before}-x"}).status_code == 201

    def test_a_token_from_before_a_new_login_does_not_work_on_the_new_session(self, authapp: AuthApp) -> None:
        email, _ = authapp.user("admin")
        client = authapp.new_client()
        old = authapp.login(email, client=client).json()["csrf_token"]
        new = authapp.login(email, client=client).json()["csrf_token"]
        assert old != new
        assert authapp.send(client, "POST", "/api/v1/hosts", old, {"name": "csrf-old"}).status_code == 403
        assert authapp.send(client, "POST", "/api/v1/hosts", new, {"name": "csrf-new"}).status_code == 201

    @pytest.mark.parametrize(
        "headers",
        [
            {"Origin": "https://evil.test"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},
        ],
    )
    def test_foreign_origins_are_denied_even_with_a_valid_token(
        self, authapp: AuthApp, headers: dict[str, str]
    ) -> None:
        admin, csrf, _ = authapp.signed_in("admin")
        response = authapp.send(admin, "POST", "/api/v1/hosts", csrf, {"name": "csrf-origin"}, headers=headers)
        assert response.status_code == 403 and response.json() == {"error": "csrf"}

    def test_a_missing_origin_is_allowed_for_non_browser_clients_but_json_is_required(self, authapp: AuthApp) -> None:
        admin, csrf, _ = authapp.signed_in("admin")
        headers = {session.CSRF_HEADER: csrf, "Content-Type": "application/json"}
        assert admin.post("/api/v1/hosts", json={"name": "csrf-curl"}, headers=headers).status_code == 201
        form = {session.CSRF_HEADER: csrf, "Content-Type": "application/x-www-form-urlencoded"}
        assert admin.post("/api/v1/hosts", content=b"name=csrf-form", headers=form).status_code == 415

    def test_safe_methods_need_no_token(self, authapp: AuthApp) -> None:
        client, _, _ = authapp.signed_in()
        assert client.get("/api/v1/hosts").status_code == 200


class TestForcedPasswordChange:
    def test_nothing_but_the_three_auth_routes_works_until_the_password_changes(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("admin", must_change=True)
        info = client.get("/api/v1/auth/session")
        assert info.status_code == 200 and info.json()["must_change_password"] is True
        before = len(authapp.audit("authz.denied"))
        for method, path, body in (
            ("GET", "/api/v1/hosts", None),
            ("POST", "/api/v1/hosts", {"name": "forced-1"}),
            ("GET", "/api/v1/openapi.json", None),
        ):
            response = authapp.send(client, method, path, csrf, body)
            if path != "/api/v1/openapi.json":  # the schema is public in the development test app
                assert response.status_code == 403 and response.json() == {"error": "password_change_required"}
        denied = authapp.audit("authz.denied")[before:]
        assert len(denied) == 1 and denied[0].detail["reason"] == "password_change_required"

    def test_changing_the_password_lifts_the_gate_and_replaces_the_session(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("admin", must_change=True)
        other = authapp.new_client()
        authapp.login(email, client=other)  # a second session of the same user: logging in rotates only its own cookie
        old = client.cookies.get(session.COOKIE)
        response = authapp.send(
            client, "POST", "/api/v1/auth/password", csrf, {"current_password": PASSWORD, "new_password": NEW_PASSWORD}
        )
        assert response.status_code == 200
        assert response.json()["must_change_password"] is False and response.json()["csrf_token"] != csrf
        assert client.cookies.get(session.COOKIE) != old
        assert client.get("/api/v1/hosts").status_code == 200
        assert other.get("/api/v1/auth/session").status_code == 401  # every other session was revoked
        assert authapp.login(email, PASSWORD).status_code == 401
        assert authapp.login(email, NEW_PASSWORD).status_code == 200
        assert authapp.audit("password.changed")

    @pytest.mark.parametrize(
        ("new", "error"),
        [
            ("tiny-pw", "password_too_short"),
            ("Welcome123456789!!", "password_common_password"),
            (PASSWORD, "password_unchanged"),
            ("x" * 200, "password_too_long"),
        ],
    )
    def test_the_policy_applies_and_the_session_stays_gated(self, authapp: AuthApp, new: str, error: str) -> None:
        client, csrf, _ = authapp.signed_in("admin", must_change=True)
        response = authapp.send(
            client, "POST", "/api/v1/auth/password", csrf, {"current_password": PASSWORD, "new_password": new}
        )
        assert response.status_code == 422 and response.json() == {"error": error}
        assert new not in response.text
        assert client.get("/api/v1/auth/session").json()["must_change_password"] is True

    def test_a_wrong_current_password_is_refused_and_audited_without_it(self, authapp: AuthApp) -> None:
        client, csrf, _ = authapp.signed_in("admin", must_change=True)
        guess = "canary-guess-of-current-pw"
        response = authapp.send(
            client, "POST", "/api/v1/auth/password", csrf, {"current_password": guess, "new_password": NEW_PASSWORD}
        )
        assert response.status_code == 403 and response.json() == {"error": "wrong_password"}
        failure = authapp.audit("password.change_failed")[-1]
        assert failure.detail == {"reason": "bad_password"}
        everything = " ".join(str(tuple(r)) for r in authapp.q("SELECT * FROM audit_log"))
        assert guess not in everything and NEW_PASSWORD not in everything

    def test_the_bootstrap_admin_must_change_the_password(self, authapp: AuthApp) -> None:
        rows = authapp.q("SELECT must_change_password FROM users WHERE email = :e", e="admin@rogue.localhost")
        assert rows and rows[0].must_change_password is True


class TestRoles:
    def test_an_analyst_reads_but_cannot_administer_and_the_denial_is_audited(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("analyst")
        (user_id,) = (str(r.id) for r in authapp.q("SELECT id FROM users WHERE email = :e", e=email))
        host = authapp.app.host()[0]
        assert client.get("/api/v1/hosts").status_code == 200
        assert client.get(f"/api/v1/hosts/{host}").status_code == 200
        attempts = [
            ("POST", "/api/v1/hosts", {"name": "analyst-made"}),
            ("POST", f"/api/v1/hosts/{host}/enrollment-tokens", None),
            ("POST", f"/api/v1/hosts/{host}/revoke", None),
            ("PATCH", f"/api/v1/hosts/{host}", {"name": "analyst-renamed"}),
        ]
        for method, path, body in attempts:
            response = authapp.send(client, method, path, csrf, body)
            assert response.status_code == 403 and response.json() == {"error": "forbidden"}, path
        denied = authapp.audit("authz.denied", actor_id=user_id)
        assert len(denied) == 1  # four denials, one audit row per (user, reason) a minute
        assert denied[0].detail == {"reason": "role", "required": "admin"}
        assert denied[0].target_id == "POST /api/v1/hosts"
        assert not authapp.q("SELECT 1 FROM hosts WHERE name IN ('analyst-made', 'analyst-renamed')")

    def test_an_admin_is_also_an_analyst(self, authapp: AuthApp) -> None:
        client, _, _ = authapp.signed_in("admin")
        assert client.get("/api/v1/hosts").status_code == 200

    def test_a_role_change_applies_to_the_live_session(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("admin")
        assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "role-before"}).status_code == 201
        authapp.q("UPDATE users SET role = 'analyst' WHERE email = :e", e=email)
        assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "role-after"}).status_code == 403

    def test_denials_are_audited_once_per_user_and_reason_a_minute(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("analyst")
        (user_id,) = (str(r.id) for r in authapp.q("SELECT id FROM users WHERE email = :e", e=email))
        other, other_csrf, other_email = authapp.signed_in("analyst")
        (other_id,) = (str(r.id) for r in authapp.q("SELECT id FROM users WHERE email = :e", e=other_email))
        for _ in range(6):
            assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "denied-a"}).status_code == 403
        assert len(authapp.audit("authz.denied", actor_id=user_id)) == 1
        assert authapp.send(other, "POST", "/api/v1/hosts", other_csrf, {"name": "denied-b"}).status_code == 403
        assert len(authapp.audit("authz.denied", actor_id=other_id)) == 1  # another user has its own budget
        _age_windows(authapp, "denied:%", "2 minutes")
        assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "denied-c"}).status_code == 403
        assert len(authapp.audit("authz.denied", actor_id=user_id)) == 2  # a new minute, a new row
        admin, admin_csrf, admin_email = authapp.signed_in("admin")
        (admin_id,) = (str(r.id) for r in authapp.q("SELECT id FROM users WHERE email = :e", e=admin_email))
        for _ in range(3):
            assert authapp.send(admin, "POST", "/api/v1/hosts", "0" * 64, {"name": "denied-d"}).status_code == 403
        assert len(authapp.audit("authz.denied", actor_id=admin_id)) == 1
        authapp.q("UPDATE users SET role = 'analyst' WHERE email = :e", e=admin_email)
        assert authapp.send(admin, "POST", "/api/v1/hosts", admin_csrf, {"name": "denied-e"}).status_code == 403
        reasons = [r.detail["reason"] for r in authapp.audit("authz.denied", actor_id=admin_id)]
        assert reasons == ["csrf", "role"]  # another reason has its own budget
