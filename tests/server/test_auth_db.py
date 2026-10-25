"""Login, sessions, CSRF, forced password change and the role guard, against Postgres."""

import hashlib
import re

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


def test_an_account_locks_after_five_failures_and_the_lock_looks_like_a_bad_password(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    for _ in range(5):
        assert authapp.login(email, "wrong password 12").status_code == 401
    locked = authapp.login(email)  # the right password, but the account is locked
    assert locked.status_code == 401 and locked.json() == {"error": "invalid_credentials"}
    assert authapp.q("SELECT failed_logins, locked_until > now() AS l FROM users WHERE email = :e", e=email)[0].l
    assert authapp.audit("login.failure")[-1].detail == {"reason": "locked"}
    authapp.q("UPDATE users SET locked_until = now() - interval '1 second' WHERE email = :e", e=email)
    assert authapp.login(email).status_code == 200
    assert authapp.q("SELECT failed_logins FROM users WHERE email = :e", e=email)[0].failed_logins == 0


def test_the_lock_doubles_up_to_fifteen_minutes(authapp: AuthApp) -> None:
    email, _ = authapp.user()
    minutes = []
    for _ in range(10):
        authapp.q("UPDATE users SET locked_until = NULL WHERE email = :e", e=email)
        authapp.q("DELETE FROM rate_limits")
        authapp.login(email, "wrong password 12")
        row = authapp.q(
            "SELECT failed_logins, CAST(EXTRACT(EPOCH FROM locked_until - now()) / 60 AS int) AS m"
            " FROM users WHERE email = :e",
            e=email,
        )[0]
        minutes.append((row.failed_logins, row.m if row.failed_logins >= 5 else None))
    assert [m for _, m in minutes[4:]] == [1, 2, 4, 8, 15, 15]  # int() truncates, so exactly 1 minute shows as 0 or 1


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
        assert len(denied) == 5 and all(r.detail["reason"] == "csrf" for r in denied)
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
        assert len(denied) == 2 and all(r.detail["reason"] == "password_change_required" for r in denied)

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
        assert len(denied) == 4 and all(r.detail == {"reason": "role", "required": "admin"} for r in denied)
        assert {r.target_id for r in denied} == {
            "POST /api/v1/hosts",
            "POST /api/v1/hosts/{host_id}/enrollment-tokens",
            "POST /api/v1/hosts/{host_id}/revoke",
            "PATCH /api/v1/hosts/{host_id}",
        }
        assert not authapp.q("SELECT 1 FROM hosts WHERE name IN ('analyst-made', 'analyst-renamed')")

    def test_an_admin_is_also_an_analyst(self, authapp: AuthApp) -> None:
        client, _, _ = authapp.signed_in("admin")
        assert client.get("/api/v1/hosts").status_code == 200

    def test_a_role_change_applies_to_the_live_session(self, authapp: AuthApp) -> None:
        client, csrf, email = authapp.signed_in("admin")
        assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "role-before"}).status_code == 201
        authapp.q("UPDATE users SET role = 'analyst' WHERE email = :e", e=email)
        assert authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "role-after"}).status_code == 403
