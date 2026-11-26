"""No log record carries a password, session cookie, CSRF token or token during the auth and host flows."""

import logging

import pytest

from rogue_server.api.auth import session

from .auth_util import NEW_PASSWORD, PASSWORD, AuthApp


def test_no_log_record_carries_a_credential(authapp: AuthApp, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    wrong, bad_new = "canary-wrong-password-1", "canary-sh"
    email, _ = authapp.user("admin", must_change=True)
    client = authapp.new_client()
    authapp.login(email, wrong, client=client)  # a failure
    authapp.login("ghost@lab.test", wrong, client=client)  # an unknown user
    login = authapp.login(email, client=client)
    cookie, csrf = client.cookies[session.COOKIE], login.json()["csrf_token"]
    authapp.send(
        client, "POST", "/api/v1/auth/password", csrf, {"current_password": wrong, "new_password": NEW_PASSWORD}
    )
    authapp.send(client, "POST", "/api/v1/auth/password", csrf, {"current_password": PASSWORD, "new_password": bad_new})
    changed = authapp.send(
        client, "POST", "/api/v1/auth/password", csrf, {"current_password": PASSWORD, "new_password": NEW_PASSWORD}
    )
    assert changed.status_code == 200
    cookie2, csrf2 = client.cookies[session.COOKIE], changed.json()["csrf_token"]

    created = authapp.send(client, "POST", "/api/v1/hosts", csrf2, {"name": "canary-host"}).json()
    host_id, enrollment = created["host_id"], created["enrollment_token"]
    again = authapp.send(client, "POST", f"/api/v1/hosts/{host_id}/enrollment-tokens", csrf2).json()["enrollment_token"]
    host_token = authapp.app.enroll(again).json()["host_token"]
    authapp.app.config(host_token)
    authapp.send(client, "PATCH", f"/api/v1/hosts/{host_id}", csrf2, {"name": "canary-host-2"})
    authapp.send(client, "POST", f"/api/v1/hosts/{host_id}/revoke", csrf2)
    authapp.send(client, "POST", "/api/v1/hosts", csrf, {"name": "denied"})  # a stale CSRF token
    authapp.send(client, "POST", "/api/v1/auth/logout", csrf2)

    assert caplog.records
    everything = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    secrets = [wrong, bad_new, PASSWORD, NEW_PASSWORD, cookie, cookie2, csrf, csrf2, enrollment, again, host_token]
    secrets += [t.partition(".")[2] for t in (enrollment, again, host_token)]
    for secret in secrets:
        assert secret not in everything
