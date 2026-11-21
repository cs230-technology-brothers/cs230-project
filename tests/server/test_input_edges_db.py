"""Inputs Postgres or the datetime module cannot represent are refused with a 4xx, never a 500 (OWASP A03/A05)."""

import pytest

from .auth_util import AuthApp

NUL = "%00"
# No UTC representation: `astimezone` raises OverflowError.
OVERFLOW = "9999-12-31T23:59:59-14:00"


@pytest.mark.parametrize(
    "path",
    [
        f"/api/v1/alerts?q=a{NUL}b",
        f"/api/v1/hosts?after=a{NUL}b",
        f"/api/v1/audit?actor=a{NUL}b",
        f"/api/v1/audit?target_id=a{NUL}b",
    ],
)
def test_a_nul_in_a_filter_is_a_422(authapp: AuthApp, path: str) -> None:
    client, _, _ = authapp.signed_in("admin")
    assert client.get(path).status_code == 422


def test_a_suppression_expiry_with_no_utc_representation_is_a_422(authapp: AuthApp) -> None:
    client, token, _ = authapp.signed_in("admin")
    rule = {"name": "edge", "effect": "suppress", "reason": "lab test", "expires_at": OVERFLOW, "uid": 1000}
    response = authapp.send(client, "POST", "/api/v1/suppressions", token, rule)
    assert response.status_code == 422, response.text


def test_the_login_of_a_nul_email_is_refused_like_any_unknown_user(authapp: AuthApp) -> None:
    assert authapp.login("a\x00b@lab.test", "wrong password 12").status_code == 401
