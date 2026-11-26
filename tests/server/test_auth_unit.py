"""Analyst auth without a database: cookie attributes, CSRF tokens, origins, the password policy, the route guard
enumeration, the docs gate and the 422 and size handling."""

import hashlib
from typing import Any

import pytest
from fastapi import Response
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine

from rogue_server.api.app import create_app
from rogue_server.api.auth import guard, passwords, session
from rogue_server.api.auth.routes import _clear_cookie, _set_cookie
from rogue_server.settings import Settings

KEY = SecretStr("k" * 40)
PUBLIC = "http://localhost:8080"


def settings(**overrides: Any) -> Settings:
    fields: dict[str, Any] = {
        "rogue_env": "development",
        "rogue_public_url": PUBLIC,
        "rogue_secret_key": KEY,
        "rogue_session_absolute_hours": 12,
        "rogue_session_idle_minutes": 120,
    }
    fields.update(overrides)
    return Settings.model_construct(**fields)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(settings(), create_engine("sqlite://")))


def test_session_cookie_attributes() -> None:
    response = Response()
    _set_cookie(response, "x" * 43, settings())
    header = response.headers["set-cookie"]
    assert header.startswith("__Host-rogue_session=" + "x" * 43)
    attributes = {part.strip().lower() for part in header.split(";")[1:]}
    assert {"secure", "httponly", "path=/", "samesite=strict", "max-age=43200"} <= attributes
    assert not any(a.startswith("domain") for a in attributes)


def test_clearing_the_cookie_keeps_the_host_prefix_attributes() -> None:
    response = Response()
    _clear_cookie(response)
    header = response.headers["set-cookie"].lower()
    assert header.startswith("__host-rogue_session=")
    assert "max-age=0" in header and "secure" in header and "path=/" in header


def test_csrf_token_is_bound_to_the_session_and_the_key() -> None:
    token = session.csrf_token(KEY, "session-a")
    assert session.csrf_valid(KEY, "session-a", token)
    assert not session.csrf_valid(KEY, "session-b", token)
    assert not session.csrf_valid(SecretStr("j" * 40), "session-a", token)
    assert not session.csrf_valid(KEY, "session-a", None)
    assert not session.csrf_valid(KEY, "session-a", "")
    assert session.csrf_token(KEY, "session-a") == token
    assert "session-a" not in token


def test_session_ids_are_stored_as_hashes() -> None:
    assert session.token_digest("abc") == hashlib.sha256(b"abc").digest()


@pytest.mark.parametrize(
    ("presented", "expected"),
    [
        ("http://localhost:8080", True),
        ("http://LOCALHOST:8080", True),
        ("https://localhost:8080", False),
        ("http://localhost", False),
        ("http://localhost:8081", False),
        ("http://localhost:8080.evil.test", False),
        ("http://evil.test", False),
        ("null", False),
        ("", False),
        ("not a url", False),
    ],
)
def test_origin_must_equal_the_public_origin(presented: str, expected: bool) -> None:
    assert session.same_origin(presented, PUBLIC) is expected


def test_default_ports_are_normalised() -> None:
    assert session.same_origin("https://rogue.example", "https://rogue.example:443")
    assert session.same_origin("https://rogue.example:443", "https://rogue.example")


@pytest.mark.parametrize(
    ("password", "reason"),
    [
        ("short1", "too_short"),
        ("x" * 129, "too_long"),
        ("aaaaaaaaaaaaaaaa", "too_repetitive"),
        ("abababababababab", "too_repetitive"),
        ("Password", "too_short"),
        ("PASSWORDPASSWORD", "common_password"),
        ("Welcome123456789!!", "common_password"),
        ("qwertyuiopasdf", "common_password"),
        ("1234567890123", "common_password"),
        ("correct horse battery staple", None),
        ("purple-giraffe-tuba-9", None),
    ],
)
def test_password_policy(password: str, reason: str | None) -> None:
    assert passwords.check_policy(password) == reason


def test_policy_rejects_the_email_and_the_current_password() -> None:
    assert passwords.check_policy("xx-alice.smith-xx-yy", email="alice.smith@lab.test") == "contains_email"
    assert passwords.check_policy("a long passphrase here", current="a long passphrase here") == "unchanged"
    assert passwords.check_policy("a long passphrase here", current="something else entirely") is None


def test_the_bundled_list_loads_and_is_lower_case() -> None:
    words = passwords.blocklist()
    assert "password" in words and "#" not in "".join(words)
    assert all(w == w.lower() and w == w.strip() for w in words)


def test_verifying_without_a_hash_is_false_but_still_hashes() -> None:
    assert passwords.verify_password(None, "anything") is False
    good = passwords.hash_password("a long passphrase here")
    assert good.startswith("$argon2id$")
    assert passwords.verify_password(good, "a long passphrase here") is True
    assert passwords.verify_password(good, "a long passphrase herf") is False
    assert passwords.verify_password("not-a-hash", "x") is False


# Bearer tokens, checked inside the handlers (ingest/auth.py); test_ingest_auth_db.py asserts each one gives 401.
INGEST_PATHS = {
    "/api/v1/ingest/enroll",
    "/api/v1/ingest/token/rotate",
    "/api/v1/ingest/config",
    "/api/v1/ingest/batches",
}


def api_routes(app: Any) -> list[tuple[str, set[str], Any]]:
    """(path, methods, dependant) of every route, including those of included routers (FastAPI wraps those)."""
    found = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            found.append((route.path, set(route.methods), route.dependant))
        elif hasattr(route, "effective_route_contexts"):
            found += [(c.path, set(c.methods), c.dependant) for c in route.effective_route_contexts()]
    return found


def test_the_route_enumeration_sees_the_included_routers(client: TestClient) -> None:
    paths = {path for path, _, _ in api_routes(client.app)}
    assert paths >= INGEST_PATHS and "/api/v1/auth/login" in paths and "/api/v1/hosts" in paths


def test_the_ingest_routes_are_exactly_the_four_that_are_tested_for_401(client: TestClient) -> None:
    assert {p for p, _, _ in api_routes(client.app) if p.startswith("/api/v1/ingest")} == INGEST_PATHS


def test_every_api_route_has_an_auth_dependency(client: TestClient) -> None:
    allowed = {guard.session_user, guard.analyst, guard.admin}

    def calls(dependant: Any) -> set:
        found = {dependant.call}
        for sub in dependant.dependencies:
            found |= calls(sub)
        return found

    unguarded = [
        (methods, path)
        for path, methods, dependant in api_routes(client.app)
        if path.startswith("/api/")
        and path not in INGEST_PATHS
        and path != "/api/v1/auth/login"
        and not (calls(dependant) & allowed)
    ]
    assert not unguarded


def test_the_schema_is_open_in_development_and_admin_only_elsewhere() -> None:
    with TestClient(create_app(settings(), create_engine("sqlite://"))) as dev:
        assert dev.get("/api/v1/openapi.json").status_code == 200
        assert dev.get("/api/v1/docs").status_code == 200
    with TestClient(create_app(settings(rogue_env="production"), create_engine("sqlite://"))) as prod:
        assert prod.get("/api/v1/openapi.json").status_code == 401
        assert prod.get("/api/v1/docs").status_code == 404


def test_a_rejected_body_is_not_echoed(client: TestClient) -> None:
    secret = "canary-pw-hunter2"
    headers = {"Content-Type": "application/json", "Origin": PUBLIC}
    for body in (
        {"email": 5, "password": secret},
        {"password": secret},
        {"email": "a@b.c", "password": secret, "x": 1},
    ):
        response = client.post("/api/v1/auth/login", json=body, headers=headers)
        assert response.status_code == 422
        assert response.json() == {"error": "invalid_request"}
        assert secret not in response.text


def test_the_analyst_api_caps_the_body(client: TestClient) -> None:
    response = client.post(
        "/api/v1/auth/login", content=b"x" * 70_000, headers={"Content-Type": "application/json", "Origin": PUBLIC}
    )
    assert response.status_code == 413
    assert response.json() == {"error": "too_large"}
    assert response.headers["cache-control"] == "no-store"
