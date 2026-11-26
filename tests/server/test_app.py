"""The api app without a database server: headers, error handling and the ops routes."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from rogue_server.api.app import SECURITY_HEADERS, create_app
from rogue_server.settings import Settings


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings.model_construct(rogue_env="development")
    # An empty SQLite database has no alembic_version table, so the app is up but not ready.
    app = create_app(settings, create_engine("sqlite://"))

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret command text")

    with TestClient(app, raise_server_exceptions=False) as test_client:  # enters the lifespan
        yield test_client


def test_healthz_is_ok(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_readyz_says_only_that_it_is_not_ready(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {"status": "not ready"}


def test_an_unhandled_error_is_a_500_with_the_security_headers_and_no_detail(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    response = client.get("/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    for name, value in SECURITY_HEADERS:
        assert response.headers[name.decode()] == value.decode()
    assert "x-request-id" in response.headers
    assert "secret command text" not in caplog.text


def test_the_permissions_policy_denies_features() -> None:
    policy = dict(SECURITY_HEADERS)[b"permissions-policy"].decode()
    for feature in ("camera", "microphone", "geolocation", "usb", "payment"):
        assert f"{feature}=()" in policy
