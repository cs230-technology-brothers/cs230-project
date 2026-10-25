"""Fixtures for the DB-backed server tests.

They run against a throwaway Postgres whose superuser URL is in ROGUE_TEST_DATABASE_URL (`just server-test` starts one
on 127.0.0.1:55432) and skip cleanly when it is unset. Each session creates its own database, but the roles are
cluster-wide and the tests reset their passwords: never point this at a cluster that holds a real stack.
"""

import os
import secrets
from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.engine import make_url

from rogue_server.api.app import create_app
from rogue_server.migrate import run
from rogue_server.migrate.roles import API, OWNER
from rogue_server.scrubpool import ScrubPool

from .auth_util import AuthApp
from .cluster import Cluster, new_passwords
from .ingest_util import Ingest

TEST_URL_ENV = "ROGUE_TEST_DATABASE_URL"


@pytest.fixture(scope="session")
def cluster() -> Iterator[Cluster]:
    raw = os.environ.get(TEST_URL_ENV)
    if not raw:
        pytest.skip(f"{TEST_URL_ENV} is not set (a throwaway Postgres superuser URL; see `just server-test`)")
    admin = make_url(raw)
    database = f"rogue_test_{secrets.token_hex(4)}"
    server = psycopg.connect(admin.set(drivername="postgresql").render_as_string(hide_password=False), autocommit=True)
    server.execute(f'CREATE DATABASE "{database}"')  # ty: ignore[no-matching-overload]
    try:
        yield Cluster(admin, database, new_passwords())
    finally:
        server.execute(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')  # ty: ignore[no-matching-overload]
        server.close()


@pytest.fixture(scope="session")
def migrated(cluster: Cluster) -> Cluster:
    """The database after one `migrate` run, as the compose stack leaves it."""
    run(cluster.settings())
    return cluster


def _ingest(cluster: Cluster, pool: ScrubPool, base_url: str = "http://testserver") -> Iterator[Ingest]:
    settings = cluster.settings(
        rogue_name_hmac_key=SecretStr("n" * 40),
        rogue_secret_key=SecretStr("k" * 40),
        rogue_model_release="test-release",
    )
    api, owner = cluster.engine(API), cluster.engine(OWNER)
    with TestClient(create_app(settings, api, pool), base_url=base_url) as client:
        yield Ingest(client, api, owner, settings)
    api.dispose()
    owner.dispose()


@pytest.fixture(scope="module")
def ingest(migrated: Cluster) -> Iterator[Ingest]:
    yield from _ingest(migrated, ScrubPool(2))


@pytest.fixture(scope="module")
def auth(migrated: Cluster) -> Iterator[Ingest]:
    """The app over https, so the Secure session cookie travels in the test client."""
    yield from _ingest(migrated, ScrubPool(1), "https://testserver")


@pytest.fixture
def authapp(auth: Ingest) -> Iterator[AuthApp]:
    yield AuthApp(auth)
    auth.q("DELETE FROM users WHERE email LIKE '%@lab.test'")  # the migrate tests count users


@pytest.fixture
def ingest_tiny_budget(migrated: Cluster) -> Iterator[Ingest]:
    """A pool whose per-event budget no scrub can meet, to exercise the timeout path."""
    yield from _ingest(migrated, ScrubPool(1, event_budget_s=1e-9))


@pytest.fixture(autouse=True)
def _fresh_rate_limits(request: pytest.FixtureRequest) -> None:
    for name in ("ingest", "ingest_tiny_budget", "auth"):
        if name in request.fixturenames:
            request.getfixturevalue(name).q("DELETE FROM rate_limits")
