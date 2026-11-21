"""Fixtures for the DB-backed server tests.

They run against a throwaway Postgres whose superuser URL is in ROGUE_TEST_DATABASE_URL (`just server-test` starts one
on 127.0.0.1:55432) and skip cleanly when it is unset. Each session creates its own database, but the roles are
cluster-wide and the tests reset their passwords: never point this at a cluster that holds a real stack.
"""

import os
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.engine import make_url

from rogue_server.api.app import create_app
from rogue_server.api.overview import store as overview_store
from rogue_server.migrate import run
from rogue_server.migrate.roles import API, OWNER
from rogue_server.scrubpool import ScrubPool

from .auth_util import AuthApp
from .cluster import Cluster, new_passwords
from .ingest_util import Ingest
from .read_util import Seed, World, build

TEST_URL_ENV = "ROGUE_TEST_DATABASE_URL"


@pytest.fixture(autouse=True)
def _no_overview_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The tests change the data between requests; the cache tests turn it back on."""
    monkeypatch.setattr(overview_store, "CACHE_SECONDS", 0.0)
    overview_store._cache.clear()
    yield
    overview_store._cache.clear()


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


def _ingest(
    cluster: Cluster, pool: ScrubPool, base_url: str = "http://testserver", **overrides: Any
) -> Iterator[Ingest]:
    settings = cluster.settings(
        rogue_name_hmac_key=SecretStr("n" * 40),
        rogue_secret_key=SecretStr("k" * 40),
        rogue_model_release="test-release",
        **overrides,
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
def world(authapp: AuthApp) -> Iterator[World]:
    """Sessions, scores and alerts under a freshly activated release; `active_release` is put back afterwards (the
    worker tests share this database)."""
    saved = authapp.q("SELECT id, tag, runtime, calibration_hash FROM active_release")
    yield build(Seed(authapp))
    authapp.q("DELETE FROM active_release")
    for row in saved:
        authapp.q(
            "INSERT INTO active_release (id, tag, runtime, calibration_hash) VALUES (:i, :t, :r, :c)",
            i=row.id,
            t=row.tag,
            r=row.runtime,
            c=row.calibration_hash,
        )
    authapp.q("DELETE FROM worker_heartbeats WHERE worker_id LIKE 'read-test-%'")


@pytest.fixture
def authapp_week(migrated: Cluster) -> Iterator[AuthApp]:
    """Like `authapp`, with ROGUE_DEVICE_COOKIE_DAYS=7."""
    for ingest in _ingest(migrated, ScrubPool(1), "https://testserver", rogue_device_cookie_days=7):
        ingest.q("DELETE FROM rate_limits")
        yield AuthApp(ingest)
        ingest.q("DELETE FROM users WHERE email LIKE '%@lab.test'")


@pytest.fixture
def authapp_mail(migrated: Cluster) -> Iterator[AuthApp]:
    """Like `authapp`, with the SMTP settings of a configured mail server."""
    overrides = {
        "rogue_smtp_host": "mail.lab.test",
        "rogue_smtp_security": "starttls",
        "rogue_smtp_from": "rogue@lab.test",
    }
    for ingest in _ingest(migrated, ScrubPool(1), "https://testserver", **overrides):
        ingest.q("DELETE FROM rate_limits")
        yield AuthApp(ingest)
        ingest.q("DELETE FROM users WHERE email LIKE '%@lab.test'")


@pytest.fixture
def authapp_sensor(migrated: Cluster, tmp_path: Path) -> Iterator[tuple[AuthApp, Path]]:
    """Like `authapp`, with ROGUE_SENSOR_SERVER_URL set and ROGUE_SENSOR_DIST_DIR an empty temp directory."""
    overrides = {"rogue_sensor_server_url": "http://proxy:8080", "rogue_sensor_dist_dir": str(tmp_path)}
    for ingest in _ingest(migrated, ScrubPool(1), "https://testserver", **overrides):
        ingest.q("DELETE FROM rate_limits")
        yield AuthApp(ingest), tmp_path
        ingest.q("DELETE FROM users WHERE email LIKE '%@lab.test'")


@pytest.fixture
def ingest_tiny_budget(migrated: Cluster) -> Iterator[Ingest]:
    """A pool whose per-event budget no scrub can meet, to exercise the timeout path."""
    yield from _ingest(migrated, ScrubPool(1, event_budget_s=1e-9))


SLOW_SCRUB = f"{__package__}.slow_scrub:scrub"


@pytest.fixture
def ingest_slow(migrated: Cluster) -> Iterator[Ingest]:
    """A pool whose workers sleep on `SLEEP` texts and loop on `HANG` ones; per-host cap 2, in-flight cap 5."""
    pool = ScrubPool(2, queue=2, per_host=2, wait_s=0.2, event_budget_s=1.0, batch_budget_s=1.5, target=SLOW_SCRUB)
    yield from _ingest(migrated, pool, rogue_ingest_max_inflight_per_host=5)


@pytest.fixture
def ingest_capped(migrated: Cluster) -> Iterator[Ingest]:
    """The default in-flight cap (2) over a pool of 2 slow workers with 2 queue places."""
    pool = ScrubPool(2, queue=2, per_host=2, wait_s=5.0, event_budget_s=3.0, batch_budget_s=10.0, target=SLOW_SCRUB)
    yield from _ingest(migrated, pool)


@pytest.fixture(autouse=True)
def _fresh_rate_limits(request: pytest.FixtureRequest) -> None:
    for name in ("ingest", "ingest_tiny_budget", "ingest_slow", "ingest_capped", "auth"):
        if name in request.fixturenames:
            request.getfixturevalue(name).q("DELETE FROM rate_limits")
