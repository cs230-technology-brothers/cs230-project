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
from sqlalchemy.engine import make_url

from rogue_server.migrate import run

from .cluster import Cluster, new_passwords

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
