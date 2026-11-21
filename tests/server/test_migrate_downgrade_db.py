"""Downgrades, on a scratch database (a downgrade must never touch the database the other tests share)."""

import json
import secrets
from collections.abc import Iterator

import psycopg
import pytest
from alembic import command
from sqlalchemy import text

from rogue_server.migrate import run
from rogue_server.migrate.roles import API, OWNER
from rogue_server.migrate.schema import _config

from .cluster import Cluster, seed_session


@pytest.fixture
def scratch(cluster: Cluster) -> Iterator[Cluster]:
    name = f"rogue_test_down_{secrets.token_hex(4)}"
    url = cluster.admin.set(drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(url, autocommit=True) as server:
        server.execute(f'CREATE DATABASE "{name}"')  # ty: ignore[no-matching-overload]
        try:
            fresh = Cluster(cluster.admin, name, cluster.passwords)
            run(fresh.settings())
            yield fresh
        finally:
            server.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')  # ty: ignore[no-matching-overload]


def downgrade(cluster: Cluster, revision: str) -> None:
    engine = cluster.engine(OWNER)
    try:
        with engine.begin() as conn:
            cfg = _config()
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, revision)
    finally:
        engine.dispose()


def test_the_0012_downgrade_deletes_assignee_events_and_leaves_a_validated_check(scratch: Cluster) -> None:
    api, owner = scratch.engine(API), scratch.engine(OWNER)
    session_pk, _ = seed_session(api, [("typed_line", "ls")])
    with owner.begin() as conn:
        alert = conn.execute(
            text(
                "INSERT INTO alerts (session_pk, status, severity, trigger, trigger_seq, snapshot)"
                " VALUES (:pk, 'new', 'high', 'rolling', 0, '{}') RETURNING id"
            ),
            {"pk": session_pk},
        ).scalar_one()
        for kind in ("opened", "assignee"):
            conn.execute(
                text("INSERT INTO alert_events (alert_id, kind, data) VALUES (:a, :k, CAST(:d AS jsonb))"),
                {"a": alert, "k": kind, "d": json.dumps({})},
            )
    downgrade(scratch, "0011")
    with owner.begin() as conn:
        kinds = conn.execute(text("SELECT kind FROM alert_events")).scalars().all()
        validated = conn.execute(
            text("SELECT convalidated FROM pg_constraint WHERE conname = 'alert_events_kind_check'")
        ).scalar_one()
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    assert (kinds, validated, version) == (["opened"], True, "0011")
    api.dispose()
    owner.dispose()


def test_the_0014_downgrade_restores_the_purge_by_reported_time_and_drops_the_column(scratch: Cluster) -> None:
    owner = scratch.engine(OWNER)
    downgrade(scratch, "0013")
    with owner.begin() as conn:
        columns = conn.execute(
            text("SELECT column_name FROM information_schema.columns WHERE table_name = 'sessions'")
        ).scalars()
        source = conn.execute(text("SELECT prosrc FROM pg_proc WHERE proname = 'purge_expired_events'")).scalar_one()
    assert "last_received_at" not in set(columns) and "last_received_at" not in source
    owner.dispose()
