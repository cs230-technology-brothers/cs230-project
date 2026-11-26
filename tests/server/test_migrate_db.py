"""The `migrate` bootstrap against a real Postgres: roles, Alembic, grants, first admin. Skipped without a test DB."""

import secrets
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from pydantic import SecretStr
from sqlalchemy import text

from rogue_server.db import make_engine
from rogue_server.migrate import run
from rogue_server.migrate.grants import API_TABLES
from rogue_server.migrate.roles import API, OWNER, ROLES, WORKER, RoleError, check_role
from rogue_server.migrate.schema import head_revision
from rogue_server.migrate.seed import BootstrapError

from .cluster import Cluster


def scalar(cluster: Cluster, query: str) -> object:
    with cluster.connect(OWNER) as conn:
        return conn.execute(query).fetchone()[0]  # ty: ignore[no-matching-overload]


def test_bootstrap_creates_three_unprivileged_roles(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        rows = conn.execute(
            "SELECT rolname, rolsuper, rolcreatedb, rolcreaterole, rolcanlogin, rolreplication, rolbypassrls"
            " FROM pg_roles WHERE rolname = ANY(%s)",
            (list(ROLES),),
        ).fetchall()
    assert sorted(r[0] for r in rows) == sorted(ROLES)
    assert all(not any(r[1:4]) and r[4] and not any(r[5:]) for r in rows)


def admin(cluster: Cluster) -> psycopg.Connection:
    url = cluster.admin.set(drivername="postgresql").render_as_string(hide_password=False)
    return psycopg.connect(url, autocommit=True)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("CREATEDB", "CREATEDB"),
        ("CREATEROLE", "CREATEROLE"),
        ("REPLICATION", "REPLICATION"),
        ("BYPASSRLS", "BYPASSRLS"),
        ("NOLOGIN", "missing LOGIN"),
    ],
)
def test_a_role_with_extra_attributes_stops_the_migration(migrated: Cluster, change: str, expected: str) -> None:
    undo = {"NOLOGIN": "LOGIN"}.get(change, "NO" + change)
    with admin(migrated) as conn:
        conn.execute(f"ALTER ROLE {WORKER} {change}")  # ty: ignore[no-matching-overload]
        try:
            with pytest.raises(RoleError, match=expected) as raised:
                run(migrated.settings())
            assert migrated.passwords[WORKER] not in str(raised.value)
        finally:
            conn.execute(f"ALTER ROLE {WORKER} {undo}")  # ty: ignore[no-matching-overload]
    run(migrated.settings())


def test_a_role_that_is_a_member_of_another_role_stops_the_migration(migrated: Cluster) -> None:
    with admin(migrated) as conn:
        conn.execute(f"GRANT pg_read_all_data TO {API}")
        try:
            with pytest.raises(RoleError, match="member of pg_read_all_data"):
                run(migrated.settings())
        finally:
            conn.execute(f"REVOKE pg_read_all_data FROM {API}")
    run(migrated.settings())


def test_an_existing_role_is_altered_with_only_a_password(migrated: Cluster) -> None:
    # A superuser attribute must never be touched on ALTER (managed Postgres refuses it), only checked.
    with admin(migrated) as conn:
        check_role(conn, OWNER)
        conn.execute(f"ALTER ROLE {WORKER} CONNECTION LIMIT 7")
        try:
            run(migrated.settings())
            assert conn.execute("SELECT rolconnlimit FROM pg_roles WHERE rolname = %s", (WORKER,)).fetchone() == (7,)
        finally:
            conn.execute(f"ALTER ROLE {WORKER} CONNECTION LIMIT -1")


def test_schema_is_at_head_and_owned_by_rogue_owner(migrated: Cluster) -> None:
    assert scalar(migrated, "SELECT version_num FROM alembic_version") == head_revision()
    assert scalar(migrated, "SELECT count(DISTINCT tableowner) FROM pg_tables WHERE schemaname = 'public'") == 1
    assert scalar(migrated, "SELECT DISTINCT tableowner FROM pg_tables WHERE schemaname = 'public'") == OWNER


def test_first_admin_is_created_once_with_a_hashed_password(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        rows = conn.execute("SELECT email, role, must_change_password, password_hash FROM users").fetchall()
    assert len(rows) == 1
    email, role, must_change, digest = rows[0]
    assert (email, role, must_change) == ("admin@rogue.localhost", "admin", True)
    assert digest.startswith("$argon2id$")
    assert scalar(migrated, "SELECT count(*) FROM audit_log WHERE action = 'user.bootstrap'") == 1


def test_running_migrate_again_is_idempotent(migrated: Cluster) -> None:
    before_head = scalar(migrated, "SELECT version_num FROM alembic_version")
    before_users = scalar(migrated, "SELECT count(*) FROM users")
    before_tables = scalar(migrated, "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
    run(migrated.settings(rogue_bootstrap_admin_email="someone-else@rogue.localhost"))
    run(migrated.settings())
    assert scalar(migrated, "SELECT version_num FROM alembic_version") == before_head
    assert scalar(migrated, "SELECT count(*) FROM users") == before_users == 1
    assert scalar(migrated, "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'") == before_tables
    assert scalar(migrated, "SELECT count(*) FROM audit_log WHERE action = 'user.bootstrap'") == 1


def test_a_rotated_password_applies_on_the_next_run(migrated: Cluster) -> None:
    old = migrated.passwords[WORKER]
    migrated.passwords[WORKER] = old + "rotated"
    try:
        run(migrated.settings())
        with migrated.connect(WORKER) as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)
        stale = migrated.role_url(WORKER, "postgresql").set(password=old)
        with pytest.raises(psycopg.OperationalError):
            psycopg.connect(stale.render_as_string(hide_password=False))
    finally:
        migrated.passwords[WORKER] = old
        run(migrated.settings())


def test_concurrent_runs_take_turns(migrated: Cluster) -> None:
    settings = migrated.settings()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(run, settings) for _ in range(3)]:
            future.result()
    assert scalar(migrated, "SELECT version_num FROM alembic_version") == head_revision()


def test_every_table_has_a_grant_decision(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        tables = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert tables == set(API_TABLES)


def test_a_new_table_is_closed_to_the_runtime_roles_and_blocks_the_grant_step(migrated: Cluster) -> None:
    owner = migrated.engine(OWNER)
    try:
        with owner.begin() as conn:
            conn.execute(text("CREATE TABLE unlisted_probe (id int)"))
        with migrated.connect(API) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT * FROM unlisted_probe")
        with pytest.raises(RuntimeError, match="unlisted_probe"):
            run(migrated.settings())
    finally:
        with owner.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS unlisted_probe"))
        owner.dispose()


def test_the_bootstrap_password_is_not_checked_once_users_exist(migrated: Cluster) -> None:
    run(migrated.settings(rogue_bootstrap_admin_password=SecretStr("")))


def test_an_empty_database_needs_a_valid_bootstrap_password(cluster: Cluster) -> None:
    fresh = f"rogue_test_{secrets.token_hex(4)}"
    server = cluster.admin.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(server, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{fresh}"')  # ty: ignore[no-matching-overload]
        try:
            other = Cluster(cluster.admin, fresh, cluster.passwords)
            with pytest.raises(BootstrapError) as raised:
                run(other.settings(rogue_bootstrap_admin_password=SecretStr("short")))
            assert raised.value.names == ["ROGUE_BOOTSTRAP_ADMIN_PASSWORD"]
            assert "short" not in str(raised.value)
        finally:
            conn.execute(f'DROP DATABASE IF EXISTS "{fresh}" WITH (FORCE)')  # ty: ignore[no-matching-overload]


def test_engine_helper_connects_as_the_role(migrated: Cluster) -> None:
    engine = make_engine(migrated.role_url(API).render_as_string(hide_password=False), "test", pool_size=1)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT current_user")).scalar() == API
    finally:
        engine.dispose()
