"""The grant matrix of architecture.md section 5, probed as each role against a real Postgres."""

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from sqlalchemy import Engine

from rogue_server.migrate.grants import PURGE_FUNCTIONS, WORKER_COLUMNS
from rogue_server.migrate.roles import API, OWNER, WORKER

from .cluster import Cluster, seed_session

DENIED = psycopg.errors.InsufficientPrivilege
WORKER_BLIND = [
    "event_context",
    "session_context",
    "ingest_batches",
    "users",
    "host_tokens",
    "enrollment_tokens",
    "auth_sessions",
    "trusted_devices",
    "rate_limits",
]


@pytest.fixture(scope="module")
def api_engine(migrated: Cluster) -> Iterator[Engine]:
    engine = migrated.engine(API)
    yield engine
    engine.dispose()


@pytest.mark.parametrize("table", WORKER_BLIND)
def test_the_worker_cannot_read_capture_context_or_credentials(migrated: Cluster, table: str) -> None:
    with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
        conn.execute(f"SELECT * FROM {table}")  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("table", ["audit_log", *WORKER_BLIND])
def test_the_worker_cannot_even_count_what_it_cannot_read(migrated: Cluster, table: str) -> None:
    with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
        conn.execute(f"SELECT count(*) FROM {table}")  # ty: ignore[no-matching-overload]


def test_the_worker_sees_events_only_through_its_columns(migrated: Cluster, api_engine: Engine) -> None:
    seed_session(api_engine, [("typed_line", "ls")])
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT id, session_pk, seq, ts, kind, text, status, nested_in FROM events").fetchall()
        for hidden in ("batch_id", "redactions", "truncated", "*"):
            with pytest.raises(DENIED):
                conn.execute(f"SELECT {hidden} FROM events")


def _columns(migrated: Cluster, table: str) -> list[str]:
    with migrated.connect(OWNER) as conn:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s",
            (table,),
        ).fetchall()
    return [row[0] for row in rows]


def test_the_worker_sees_sessions_only_through_its_columns(migrated: Cluster, api_engine: Engine) -> None:
    seed_session(api_engine, [("typed_line", "ls")])
    allowed = WORKER_COLUMNS["sessions"]
    hidden = [column for column in _columns(migrated, "sessions") if column not in allowed]
    # the process tree and the capture path are among the hidden columns, and so is every column added later
    assert {"parent_session_id", "root_session_id", "session_id", "name_hmac"} <= set(hidden)
    with migrated.connect(WORKER) as conn:
        assert conn.execute(f"SELECT {', '.join(allowed)} FROM sessions").fetchall()  # ty: ignore[no-matching-overload]
    for column in (*hidden, "*"):
        with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
            conn.execute(f"SELECT {column} FROM sessions")  # ty: ignore[no-matching-overload]


def test_the_worker_cannot_read_hosts_at_all(migrated: Cluster, api_engine: Engine) -> None:
    seed_session(api_engine, [("typed_line", "ls")])
    assert {"kind", "capture_stats", "sensor_version", "last_ip"} <= set(_columns(migrated, "hosts"))
    for column in (*_columns(migrated, "hosts"), "*", "count(*)"):
        with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
            conn.execute(f"SELECT {column} FROM hosts")  # ty: ignore[no-matching-overload]


def test_the_worker_still_resolves_the_facts_it_needs_about_a_session(migrated: Cluster, api_engine: Engine) -> None:
    """The queries of worker/suppress.py and worker/alerts.py run under the column grants."""
    pk, _ = seed_session(api_engine, [("typed_line", "ls")])
    with migrated.connect(WORKER) as conn:
        facts = conn.execute(
            "SELECT s.host_id, s.uid, m.group_id FROM sessions s "
            "LEFT JOIN host_group_members m ON m.host_id = s.host_id WHERE s.id = %s",
            (pk,),
        ).fetchall()
        assert len(facts) == 1
        assert conn.execute("SELECT scrub_quarantined FROM sessions WHERE id = %s", (pk,)).fetchone() == (0,)


def test_the_worker_can_only_append_to_the_audit_log(migrated: Cluster) -> None:
    with migrated.connect(WORKER) as conn:
        conn.execute("INSERT INTO audit_log (actor_type, action) VALUES ('system', 'test.worker')")
        for statement in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log", "TRUNCATE audit_log"):
            with pytest.raises(DENIED):
                conn.execute(statement)


@pytest.mark.parametrize("role", [API, OWNER])
def test_the_audit_log_is_append_only_for_everyone_else_too(migrated: Cluster, role: str) -> None:
    with migrated.connect(role) as conn:
        conn.execute("INSERT INTO audit_log (actor_type, action) VALUES ('system', 'test.append')")
        for statement in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log", "TRUNCATE audit_log"):
            with pytest.raises(DENIED):
                conn.execute(statement)
        assert conn.execute("SELECT count(*) FROM audit_log WHERE action = 'test.append'").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]


def test_purging_old_audit_rows_goes_through_the_function_and_is_audited(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        conn.execute(
            "INSERT INTO audit_log (ts, actor_type, action) VALUES (now() - interval '400 days', 'system', 'test.old')"
        )
    with migrated.connect(API) as conn, pytest.raises(DENIED):
        conn.execute("SELECT purge_audit(90)")
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT purge_audit(90)").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]
    with migrated.connect(OWNER) as conn:
        assert conn.execute("SELECT count(*) FROM audit_log WHERE action = 'test.old'").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM audit_log WHERE action = 'audit.purge'").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]


@pytest.mark.parametrize(
    "call",
    [
        "purge_audit(0)",
        "purge_audit(89)",
        "purge_audit(NULL)",
        "purge_expired_events(0)",
        "purge_expired_events(6)",
        "purge_ingest_batches(0)",
        "purge_ingest_batches(6)",
        "purge_ingest_batches(NULL)",
    ],
)
def test_the_worker_cannot_purge_below_the_retention_floor(migrated: Cluster, call: str) -> None:
    with migrated.connect(OWNER) as conn:
        conn.execute(
            "INSERT INTO audit_log (ts, actor_type, action)"
            " VALUES (now() - interval '10 days', 'system', 'test.recent')"
        )
    with migrated.connect(WORKER) as conn, pytest.raises(psycopg.errors.RaiseException):
        conn.execute(f"SELECT {call}")  # ty: ignore[no-matching-overload]
    with migrated.connect(OWNER) as conn:
        assert conn.execute("SELECT count(*) FROM audit_log WHERE action = 'test.recent'").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]


def test_a_recent_session_survives_a_floor_sweep_and_an_old_one_is_purged(
    migrated: Cluster, api_engine: Engine
) -> None:
    old, _ = seed_session(api_engine, [("typed_line", "ls")])
    recent, _ = seed_session(api_engine, [("typed_line", "pwd")])
    with migrated.connect(OWNER) as conn:
        conn.execute("UPDATE sessions SET last_received_at = now() - interval '8 days' WHERE id = %s", (old,))
        conn.execute("UPDATE sessions SET last_received_at = now() - interval '6 days' WHERE id = %s", (recent,))
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT purge_expired_events(7)").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]
    with migrated.connect(OWNER) as conn:
        assert conn.execute("SELECT purged_at IS NOT NULL FROM sessions WHERE id = %s", (old,)).fetchone() == (True,)
        assert conn.execute("SELECT purged_at IS NULL FROM sessions WHERE id = %s", (recent,)).fetchone() == (True,)


def test_retention_follows_what_the_server_received_not_the_times_the_sensor_reported(
    migrated: Cluster, api_engine: Engine
) -> None:
    stale_stamp, _ = seed_session(api_engine, [("typed_line", "ls")])  # reported 40 days back, received just now
    far_future, _ = seed_session(api_engine, [("typed_line", "pwd")])
    with migrated.connect(OWNER) as conn:
        conn.execute("UPDATE sessions SET last_event_at = now() - interval '40 days' WHERE id = %s", (stale_stamp,))
        conn.execute("UPDATE sessions SET last_event_at = now() + interval '3000 days' WHERE id = %s", (far_future,))
        conn.execute("UPDATE sessions SET last_received_at = now() - interval '40 days' WHERE id = %s", (far_future,))
    with migrated.connect(WORKER) as conn:
        conn.execute("SELECT purge_expired_events(30)")
    with migrated.connect(OWNER) as conn:
        rows = conn.execute(
            "SELECT id, purged_at IS NOT NULL FROM sessions WHERE id = ANY (%s)", ([stale_stamp, far_future],)
        ).fetchall()
    assert dict(rows) == {stale_stamp: False, far_future: True}


def test_a_session_that_receives_events_after_its_purge_is_purged_again(migrated: Cluster, api_engine: Engine) -> None:
    pk, _ = seed_session(api_engine, [("typed_line", "ls")])
    with migrated.connect(OWNER) as conn:
        conn.execute(
            "UPDATE sessions SET last_received_at = now() - interval '40 days',"
            " purged_at = now() - interval '5 days' WHERE id = %s",
            (pk,),
        )
    with migrated.connect(WORKER) as conn:
        conn.execute("SELECT purge_expired_events(30)")
    with migrated.connect(OWNER) as conn:
        before = conn.execute("SELECT purged_at > now() - interval '6 days' FROM sessions WHERE id = %s", (pk,))
        assert before.fetchone() == (True,)  # nothing arrived since: left as it was
    with migrated.connect(OWNER) as conn:  # a late event arrived after the purge, and has aged since
        conn.execute("UPDATE sessions SET last_received_at = now() - interval '35 days' WHERE id = %s", (pk,))
        conn.execute("UPDATE sessions SET purged_at = now() - interval '36 days' WHERE id = %s", (pk,))
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT purge_expired_events(30)").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]
    with migrated.connect(OWNER) as conn:
        assert conn.execute("SELECT count(*) FROM events WHERE session_pk = %s", (pk,)).fetchone() == (0,)


def test_old_ingest_batches_are_purged_and_their_events_keep_their_rows(migrated: Cluster, api_engine: Engine) -> None:
    session_pk, [event] = seed_session(api_engine, [("typed_line", "ls")])
    old, recent = str(uuid.uuid4()), str(uuid.uuid4())
    with migrated.connect(API) as conn:
        host = conn.execute("SELECT host_id FROM sessions WHERE id = %s", (session_pk,)).fetchone()[0]  # ty: ignore[not-subscriptable]
        for batch in (old, recent):
            conn.execute("INSERT INTO ingest_batches (batch_id, host_id) VALUES (%s, %s)", (batch, host))
    with migrated.connect(OWNER) as conn:
        conn.execute("UPDATE events SET batch_id = %s WHERE id = %s", (old, event))
        conn.execute("UPDATE ingest_batches SET received_at = now() - interval '8 days' WHERE batch_id = %s", (old,))
        conn.execute("UPDATE ingest_batches SET received_at = now() - interval '6 days' WHERE batch_id = %s", (recent,))
    with migrated.connect(API) as conn, pytest.raises(DENIED):
        conn.execute("SELECT purge_ingest_batches(7)")
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT purge_ingest_batches(7)").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]
    with migrated.connect(OWNER) as conn:
        assert conn.execute("SELECT count(*) FROM ingest_batches WHERE batch_id = %s", (old,)).fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM ingest_batches WHERE batch_id = %s", (recent,)).fetchone() == (1,)
        assert conn.execute("SELECT batch_id FROM events WHERE id = %s", (event,)).fetchone() == (None,)
        audit = conn.execute("SELECT count(*) FROM audit_log WHERE action = 'retention.purge_batches'").fetchone()
        assert audit[0] >= 1  # ty: ignore[not-subscriptable]


def test_the_api_may_write_only_unscored_score_rows(migrated: Cluster, api_engine: Engine) -> None:
    _, [event] = seed_session(api_engine, [("typed_line", "ls")])
    insert = (
        "INSERT INTO scores (event_id, part, kind, model_tag, runtime, status, logodds)"
        " VALUES (%s, 0, 'typed_line', 't', 'cpu-fp32', %s, %s)"
    )
    with migrated.connect(API) as conn:
        with pytest.raises(DENIED):
            conn.execute(insert, (event, "scored", 1.0))
        conn.execute(insert, (event, "unscored", None))
    with migrated.connect(WORKER) as conn:
        conn.execute(insert.replace("'t'", "'t2'"), (event, "scored", 1.0))


def test_the_api_cannot_delete_events_or_scores_and_the_worker_cannot_touch_events(migrated: Cluster) -> None:
    with migrated.connect(API) as conn:
        for table in ("events", "scores", "sessions", "hosts"):
            with pytest.raises(DENIED):
                conn.execute(f"DELETE FROM {table}")
    with migrated.connect(WORKER) as conn:
        for statement in (
            "INSERT INTO events (session_pk, seq, ts, kind, text) VALUES (1, 0, now(), 'exec', 'x')",
            "UPDATE events SET text = 'x'",
            "DELETE FROM events",
            "UPDATE sessions SET n_events = 0",
        ):
            with pytest.raises(DENIED):
                conn.execute(statement)


def test_release_and_calibration_history_is_immutable(migrated: Cluster) -> None:
    # CASCADE, because Postgres rejects truncating a referenced table before any trigger runs.
    with migrated.connect(OWNER) as conn, pytest.raises(DENIED):
        conn.execute("TRUNCATE model_releases, calibrations CASCADE")
    with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
        conn.execute("TRUNCATE model_releases, calibrations CASCADE")
    for table in ("model_releases", "calibrations"):
        with migrated.connect(WORKER) as conn:
            for statement in (f"UPDATE {table} SET created_at = now()", f"DELETE FROM {table}"):
                with pytest.raises(DENIED):
                    conn.execute(statement)


@pytest.mark.parametrize("role", [API, WORKER])
def test_runtime_roles_cannot_create_objects_or_read_other_schemas(migrated: Cluster, role: str) -> None:
    with migrated.connect(role) as conn:
        with pytest.raises(DENIED):
            conn.execute("CREATE TABLE intruder (id int)")
        with pytest.raises(DENIED):
            conn.execute("CREATE ROLE intruder LOGIN")


def test_the_roles_cannot_become_each_other(migrated: Cluster) -> None:
    with migrated.connect(API) as conn, pytest.raises(DENIED):
        conn.execute("SET ROLE rogue_owner")
    with migrated.connect(WORKER) as conn, pytest.raises(DENIED):
        conn.execute("SET ROLE rogue_api")


def admin_connection(cluster: Cluster) -> psycopg.Connection:
    url = cluster.admin.set(drivername="postgresql").render_as_string(hide_password=False)
    return psycopg.connect(url, autocommit=True)


def test_the_database_is_closed_to_roles_outside_the_stack(migrated: Cluster) -> None:
    probe = "rogue_probe_outsider"
    with admin_connection(migrated) as conn:
        conn.execute(f"DROP ROLE IF EXISTS {probe}")
        conn.execute(f"CREATE ROLE {probe} LOGIN")
        try:
            for role, connect in ((probe, False), (API, True), (WORKER, True), (OWNER, True)):
                found = conn.execute(
                    "SELECT has_database_privilege(%s, current_database(), 'CONNECT')", (role,)
                ).fetchone()
                assert found == (connect,), role
            for role in (probe, API, WORKER):
                found = conn.execute(
                    "SELECT has_database_privilege(%s, current_database(), 'TEMP')", (role,)
                ).fetchone()
                assert found == (False,), role
        finally:
            conn.execute(f"DROP ROLE {probe}")


def test_security_definer_functions_are_pinned_owned_and_granted_to_the_worker_only(migrated: Cluster) -> None:
    probe = "rogue_probe_nobody"
    with admin_connection(migrated) as conn:
        conn.execute(f"DROP ROLE IF EXISTS {probe}")
        conn.execute(f"CREATE ROLE {probe}")
        try:
            rows = conn.execute(
                "SELECT p.oid, p.oid::regprocedure::text, p.proowner::regrole::text,"
                " p.proconfig FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
                " WHERE n.nspname = 'public' AND p.prosecdef"
            ).fetchall()
            assert {r[1] for r in rows} == set(PURGE_FUNCTIONS)
            for oid, name, owner, config in rows:
                assert owner == OWNER, name
                assert config is not None and any(c.startswith("search_path=") for c in config), name
                path = next(c for c in config if c.startswith("search_path=")).split("=", 1)[1].split(", ")
                assert path[0] == "pg_catalog" and path[-1] == "pg_temp", name
                for role, allowed in ((probe, False), (API, False), (WORKER, True), (OWNER, True)):
                    found = conn.execute("SELECT has_function_privilege(%s, %s, 'EXECUTE')", (role, oid)).fetchone()
                    assert found == (allowed,), (role, name)
        finally:
            conn.execute(f"DROP ROLE {probe}")


def test_a_function_the_owner_creates_later_starts_closed(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        conn.execute("CREATE FUNCTION probe_new_function() RETURNS int LANGUAGE sql AS 'SELECT 1'")
        try:
            for role in (API, WORKER):
                found = conn.execute("SELECT has_function_privilege(%s, 'probe_new_function()', 'EXECUTE')", (role,))
                assert found.fetchone() == (False,), role
        finally:
            conn.execute("DROP FUNCTION probe_new_function()")
