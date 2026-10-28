"""Detection policies against a real Postgres: the schema of migration 0008, the seed and the grants."""

import json
from typing import LiteralString

import psycopg
import pytest
from sqlalchemy import text

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server import policy, policy_store
from rogue_server.calibration import load_calibration
from rogue_server.migrate import run, seed
from rogue_server.migrate.roles import API, OWNER, WORKER

from .cluster import Cluster

DENIED = psycopg.errors.InsufficientPrivilege
CAL = load_calibration(DEFAULT_RELEASE) or {}


def reset(cluster: Cluster) -> None:
    """No active policy; the immutable versions stay."""
    with cluster.connect(OWNER) as conn:
        conn.execute("DELETE FROM active_policy")


def seeded(cluster: Cluster) -> policy_store.Stored:
    engine = cluster.engine(OWNER)
    try:
        with engine.begin() as conn:
            assert seed.seed_balanced_policy(conn, cluster.settings(rogue_model_release=DEFAULT_RELEASE))
            active = policy_store.load_active(conn)
        assert active is not None
        return active
    finally:
        engine.dispose()


def test_balanced_is_seeded_as_the_active_policy_once(migrated: Cluster) -> None:
    reset(migrated)
    first = seeded(migrated)
    assert (first.kind, first.preset, first.values) == ("preset", "balanced", policy.balanced_values(CAL))
    assert first.base_calibration_hash == CAL["calibration_hash"]
    assert policy_store.intact(first)
    engine = migrated.engine(OWNER)
    try:
        with engine.begin() as conn:  # a restart keeps the active policy
            assert not seed.seed_balanced_policy(conn, migrated.settings(rogue_model_release=DEFAULT_RELEASE))
            assert policy_store.load_active(conn) == first
            audited = conn.execute(
                text("SELECT detail FROM audit_log WHERE action = 'policy.seeded' AND target_id = :id"),
                {"id": str(first.id)},
            ).scalar_one()
        assert audited["policy_hash"] == first.policy_hash
    finally:
        engine.dispose()


def test_nothing_is_seeded_without_a_pinned_release(migrated: Cluster) -> None:
    reset(migrated)
    engine = migrated.engine(OWNER)
    try:
        with engine.begin() as conn:
            assert not seed.seed_balanced_policy(conn, migrated.settings(rogue_model_release=""))
            assert policy_store.load_active(conn) is None
    finally:
        engine.dispose()


def test_running_migrate_twice_keeps_what_the_admin_activated(migrated: Cluster) -> None:
    reset(migrated)
    run(migrated.settings(rogue_model_release=DEFAULT_RELEASE))
    engine = migrated.engine(OWNER)
    try:
        with engine.begin() as conn:
            before = policy_store.load_active(conn)
            assert before is not None
            conservative = policy_store.insert_version(
                conn,
                kind="preset",
                preset="conservative",
                values={**policy.balanced_values(CAL), "k": 20},
                base_calibration_hash=CAL["calibration_hash"],
                note="test",
                created_by=None,
            )
            policy_store.activate(conn, conservative.id, None)
    finally:
        engine.dispose()
    run(migrated.settings(rogue_model_release=DEFAULT_RELEASE))
    engine = migrated.engine(OWNER)
    try:
        with engine.begin() as conn:
            after = policy_store.load_active(conn)
        assert after is not None and after.id == conservative.id and after.version == before.version + 1
    finally:
        engine.dispose()


def test_versions_are_numbered_in_order_and_immutable(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        versions = [
            r[0]
            for r in conn.execute("SELECT version FROM policies WHERE group_id IS NULL AND note <> 'old' ORDER BY id")
        ]  # 'old' rows are other tests' fixtures
    assert versions == sorted(versions) and len(set(versions)) == len(versions)
    for role in (OWNER, API, WORKER):
        with migrated.connect(role) as conn:
            for statement in ("UPDATE policies SET note = 'x'", "DELETE FROM policies", "TRUNCATE policies CASCADE"):
                with pytest.raises(psycopg.errors.Error):
                    conn.execute(statement)


def test_the_worker_reads_policies_and_never_writes_them(migrated: Cluster) -> None:
    reset(migrated)
    seeded(migrated)
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT count(*) FROM policies").fetchone()[0] >= 1  # ty: ignore[not-subscriptable]
        assert conn.execute("SELECT policy_id FROM active_policy").fetchone() is not None
        for statement in (
            (
                'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
                " VALUES (99, 'preset', 'balanced', '{}', 'x', repeat('0', 64), 'x')"
            ),
            "UPDATE active_policy SET policy_id = policy_id",
            "DELETE FROM active_policy",
        ):
            with pytest.raises(DENIED):
                conn.execute(statement)


def test_the_api_cannot_edit_or_delete_a_version_but_can_move_the_pointer(migrated: Cluster) -> None:
    with migrated.connect(API) as conn:
        with pytest.raises(DENIED):
            conn.execute("DELETE FROM policies")
        with pytest.raises(DENIED):
            conn.execute("UPDATE policies SET note = 'x'")
        conn.execute("UPDATE active_policy SET policy_id = policy_id")
        with pytest.raises(DENIED):
            conn.execute("DELETE FROM active_policy")


def test_a_policy_row_needs_a_hash_a_note_and_matching_kind(migrated: Cluster) -> None:
    insert = (
        'INSERT INTO policies (version, kind, preset, "values", base_calibration_hash, policy_hash, note)'
        " VALUES (1000, %s, %s, %s, 'b', %s, %s)"
    )
    good_hash = "a" * 64
    with migrated.connect(OWNER) as conn:
        for args in (
            ("preset", None, "{}", good_hash, "n"),  # a preset without a name
            ("advanced", "balanced", "{}", good_hash, "n"),  # advanced with a name
            ("advanced", None, "[]", good_hash, "n"),  # values must be an object
            ("advanced", None, "{}", "short", "n"),
            ("advanced", None, "{}", good_hash, ""),
            ("advanced", None, "{}", good_hash, "x" * 501),
        ):
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(insert, args)


def test_the_active_policy_is_one_per_scope(migrated: Cluster) -> None:
    reset(migrated)
    seeded(migrated)
    with migrated.connect(OWNER) as conn, pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute("INSERT INTO active_policy (policy_id) SELECT policy_id FROM active_policy")


def test_the_session_score_key_includes_the_policy(migrated: Cluster) -> None:
    with migrated.connect(OWNER) as conn:
        key = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'session_scores_key'"
        ).fetchone()
    assert key is not None and "policy_hash" in key[0] and "NULLS NOT DISTINCT" in key[0]


def test_stored_values_round_trip_through_json(migrated: Cluster) -> None:
    reset(migrated)
    active = seeded(migrated)
    assert json.loads(json.dumps(active.values)) == active.values


def scalar(conn: psycopg.Connection, sql: LiteralString) -> object:
    row = conn.execute(sql).fetchone()
    assert row is not None
    return row[0]


def test_host_groups_hold_one_host_once_and_one_override_per_scope(migrated: Cluster) -> None:
    reset(migrated)
    first = seeded(migrated)
    with migrated.connect(OWNER) as conn:
        host = scalar(conn, "INSERT INTO hosts (name, kind) VALUES ('g-host', 'replay') RETURNING id")
        one = scalar(conn, "INSERT INTO host_groups (name) VALUES ('Dev') RETURNING id")
        two = scalar(conn, "INSERT INTO host_groups (name) VALUES ('Prod') RETURNING id")
        with pytest.raises(psycopg.errors.UniqueViolation):  # names are unique, ignoring case
            conn.execute("INSERT INTO host_groups (name) VALUES ('dEV')")
    with migrated.connect(OWNER) as conn:
        conn.execute("INSERT INTO host_group_members (host_id, group_id) VALUES (%s, %s)", (host, one))
        with pytest.raises(psycopg.errors.UniqueViolation):  # a host is in at most one group
            conn.execute("INSERT INTO host_group_members (host_id, group_id) VALUES (%s, %s)", (host, two))
    with (
        migrated.connect(OWNER) as conn,
        pytest.raises(psycopg.errors.ForeignKeyViolation),  # a group with members cannot be dropped
    ):
        conn.execute("DELETE FROM host_groups WHERE id = %s", (one,))
    with (
        migrated.connect(OWNER) as conn,
        pytest.raises(psycopg.errors.CheckViolation),  # a global version cannot be a group's override
    ):
        conn.execute("INSERT INTO active_policy (group_id, policy_id) VALUES (%s, %s)", (one, first.id))
    with migrated.connect(OWNER) as conn:
        conn.execute("DELETE FROM host_group_members")
        conn.execute("DELETE FROM host_groups")
        conn.execute("DELETE FROM hosts WHERE id = %s", (host,))


def test_the_api_may_remove_a_group_override_but_not_the_global_pointer(migrated: Cluster) -> None:
    reset(migrated)
    seeded(migrated)
    with migrated.connect(API) as conn, pytest.raises(DENIED):
        conn.execute("DELETE FROM active_policy WHERE group_id IS NULL")
    with migrated.connect(API) as conn:
        assert conn.execute("DELETE FROM active_policy WHERE group_id IS NOT NULL").rowcount == 0
    with migrated.connect(OWNER) as conn:
        conn.execute("SELECT 1 FROM host_groups")
    with migrated.connect(WORKER) as conn:
        conn.execute("SELECT 1 FROM host_group_members")
