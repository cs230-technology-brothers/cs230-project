"""The job queue of ADR 0004 against a real Postgres: SKIP LOCKED, fenced finish, attempts, backoff, requeue."""

import secrets
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import Engine, text

from rogue_server import jobs
from rogue_server.migrate.roles import API, OWNER, WORKER

from .cluster import Cluster

EXPIRED = -1  # a lease that ended a second ago


@pytest.fixture(scope="module")
def worker_engine(migrated: Cluster) -> Iterator[Engine]:
    engine = migrated.engine(WORKER)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def api_engine(migrated: Cluster) -> Iterator[Engine]:
    engine = migrated.engine(API)
    yield engine
    engine.dispose()


@pytest.fixture(autouse=True)
def empty_queue(worker_engine: Engine) -> None:
    with worker_engine.begin() as conn:
        conn.execute(text("DELETE FROM jobs"))


def enqueue(api_engine: Engine, session_pk: int | None = None) -> int:
    session_pk = session_pk if session_pk is not None else secrets.randbelow(10**9)
    with api_engine.begin() as conn:
        jobs.enqueue_score_session(conn, session_pk)
    return session_pk


def row(worker_engine: Engine, session_pk: int) -> dict[str, object]:
    with worker_engine.connect() as conn:
        found = conn.execute(text("SELECT * FROM jobs WHERE key = :key"), {"key": str(session_pk)}).mappings().one()
    return dict(found)


def claim(worker_engine: Engine, worker_id: str, limit: int = 10, lease: int = jobs.LEASE_SECONDS) -> list[jobs.Job]:
    with worker_engine.begin() as conn:
        return jobs.claim(conn, worker_id, limit, lease)


def test_enqueue_is_one_coalesced_row_per_session(api_engine: Engine, worker_engine: Engine) -> None:
    pk = enqueue(api_engine)
    enqueue(api_engine, pk)
    enqueue(api_engine, pk)
    with worker_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM jobs")).scalar() == 1
    assert row(worker_engine, pk)["state"] == "queued"


def test_claim_leases_the_job_and_counts_an_attempt(api_engine: Engine, worker_engine: Engine) -> None:
    pk = enqueue(api_engine)
    [job] = claim(worker_engine, "w1")
    assert (job.kind, job.key, job.attempts) == ("score_session", str(pk), 1)
    found = row(worker_engine, pk)
    assert (found["state"], found["locked_by"]) == ("running", "w1")
    assert claim(worker_engine, "w2") == []


def test_a_locked_row_is_skipped_not_waited_for(api_engine: Engine, worker_engine: Engine) -> None:
    first, second = enqueue(api_engine), enqueue(api_engine)
    holder = worker_engine.connect()
    try:
        with holder.begin():
            [held] = jobs.claim(holder, "a", 1)  # uncommitted: its row stays locked
            [other] = claim(worker_engine, "b", 1)  # does not block on the locked row
            assert held.id != other.id
            assert {held.key, other.key} == {str(first), str(second)}
    finally:
        holder.close()


def test_concurrent_claimers_never_share_a_job(api_engine: Engine, worker_engine: Engine) -> None:
    keys = {str(enqueue(api_engine)) for _ in range(40)}

    def drain(n: int) -> list[str]:
        mine: list[str] = []
        while batch := claim(worker_engine, f"w{n}", 3):
            mine += [job.key for job in batch]
        return mine

    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = [key for mine in pool.map(drain, range(4)) for key in mine]
    assert sorted(claimed) == sorted(keys)  # every job exactly once


def test_a_slow_worker_cannot_finish_a_job_another_worker_reclaimed(api_engine: Engine, worker_engine: Engine) -> None:
    pk = enqueue(api_engine)
    [slow] = claim(worker_engine, "slow", lease=EXPIRED)
    with worker_engine.begin() as conn:
        assert not jobs.lock_own(conn, slow.id, "slow")
        assert not jobs.extend_lease(conn, slow.id, "slow")
        assert not jobs.finish(conn, slow.id, "slow")
        assert not jobs.fail(conn, slow.id, "slow", "Timeout")
    [again] = claim(worker_engine, "fast")
    assert (again.id, again.attempts) == (slow.id, 2)
    with worker_engine.begin() as conn:
        assert not jobs.finish(conn, slow.id, "slow")
        assert jobs.lock_own(conn, again.id, "fast")
        assert jobs.extend_lease(conn, again.id, "fast")
        assert jobs.finish(conn, again.id, "fast")
    found = row(worker_engine, pk)
    assert (found["state"], found["attempts"], found["locked_by"]) == ("done", 0, None)


def test_events_arriving_while_a_job_runs_requeue_it_on_finish(api_engine: Engine, worker_engine: Engine) -> None:
    pk = enqueue(api_engine)
    [job] = claim(worker_engine, "w1")
    enqueue(api_engine, pk)
    found = row(worker_engine, pk)
    assert (found["state"], found["dirty"]) == ("running", True)
    with worker_engine.begin() as conn:
        assert jobs.finish(conn, job.id, "w1")
    found = row(worker_engine, pk)
    assert (found["state"], found["dirty"], found["attempts"]) == ("queued", False, 0)
    assert [j.key for j in claim(worker_engine, "w1")] == [str(pk)]


def test_a_failed_attempt_backs_off_and_records_only_the_error_class(api_engine: Engine, worker_engine: Engine) -> None:
    pk = enqueue(api_engine)
    [job] = claim(worker_engine, "w1")
    with worker_engine.begin() as conn:
        assert jobs.fail(conn, job.id, "w1", "ValueError")
    found = row(worker_engine, pk)
    assert (found["state"], found["last_error"], found["locked_by"]) == ("queued", "ValueError", None)
    with worker_engine.connect() as conn:
        wait = conn.execute(text("SELECT extract(epoch FROM run_after - now()) FROM jobs")).scalar()
    assert wait is not None and 0 < float(wait) <= jobs.BACKOFF_SECONDS * job.attempts
    assert claim(worker_engine, "w1") == []


def test_a_job_that_keeps_losing_its_worker_stops_after_max_attempts_and_a_new_event_requeues_it(
    api_engine: Engine, worker_engine: Engine, migrated: Cluster
) -> None:
    pk = enqueue(api_engine)
    for attempt in range(1, jobs.MAX_ATTEMPTS + 1):
        [job] = claim(worker_engine, f"w{attempt}", lease=EXPIRED)
        assert job.attempts == attempt
    assert claim(worker_engine, "w-next") == []
    with worker_engine.begin() as conn:
        assert jobs.reap(conn) == 1
        assert jobs.reap(conn) == 0
    found = row(worker_engine, pk)
    assert (found["state"], found["last_error"]) == ("failed", "lease_expired")
    assert claim(worker_engine, "w-next") == []

    enqueue(api_engine, pk)
    found = row(worker_engine, pk)
    assert (found["state"], found["attempts"]) == ("queued", 0)
    with migrated.connect(OWNER) as conn:
        audited = conn.execute(
            "SELECT detail->>'attempts', detail->>'error' FROM audit_log"
            " WHERE action = 'job.requeued' AND target_id = %s",
            (str(pk),),
        ).fetchall()
    assert audited == [(str(jobs.MAX_ATTEMPTS), "lease_expired")]
    assert [j.key for j in claim(worker_engine, "w-again")] == [str(pk)]


def test_higher_priority_runs_first(api_engine: Engine, worker_engine: Engine) -> None:
    low, high = enqueue(api_engine), enqueue(api_engine)
    with worker_engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET priority = 10 WHERE key = :key"), {"key": str(high)})
    assert [j.key for j in claim(worker_engine, "w1", 2)] == [str(high), str(low)]
