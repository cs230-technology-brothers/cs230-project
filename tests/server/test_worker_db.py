"""The phase-1 worker against a real Postgres, with the fake scorer: what it scores, and what it cannot see."""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, text

from rogue_server import jobs
from rogue_server.migrate.roles import API, WORKER
from rogue_server.worker.health import WorkerHealth
from rogue_server.worker.runner import Worker, housekeeping
from rogue_server.worker.scorer import FakeScorer

from .cluster import Cluster, seed_session


@pytest.fixture(scope="module")
def engines(migrated: Cluster) -> Iterator[tuple[Engine, Engine]]:
    api, worker = migrated.engine(API), migrated.engine(WORKER)
    yield api, worker
    api.dispose()
    worker.dispose()


@pytest.fixture
def worker(migrated: Cluster, engines: tuple[Engine, Engine]) -> Worker:
    with engines[1].begin() as conn:
        conn.execute(text("DELETE FROM jobs"))
    return Worker(migrated.settings(), engines[1], FakeScorer(), WorkerHealth(), worker_id="test-worker")


def enqueue(api: Engine, session_pk: int) -> None:
    with api.begin() as conn:
        jobs.enqueue_score_session(conn, session_pk)


def scored(worker_engine: Engine, session_pk: int) -> dict[int, float]:
    with worker_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT s.event_id, s.logodds FROM scores s JOIN events e ON e.id = s.event_id WHERE e.session_pk = :pk"
            ),
            {"pk": session_pk},
        )
        return {r.event_id: r.logodds for r in rows}


def test_only_typed_lines_and_shell_c_strings_are_scored(engines: tuple[Engine, Engine], worker: Worker) -> None:
    api, worker_engine = engines
    pk, ids = seed_session(
        api,
        [
            ("typed_line", "ls -la /var/log"),
            ("exec", "/usr/bin/ls -la /var/log"),
            ("shell_c", "cd /tmp && ls"),
            ("shell_c", "inner string"),
            ("typed_line", "git status"),
        ],
        nested={3: 2},  # a shell_c nested in another captured unit is context only
    )
    enqueue(api, pk)
    assert worker.tick() == 1
    found = scored(worker_engine, pk)
    assert {i for i, v in found.items() if v is not None} == {ids[0], ids[2], ids[4]}
    assert found[ids[3]] is None  # the nested one has a `skipped` row, never a score
    with worker_engine.connect() as conn:
        state = conn.execute(text("SELECT state, attempts FROM jobs WHERE key = :k"), {"k": str(pk)}).one()
    assert tuple(state) == ("done", 0)


def test_quarantined_events_are_not_scored(engines: tuple[Engine, Engine], worker: Worker) -> None:
    api, worker_engine = engines
    pk, _ = seed_session(api, [("typed_line", "echo hi")], status="quarantined")
    enqueue(api, pk)
    worker.tick()
    assert scored(worker_engine, pk) == {}


def test_scores_are_what_the_scorer_returns_and_recorded_with_the_model_tag(
    engines: tuple[Engine, Engine], worker: Worker
) -> None:
    api, worker_engine = engines
    commands = ["ls", "pwd", "cat /etc/hostname"]
    pk, ids = seed_session(api, [("typed_line", c) for c in commands])
    enqueue(api, pk)
    worker.tick()
    assert [scored(worker_engine, pk)[i] for i in ids] == FakeScorer().logodds(commands)
    with worker_engine.connect() as conn:
        tags = set(
            conn.execute(
                text(
                    "SELECT s.model_tag || '/' || s.runtime FROM scores s"
                    " JOIN events e ON e.id = s.event_id WHERE e.session_pk = :pk"
                ),
                {"pk": pk},
            ).scalars()
        )
    assert tags == {"fake-v0/cpu-fp32"}


def test_a_session_is_not_scored_twice_and_new_events_are_scored_alone(
    engines: tuple[Engine, Engine], worker: Worker
) -> None:
    api, worker_engine = engines
    pk, ids = seed_session(api, [("typed_line", "ls"), ("typed_line", "pwd")])
    enqueue(api, pk)
    worker.tick()
    first = scored(worker_engine, pk)
    enqueue(api, pk)
    worker.tick()
    assert scored(worker_engine, pk) == first
    assert len(first) == len(ids) == 2


def test_the_worker_heartbeats_and_a_stopped_worker_deregisters(engines: tuple[Engine, Engine], worker: Worker) -> None:
    _, worker_engine = engines
    worker.health.set_model_loaded(True)
    worker.tick()
    with worker_engine.connect() as conn:
        found = conn.execute(text("SELECT release_tag, runtime, model_loaded FROM worker_heartbeats")).all()
    assert [tuple(r) for r in found] == [("fake-v0", "cpu-fp32", True)]
    worker.deregister()
    with worker_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM worker_heartbeats")).scalar() == 0


def test_a_failing_scorer_costs_the_failing_text_only_and_the_job_still_finishes(
    engines: tuple[Engine, Engine], worker: Worker
) -> None:
    api, worker_engine = engines

    class Picky(FakeScorer):
        calls = 0

        def logodds(self, texts: list[str]) -> list[float]:
            self.calls += 1
            if any("boom" in t for t in texts):
                raise ValueError("secret command text")
            return super().logodds(texts)

    pk, ids = seed_session(api, [("typed_line", f"ls {i}") for i in range(5)] + [("typed_line", "boom")])
    enqueue(api, pk)
    worker.scorer = Picky()
    assert worker.tick() == 1
    with worker_engine.connect() as conn:
        state = conn.execute(text("SELECT state, last_error FROM jobs WHERE key = :k"), {"k": str(pk)}).one()
        rows = conn.execute(
            text("SELECT event_id, status, reason, logodds FROM scores WHERE event_id = ANY(:ids)"), {"ids": ids}
        ).all()
    assert state.state == "done"  # the whole session's job is not failed (and retried) for one text
    by_event = {r.event_id: r for r in rows}
    assert [by_event[i].status for i in ids] == ["scored"] * 5 + ["failed"]
    assert (by_event[ids[5]].reason, by_event[ids[5]].logodds) == ("scorer_error", None)


def test_a_scorer_that_cannot_prepare_an_event_marks_it_failed(engines: tuple[Engine, Engine], worker: Worker) -> None:
    api, worker_engine = engines

    class Cannot(FakeScorer):
        def prepare(self, kind: str, text: str):
            if text == "bad":
                raise RuntimeError("secret command text")
            return super().prepare(kind, text)

    pk, ids = seed_session(api, [("typed_line", "ls"), ("typed_line", "bad")])
    enqueue(api, pk)
    worker.scorer = Cannot()
    assert worker.tick() == 1
    with worker_engine.connect() as conn:
        rows = conn.execute(
            text("SELECT event_id, status, reason FROM scores WHERE event_id = ANY(:ids) ORDER BY event_id"),
            {"ids": ids},
        ).all()
    assert [tuple(r)[1:] for r in rows] == [("scored", None), ("failed", "prepare_error")]


def test_the_lease_is_renewed_per_chunk_and_the_deadline_is_checked_per_event(
    engines: tuple[Engine, Engine], worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, worker_engine = engines
    pk, _ = seed_session(api, [("typed_line", f"ls {i}") for i in range(6)])
    enqueue(api, pk)
    # the batch size (64) is far above the six events: only the deadline can end a chunk
    monkeypatch.setattr("rogue_server.worker.runner.CHUNK_SECONDS", 0.0)
    renewed: list[int] = []
    real = jobs.extend_lease

    def counting(conn, job_id, worker_id, lease_seconds=jobs.LEASE_SECONDS):
        renewed.append(job_id)
        return real(conn, job_id, worker_id, lease_seconds)

    monkeypatch.setattr(jobs, "extend_lease", counting)
    assert worker.tick() == 1
    assert len(renewed) == 6  # one chunk, so one renewal, per event
    assert len(scored(worker_engine, pk)) == 6


def test_a_long_job_renews_the_leases_of_the_jobs_waiting_behind_it(
    engines: tuple[Engine, Engine], worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, worker_engine = engines
    first, _ = seed_session(api, [("typed_line", f"ls {i}") for i in range(4)])
    second, _ = seed_session(api, [("typed_line", "pwd")])
    enqueue(api, first)
    enqueue(api, second)
    seen: dict[str, object] = {}
    real = jobs.extend_leases

    def spying(conn, ids, worker_id, lease_seconds=jobs.LEASE_SECONDS):
        seen.setdefault("ids", list(ids))
        return real(conn, ids, worker_id, lease_seconds)

    monkeypatch.setattr(jobs, "extend_leases", spying)
    assert worker.tick() == 2
    waiting = seen["ids"]
    assert isinstance(waiting, list) and len(waiting) == 1  # the other job, while the first one ran
    assert scored(worker_engine, second)


def test_housekeeping_runs_under_the_worker_role(migrated: Cluster, engines: tuple[Engine, Engine]) -> None:
    assert housekeeping(engines[1], migrated.settings(), retention=True) is True
