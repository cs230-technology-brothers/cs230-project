"""The re-scrub pool's hard kill, budgets and bounds (architecture.md section 4). No database needed."""

import os
import threading
from pathlib import Path

import pytest

from rogue_server.scrubpool import BudgetExhaustedError, PoolBusyError, ScrubPool

SLOW = f"{__package__}.slow_scrub:scrub"
SLOW_START = f"{__package__}.slow_start:scrub"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_stuck_worker_is_killed_and_the_next_text_gets_a_fresh_one(tmp_path: Path) -> None:
    pool = ScrubPool(1, event_budget_s=0.3, batch_budget_s=10.0, target=SLOW)
    try:
        [first] = pool.scrub_batch("h", ["PID"])
        pidfile = tmp_path / "pid"
        results = pool.scrub_batch("h", [f"HANG:{pidfile}", "PID", "PID"])
        assert [r.timed_out for r in results] == [True, False, False]
        assert results[0].text == ""
        stuck = int(pidfile.read_text())
        assert not alive(stuck)  # a real SIGKILL, reaped
        assert results[1].text == results[2].text  # one respawn serves the rest of the batch
        assert results[1].text not in (first.text, str(stuck))
    finally:
        pool.close()


def test_the_batch_budget_ends_a_batch_of_runaways_with_an_error_not_timeouts(tmp_path: Path) -> None:
    pool = ScrubPool(1, event_budget_s=0.3, batch_budget_s=0.7, target=SLOW)
    try:
        with pytest.raises(BudgetExhaustedError):
            pool.scrub_batch("h", [f"HANG:{tmp_path / str(n)}" for n in range(10)])
        assert not alive(int((tmp_path / "0").read_text()))
        [ok] = pool.scrub_batch("h", ["PID"])  # the pool is still usable
        assert not ok.timed_out
    finally:
        pool.close()


def test_a_slow_start_counts_against_the_batch_budget() -> None:
    pool = ScrubPool(1, event_budget_s=0.3, batch_budget_s=0.5, target=SLOW_START)
    try:
        with pytest.raises(BudgetExhaustedError):
            pool.scrub_batch("h", ["ls"])
    finally:
        pool.close()


def test_an_event_that_overruns_alone_is_a_timeout_and_the_rest_is_scrubbed(tmp_path: Path) -> None:
    pool = ScrubPool(1, event_budget_s=0.3, batch_budget_s=10.0, target=SLOW)
    try:
        results = pool.scrub_batch("h", ["ls", f"HANG:{tmp_path / 'p'}", "pwd"])
        assert [(r.text, r.timed_out) for r in results] == [("ls", False), ("", True), ("pwd", False)]
    finally:
        pool.close()


def test_partial_ok_returns_what_finished_and_marks_the_rest_skipped(tmp_path: Path) -> None:
    pool = ScrubPool(1, event_budget_s=0.3, batch_budget_s=0.7, target=SLOW)
    try:
        texts = ["ls", *[f"HANG:{tmp_path / str(n)}" for n in range(6)], "pwd"]
        results = pool.scrub_batch("h", texts, partial_ok=True)
        assert len(results) == len(texts)
        assert results[0].text == "ls" and not results[0].skipped
        assert results[1].timed_out and not results[1].skipped  # overran its own budget
        assert all(r.skipped and r.text == "" for r in results[-3:])
        assert not any(r.skipped and r.timed_out for r in results)
    finally:
        pool.close()


def run_all(pool: ScrubPool, hosts: list[str]) -> list[str]:
    """One `SLEEP` batch per host, all at once: 'ok' or the name of the error."""
    outcomes: list[str] = [""] * len(hosts)
    barrier = threading.Barrier(len(hosts))

    def go(n: int) -> None:
        barrier.wait()
        try:
            pool.scrub_batch(hosts[n], ["SLEEP"])
            outcomes[n] = "ok"
        except PoolBusyError:
            outcomes[n] = "busy"

    threads = [threading.Thread(target=go, args=(n,)) for n in range(len(hosts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return outcomes


def test_only_size_plus_queue_callers_are_ever_inside_the_pool() -> None:
    pool = ScrubPool(1, queue=1, per_host=2, wait_s=5.0, event_budget_s=3.0, target=SLOW)
    try:
        outcomes = run_all(pool, ["a", "b", "c", "d", "e"])
        assert sorted(outcomes) == ["busy", "busy", "busy", "ok", "ok"]
    finally:
        pool.close()


def test_one_host_holds_at_most_per_host_workers_and_the_rest_wait_then_give_up() -> None:
    pool = ScrubPool(4, queue=4, per_host=2, wait_s=0.3, event_budget_s=3.0, target=SLOW)
    try:
        assert sorted(run_all(pool, ["same"] * 3)) == ["busy", "ok", "ok"]
        assert run_all(pool, ["x", "y", "z"]) == ["ok", "ok", "ok"]  # other hosts are not held back
    finally:
        pool.close()
