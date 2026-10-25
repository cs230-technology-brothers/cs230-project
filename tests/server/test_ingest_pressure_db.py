"""Back-pressure, rate limits and races of `/batches` against a real Postgres (architecture.md section 4)."""

import threading
import time
import uuid
from typing import Any

from sqlalchemy import text

from rogue_server import scrub

from .ingest_util import Ingest, dump, event, headers, session


def sleeper(ingest: Ingest, host_id: str, **kwargs: Any) -> dict[str, Any]:
    return ingest.batch(host_id, [session([event(0, text="SLEEP now")])], **kwargs)


def send_in_threads(ingest: Ingest, jobs: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    out: list[Any] = [None] * len(jobs)
    barrier = threading.Barrier(len(jobs))

    def go(n: int) -> None:
        barrier.wait()
        out[n] = ingest.send(*jobs[n])

    threads = [threading.Thread(target=go, args=(n,)) for n in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def counts(ingest: Ingest, host_id: str) -> tuple[int, int, int]:
    q = ingest.q
    return (
        q("SELECT count(*) FROM ingest_batches WHERE host_id = :h", h=host_id)[0][0],
        q("SELECT count(*) FROM sessions WHERE host_id = :h", h=host_id)[0][0],
        q("SELECT count(*) FROM events e JOIN sessions s ON s.id = e.session_pk WHERE s.host_id = :h", h=host_id)[0][0],
    )


def test_the_pool_cap_per_host_is_503_with_retry_after(ingest_slow: Ingest) -> None:
    ingest = ingest_slow
    host_id, token = ingest.enrolled()
    responses = send_in_threads(ingest, [(token, sleeper(ingest, host_id)) for _ in range(3)])
    assert sorted(r.status_code for r in responses) == [202, 202, 503]
    busy = next(r for r in responses if r.status_code == 503)
    assert busy.json() == {"error": "busy"}
    assert int(busy.headers["retry-after"]) >= 1
    assert counts(ingest, host_id)[0] == 2  # the refused batch left nothing behind


def test_in_flight_requests_per_host_are_capped_before_the_body_is_read(ingest_capped: Ingest) -> None:
    ingest = ingest_capped
    host_id, token = ingest.enrolled()
    inflight = ingest.client.app.state.inflight  # ty: ignore[unresolved-attribute]
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda: results.append(ingest.send(token, sleeper(ingest, host_id)))) for _ in range(2)
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while inflight._count.get(host_id, 0) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    third = ingest.client.post("/api/v1/ingest/batches", content=b"{ not json", headers=headers(token))
    assert (third.status_code, third.json()) == (429, {"error": "too_many_requests"})  # 429, not the 400 of its body
    assert int(third.headers["retry-after"]) >= 1
    other_id, other_token = ingest.enrolled()  # another host is not held back
    assert ingest.send(other_token, ingest.batch(other_id, [])).status_code == 200
    for t in threads:
        t.join()
    assert sorted(r.status_code for r in results) == [202, 202]
    assert ingest.send(token, ingest.batch(host_id, [])).status_code == 200  # the slots were given back


def test_healthz_and_auth_answer_while_the_pool_is_busy(ingest_capped: Ingest) -> None:
    ingest = ingest_capped
    hosts = []
    for _ in range(48):  # more requests than the threadpool has threads
        ingest.q("DELETE FROM rate_limits")  # enrolling is limited per IP
        hosts.append(ingest.enrolled())
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda h=h, t=t: results.append(ingest.send(t, sleeper(ingest, h)))) for h, t in hosts
    ]
    for t in threads:
        t.start()
    try:
        time.sleep(0.3)
        for _ in range(5):
            started = time.monotonic()
            assert ingest.client.get("/healthz").status_code == 200
            assert ingest.config(hosts[0][1]).status_code == 200  # auth and the db still answer
            assert ingest.client.get("/readyz").status_code == 200
            assert time.monotonic() - started < 2.0
    finally:
        for t in threads:
            t.join()
    statuses = [r.status_code for r in results]
    assert set(statuses) <= {202, 503}
    assert 202 in statuses and 503 in statuses


def test_budget_exhaustion_is_503_and_stores_nothing(ingest_slow: Ingest) -> None:
    ingest = ingest_slow
    host_id, token = ingest.enrolled()
    events = [event(n, text="HANG") for n in range(6)]
    response = ingest.send(token, ingest.batch(host_id, [session(events)]))
    assert (response.status_code, response.json()) == (503, {"error": "scrub_budget"})
    assert int(response.headers["retry-after"]) >= 1
    assert counts(ingest, host_id) == (0, 0, 0)
    assert ingest.q("SELECT scrub_timeouts FROM hosts WHERE id = :h", h=host_id)[0][0] == 0


def test_the_nth_attempt_of_a_refused_batch_is_accepted_with_the_unfinished_events_quarantined(
    ingest_slow: Ingest,
) -> None:
    ingest = ingest_slow
    host_id, token = ingest.enrolled()
    retries = ingest.settings.rogue_scrub_budget_retries
    assert retries == 3
    events = [event(0, text="ls"), event(1, text="HANG"), event(2, text="HANG"), event(3, text="pwd")]
    data = ingest.batch(host_id, [session(events)])
    for attempt in range(1, retries):
        response = ingest.send(token, data)
        assert (response.status_code, response.json()) == (503, {"error": "scrub_budget"})
        assert counts(ingest, host_id) == (0, 0, 0)  # nothing stored by a refused attempt
        refusals = ingest.q("SELECT scrub_budget_refusals FROM hosts WHERE id = :h", h=host_id)[0][0]
        assert refusals == attempt
    response = ingest.send(token, data)
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["accepted"], body["duplicates"]) == (4, 0)
    assert [(q["seq"], q["kinds"]) for q in body["quarantined"]] == [
        (1, ["scrub_timeout"]),
        (2, ["scrub_budget"]),
        (3, ["scrub_budget"]),
    ]
    assert body["unscored"] == {"scrub_timeout": 1, "scrub_budget": 2}
    rows = ingest.q(
        "SELECT e.seq, e.status, e.text, s.reason FROM events e JOIN sessions x ON x.id = e.session_pk"
        " LEFT JOIN scores s ON s.event_id = e.id WHERE x.host_id = :h ORDER BY e.seq",
        h=host_id,
    )
    assert [(r.seq, r.status, r.reason) for r in rows] == [
        (0, "ok", None),
        (1, "quarantined", "scrub_timeout"),
        (2, "quarantined", "scrub_budget"),
        (3, "quarantined", "scrub_budget"),
    ]
    assert rows[0].text == "ls"
    assert {r.text for r in rows[1:]} == {"<REDACTED:scrub_timeout>"}
    host = ingest.q("SELECT scrub_budget_refusals, scrub_timeouts FROM hosts WHERE id = :h", h=host_id)[0]
    assert tuple(host) == (retries - 1, 1)  # the accepted attempt is not a refusal
    assert ingest.q("SELECT scrub_quarantined FROM sessions WHERE host_id = :h", h=host_id)[0][0] == 3
    assert ingest.send(token, data).status_code == 200  # the stored response replays


def test_the_refusal_count_is_per_batch_id_and_a_batch_that_fits_the_budget_is_stored_whole(
    ingest_slow: Ingest,
) -> None:
    ingest = ingest_slow
    host_id, token = ingest.enrolled()
    slow = ingest.batch(host_id, [session([event(n, text="HANG") for n in range(6)])])
    assert ingest.send(token, slow).status_code == 503
    assert ingest.send(token, slow).status_code == 503
    other = ingest.batch(host_id, [session([event(n, text="HANG") for n in range(6)])])
    assert ingest.send(token, other).status_code == 503  # a new batch_id starts at its own first attempt
    fine = ingest.batch(host_id, [session([event(0), event(1, text="pwd")])])
    assert ingest.send(token, fine).status_code == 202
    assert ingest.q("SELECT scrub_budget_refusals FROM hosts WHERE id = :h", h=host_id)[0][0] == 3
    assert ingest.q("SELECT count(*) FROM rate_limits WHERE key LIKE :k", k=f"scrubbudget:{host_id}:%")[0][0] == 2


def test_events_that_time_out_alone_are_counted_on_the_host(ingest_slow: Ingest) -> None:
    ingest = ingest_slow
    host_id, token = ingest.enrolled()
    batch = ingest.batch(host_id, [session([event(0, text="ls"), event(1, text="HANG"), event(2, text="pwd")])])
    response = ingest.send(token, batch)
    assert response.status_code == 202
    assert [q["kinds"] for q in response.json()["quarantined"]] == [["scrub_timeout"]]
    assert ingest.q("SELECT scrub_timeouts FROM hosts WHERE id = :h", h=host_id)[0][0] == 1
    assert ingest.send(token, batch).status_code == 200  # a replay does not count again
    assert ingest.q("SELECT scrub_timeouts FROM hosts WHERE id = :h", h=host_id)[0][0] == 1
    assert ingest.q("SELECT scrub_quarantined FROM sessions WHERE host_id = :h", h=host_id)[0][0] == 1


def test_two_requests_with_the_same_batch_id_store_it_once_and_never_500(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    data = ingest.batch(host_id, [session([event(0), event(1, text="pwd")])])
    responses = send_in_threads(ingest, [(token, data), (token, data)])
    assert sorted(r.status_code for r in responses) == [200, 202]
    assert responses[0].json() == responses[1].json()
    assert counts(ingest, host_id) == (1, 1, 2)


def test_a_batch_id_race_between_hosts_is_422_not_500(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    other_id, other_token = ingest.enrolled()
    batch_id = str(uuid.uuid4())
    result: list[Any] = []
    with ingest.owner.connect() as conn, conn.begin():  # the other host's insert is in flight, not yet committed
        conn.execute(
            text("INSERT INTO ingest_batches (batch_id, host_id) VALUES (:b, :h)"), {"b": batch_id, "h": other_id}
        )
        thread = threading.Thread(
            target=lambda: result.append(
                ingest.send(token, ingest.batch(host_id, [session([event(0)])], batch_id=batch_id))
            )
        )
        thread.start()
        time.sleep(0.5)  # the request is now waiting on the insert
    thread.join()
    assert (result[0].status_code, result[0].json()) == (422, {"error": "batch_id_in_use"})
    assert counts(ingest, host_id) == (0, 0, 0)
    assert other_token  # the other host is untouched


def test_failed_requests_count_twice_toward_the_request_limit(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    bad = dump({"nope": 1})
    codes = [
        ingest.client.post("/api/v1/ingest/batches", content=bad, headers=headers(token)).status_code for _ in range(61)
    ]
    assert codes == [422] * 60 + [429]  # 60 failures at two hits each fill the 120 of the minute
    [row] = ingest.q("SELECT hits FROM rate_limits WHERE key = :k", k=f"batches:{host_id}")
    assert row.hits == 121
    last = ingest.client.post("/api/v1/ingest/batches", content=bad, headers=headers(token))
    assert last.status_code == 429 and int(last.headers["retry-after"]) >= 1


def test_good_requests_count_once_and_other_hosts_are_not_limited(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    for _ in range(3):
        assert ingest.send(token, ingest.batch(host_id, [])).status_code == 200
    assert ingest.q("SELECT hits FROM rate_limits WHERE key = :k", k=f"batches:{host_id}")[0].hits == 3


def test_host_mismatches_are_counted_but_audited_once_a_minute(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    other_id, _ = ingest.enrolled()
    for _ in range(3):
        assert ingest.send(token, ingest.batch(other_id, [])).status_code == 403
    audits = ingest.q(
        "SELECT count(*) FROM audit_log WHERE action = 'ingest.host_mismatch' AND actor_id = :h", h=host_id
    )
    assert audits[0][0] == 1
    assert ingest.q("SELECT hits FROM rate_limits WHERE key = :k", k=f"batches:{host_id}")[0].hits == 6


def test_a_changed_ip_is_audited_once_per_change(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    ingest.q("UPDATE hosts SET last_ip = '192.0.2.7' WHERE id = :h", h=host_id)
    for _ in range(2):
        assert ingest.send(token, ingest.batch(host_id, [])).status_code == 200
    rows = ingest.q("SELECT detail FROM audit_log WHERE action = 'host.ip_changed' AND actor_id = :h", h=host_id)
    assert [r.detail for r in rows] == [{"previous_ip": "192.0.2.7"}]


def test_readyz_fails_when_the_active_release_expects_another_scrubber(ingest: Ingest) -> None:
    saved = ingest.q("SELECT id, tag, runtime, calibration_hash FROM active_release")
    ingest.q("DELETE FROM active_release")
    ingest.q(  # releases are immutable, so this row stays; its tag is unique to this test
        "INSERT INTO model_releases (tag, sha256, scrubber_version, unwrap_version, thresholds)"
        " VALUES ('readyz-test', 'x', 'other-scrubber-9', 'u', '{}') ON CONFLICT DO NOTHING"
    )
    try:
        assert ingest.client.get("/readyz").status_code == 200  # no release active: nothing to compare
        ingest.q("INSERT INTO active_release (tag, runtime) VALUES ('readyz-test', 'cpu-fp32')")
        response = ingest.client.get("/readyz")
        assert (response.status_code, response.json()) == (503, {"status": "not ready"})
        ingest.q("DELETE FROM active_release")
        ingest.q(
            "INSERT INTO model_releases (tag, sha256, scrubber_version, unwrap_version, thresholds)"
            " VALUES ('readyz-same', 'x', :v, 'u', '{}') ON CONFLICT DO NOTHING",
            v=scrub.SCRUBBER_VERSION,
        )
        ingest.q("INSERT INTO active_release (tag, runtime) VALUES ('readyz-same', 'cpu-fp32')")
        assert ingest.client.get("/readyz").status_code == 200
    finally:
        ingest.q("DELETE FROM active_release")
        for row in saved:
            ingest.q(
                "INSERT INTO active_release (id, tag, runtime, calibration_hash) VALUES (:i, :t, :r, :c)",
                i=row.id,
                t=row.tag,
                r=row.runtime,
                c=row.calibration_hash,
            )
