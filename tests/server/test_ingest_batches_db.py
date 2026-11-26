"""The batch store of the ingest API against a real Postgres (architecture.md section 4)."""

import logging
import uuid
from typing import Any

import psycopg
import pytest

from rogue_server.api.ingest import store
from rogue_server.migrate.roles import WORKER

from .cluster import Cluster
from .ingest_util import Ingest, event, session

SECRET = "AKIAABCDEFGHIJKLMNOP"
UNSCORED = "scrubber_mismatch"


def sid() -> str:
    return str(uuid.uuid4())


def stored_events(ingest: Ingest, host_id: str) -> dict[tuple[str, int], dict[str, Any]]:
    rows = ingest.q(
        "SELECT s.session_id, e.seq, e.kind, e.text, e.status, e.nested_in, p.seq AS parent_seq,"
        " ps.session_id AS parent_sid FROM events e JOIN sessions s ON s.id = e.session_pk"
        " LEFT JOIN events p ON p.id = e.nested_in LEFT JOIN sessions ps ON ps.id = p.session_pk"
        " WHERE s.host_id = :h ORDER BY s.session_id, e.seq",
        h=host_id,
    )
    return {(str(r.session_id), r.seq): r._asdict() for r in rows}


def nested(ingest: Ingest, host_id: str) -> dict[tuple[str, int], tuple[str, int] | None]:
    return {
        key: (str(row["parent_sid"]), row["parent_seq"]) if row["nested_in"] is not None else None
        for key, row in stored_events(ingest, host_id).items()
    }


def test_a_new_batch_is_202_and_a_replay_is_200_with_the_same_body(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    data = ingest.batch(host_id, [session([event(0), event(1, "shell_c", "echo hi")], s)])
    first = ingest.send(token, data)
    assert first.status_code == 202
    body = first.json()
    assert body["batch_id"] == data["batch_id"]
    assert (body["accepted"], body["duplicates"], body["quarantined"], body["unscored"]) == (2, 0, [], {})
    assert body["unresolved_causes"] == 0
    replay = ingest.send(token, data, gzipped=True)
    assert (replay.status_code, replay.json()) == (200, body)
    assert len(stored_events(ingest, host_id)) == 2
    assert ingest.q("SELECT count(*) FROM ingest_batches WHERE host_id = :h", h=host_id)[0][0] == 1


def test_a_batch_is_stored_with_its_context_and_a_scoring_job(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    data = ingest.batch(host_id, [session([event(0), event(1, "exec", "/bin/ls", is_shell=False)], s)])
    assert ingest.send(token, data, gzipped=True).status_code == 202
    [row] = ingest.q(
        "SELECT id, n_events, uid, name_hmac, root_session_id FROM sessions WHERE host_id = :h AND session_id = :s",
        h=host_id,
        s=s,
    )
    assert (row.n_events, row.uid, row.name_hmac, str(row.root_session_id)) == (2, 1000, "a" * 32, s)
    contexts = ingest.q(
        "SELECT count(*) FROM event_context c JOIN events e ON e.id = c.event_id WHERE e.session_pk = :p", p=row.id
    )
    assert contexts[0][0] == 2
    assert ingest.q("SELECT count(*) FROM session_context WHERE session_pk = :p", p=row.id)[0][0] == 1
    [job] = ingest.q("SELECT state FROM jobs WHERE kind = 'score_session' AND key = :k", k=str(row.id))
    assert job.state == "queued"
    [seen] = ingest.q(
        "SELECT last_seen_at, sensor_version, scrubber_version, clock_skew_s FROM hosts WHERE id = :h", h=host_id
    )
    assert seen.last_seen_at is not None
    assert (seen.sensor_version, seen.scrubber_version) == ("0.1.0", data["scrubber_version"])
    assert abs(seen.clock_skew_s) < 60


def test_duplicate_events_are_counted_and_the_first_write_wins(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    one = ingest.batch(host_id, [session([event(0, text="first"), event(1, text="second")], s)])
    assert ingest.send(token, one).status_code == 202
    two = ingest.batch(host_id, [session([event(1, text="changed"), event(2, text="third")], s)])
    response = ingest.send(token, two)
    assert response.status_code == 202
    assert (response.json()["accepted"], response.json()["duplicates"]) == (1, 1)
    texts = {key[1]: row["text"] for key, row in stored_events(ingest, host_id).items()}
    assert texts == {0: "first", 1: "second", 2: "third"}
    assert ingest.q("SELECT n_events FROM sessions WHERE host_id = :h AND session_id = :s", h=host_id, s=s)[0][0] == 3


def test_a_host_id_mismatch_is_403_and_audited(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    other_id, _ = ingest.enrolled()
    data = ingest.batch(other_id, [session([event(0)])])
    response = ingest.send(token, data)
    assert (response.status_code, response.json()) == (403, {"error": "host_mismatch"})
    assert (
        ingest.q("SELECT count(*) FROM audit_log WHERE action = 'ingest.host_mismatch' AND actor_id = :h", h=host_id)[
            0
        ][0]
        == 1
    )
    assert ingest.q("SELECT count(*) FROM ingest_batches WHERE batch_id = :b", b=data["batch_id"])[0][0] == 0
    assert stored_events(ingest, other_id) == {}


def test_a_batch_id_cannot_be_taken_over_by_another_host(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    other_id, other_token = ingest.enrolled()
    data = ingest.batch(host_id, [session([event(0)])])
    assert ingest.send(token, data).status_code == 202
    theirs = ingest.batch(other_id, [session([event(0)])], batch_id=data["batch_id"])
    response = ingest.send(other_token, theirs)
    assert (response.status_code, response.json()) == (422, {"error": "batch_id_in_use"})


def test_a_heartbeat_is_200_and_updates_the_host(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    data = ingest.batch(host_id, [])
    data["capture_stats"] = {"lost": 3, "dropped": 1}
    response = ingest.send(token, data)
    assert response.status_code == 200
    assert response.json()["accepted"] == 0
    [row] = ingest.q("SELECT last_seen_at, capture_stats FROM hosts WHERE id = :h", h=host_id)
    assert row.last_seen_at is not None
    assert row.capture_stats["lost"] == 3
    assert ingest.q("SELECT count(*) FROM sessions WHERE host_id = :h", h=host_id)[0][0] == 0


def test_the_batch_rate_limit_is_429_with_retry_after(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    ingest.q(
        "INSERT INTO ingest_batches (batch_id, host_id)"
        " SELECT gen_random_uuid(), CAST(:h AS uuid) FROM generate_series(1, :n)",
        h=host_id,
        n=store.BATCHES_PER_MINUTE,
    )
    response = ingest.send(token, ingest.batch(host_id, []))
    assert (response.status_code, response.json()) == (429, {"error": "rate_limited"})
    assert 1 <= int(response.headers["retry-after"]) <= 60
    other_id, other_token = ingest.enrolled()  # another host is not affected
    assert ingest.send(other_token, ingest.batch(other_id, [])).status_code == 200


def test_batches_need_a_host_token_and_a_valid_body(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    _, enrollment = ingest.host()
    data = ingest.batch(host_id, [])
    assert ingest.send("garbage", data).status_code == 401
    assert ingest.send(enrollment, data).status_code == 401
    too_many = ingest.batch(host_id, [session([event(i) for i in range(5)])])
    too_many["surprise"] = 1
    assert ingest.send(token, too_many).status_code == 422
    assert ingest.q("SELECT count(*) FROM ingest_batches WHERE host_id = :h", h=host_id)[0][0] == 0


def test_a_shell_c_is_nested_in_the_typed_line_it_names(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [event(0, text="bash -c 'echo hi'"), event(1, "shell_c", "echo hi", cause={"seq": 0})]
    assert ingest.send(token, ingest.batch(host_id, [session(events, s)])).status_code == 202
    assert nested(ingest, host_id) == {(s, 0): None, (s, 1): (s, 0)}


def test_a_shell_c_is_nested_through_shell_execs(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [
        event(0, text="./run.sh"),
        event(1, "exec", "/bin/sh", cause={"seq": 0}, is_shell=True),
        event(2, "exec", "/bin/bash", cause={"seq": 1}, is_shell=True),
        event(3, "shell_c", "echo hi", cause={"seq": 2}),
    ]
    assert ingest.send(token, ingest.batch(host_id, [session(events, s)])).status_code == 202
    assert nested(ingest, host_id)[(s, 3)] == (s, 0)
    assert nested(ingest, host_id)[(s, 1)] is None


def test_a_shell_c_behind_a_non_shell_exec_is_not_nested(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [
        event(0, text="python tool.py"),
        event(1, "exec", "/usr/bin/python3", cause={"seq": 0}, is_shell=False),
        event(2, "shell_c", "echo hi", cause={"seq": 1}),
    ]
    response = ingest.send(token, ingest.batch(host_id, [session(events, s)]))
    assert response.status_code == 202
    assert nested(ingest, host_id)[(s, 2)] is None
    assert response.json()["unresolved_causes"] == 0  # the cause exists; it is just not a shell


def test_an_unresolved_cause_is_counted_and_stored_unnested(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [event(5, "shell_c", "echo hi", cause={"seq": 2})]  # an earlier event the sensor never sent
    response = ingest.send(token, ingest.batch(host_id, [session(events, s)]))
    assert response.status_code == 202
    assert response.json()["unresolved_causes"] == 1
    assert nested(ingest, host_id) == {(s, 5): None}
    assert ingest.q("SELECT unresolved_causes FROM hosts WHERE id = :h", h=host_id)[0][0] == 1


def test_a_cause_in_another_session_resolves_in_the_same_batch_and_later(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    a, b, c = sid(), sid(), sid()
    first = ingest.batch(
        host_id,
        [
            session([event(0, text="parent")], a),
            session([event(0, "shell_c", "echo b", cause={"session_id": a, "seq": 0})], b),
        ],
    )
    assert ingest.send(token, first).status_code == 202
    later = ingest.batch(host_id, [session([event(0, "shell_c", "echo c", cause={"session_id": a, "seq": 0})], c)])
    assert ingest.send(token, later).status_code == 202
    assert nested(ingest, host_id) == {(a, 0): None, (b, 0): (a, 0), (c, 0): (a, 0)}


def test_a_cause_in_a_session_of_another_host_does_not_resolve(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    other_id, other_token = ingest.enrolled()
    a, b = sid(), sid()
    assert ingest.send(other_token, ingest.batch(other_id, [session([event(0)], a)])).status_code == 202
    data = ingest.batch(host_id, [session([event(0, "shell_c", "echo", cause={"session_id": a, "seq": 0})], b)])
    response = ingest.send(token, data)
    assert response.json()["unresolved_causes"] == 1
    assert nested(ingest, host_id) == {(b, 0): None}


@pytest.mark.parametrize(("execs", "resolves"), [(31, True), (32, False)])
def test_the_walk_up_the_causes_stops_after_32_hops(ingest: Ingest, execs: int, resolves: bool) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [event(0, text="./run.sh")]
    events += [event(n, "exec", "/bin/sh", cause={"seq": n - 1}, is_shell=True) for n in range(1, execs + 1)]
    events.append(event(execs + 1, "shell_c", "echo hi", cause={"seq": execs}))
    assert ingest.send(token, ingest.batch(host_id, [session(events, s)])).status_code == 202
    assert nested(ingest, host_id)[(s, execs + 1)] == ((s, 0) if resolves else None)


def test_a_same_session_cause_cycle_is_422_and_stores_nothing(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    events = [
        event(0, "exec", "/bin/sh", cause={"seq": 1}, is_shell=True),
        event(1, "exec", "/bin/sh", cause={"seq": 0}),
    ]
    response = ingest.send(token, ingest.batch(host_id, [session(events)]))
    assert (response.status_code, response.json()) == (422, {"error": "invalid_body"})
    assert stored_events(ingest, host_id) == {}


def test_a_scrubber_version_mismatch_stores_unscored_rows(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    events = [event(0, text="ls"), event(1, "shell_c", "echo hi"), event(2, "exec", "/bin/ls", is_shell=False)]
    data = ingest.batch(host_id, [session(events, s)], scrubber_version="other-v9")
    response = ingest.send(token, data)
    assert response.status_code == 202
    assert response.json()["unscored"] == {UNSCORED: 2}
    statuses = {key[1]: row["status"] for key, row in stored_events(ingest, host_id).items()}
    assert statuses == {0: "unscored", 1: "unscored", 2: "ok"}
    scores = ingest.q(
        "SELECT e.seq, sc.status, sc.reason FROM scores sc JOIN events e ON e.id = sc.event_id"
        " JOIN sessions s ON s.id = e.session_pk WHERE s.host_id = :h ORDER BY e.seq",
        h=host_id,
    )
    assert [(r.seq, r.status, r.reason) for r in scores] == [(0, "unscored", UNSCORED), (1, "unscored", UNSCORED)]


def count_everywhere(ingest: Ingest, needle: str) -> dict[str, int]:
    """Rows of every table whose text form contains `needle`, empty when it is nowhere in the database."""
    tables = [r[0] for r in ingest.q("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")]
    found = {}
    for table in tables:
        count = ingest.q(f'SELECT count(*) FROM "{table}" x WHERE x::text LIKE :p', p=f"%{needle}%")[0][0]
        if count:
            found[table] = count
    return found


def test_a_late_redaction_is_quarantined_and_the_secret_is_nowhere_in_the_database(ingest: Ingest) -> None:
    host_id, token = ingest.enrolled()
    s = sid()
    leaked = f"export AWS_ACCESS_KEY_ID={SECRET}"
    clean = "export AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key>"
    events = [event(0, text=leaked), event(1, text=clean), event(2, text="ls")]
    response = ingest.send(token, ingest.batch(host_id, [session(events, s)]))
    assert response.status_code == 202
    body = response.json()
    assert SECRET not in response.text
    assert [(q["session_id"], q["seq"]) for q in body["quarantined"]] == [(s, 0)]
    assert body["quarantined"][0]["kinds"]
    assert body["unscored"] == {"late_redaction": 1}
    rows = stored_events(ingest, host_id)
    assert [rows[(s, n)]["status"] for n in range(3)] == ["quarantined", "ok", "ok"]
    assert "<REDACTED:" in rows[(s, 0)]["text"]
    assert count_everywhere(ingest, SECRET) == {}
    assert ingest.q("SELECT late_redactions FROM hosts WHERE id = :h", h=host_id)[0][0] == 1
    assert (
        ingest.q("SELECT count(*) FROM audit_log WHERE action = 'ingest.quarantined' AND actor_id = :h", h=host_id)[0][
            0
        ]
        == 1
    )
    reasons = ingest.q(
        "SELECT sc.reason FROM scores sc JOIN events e ON e.id = sc.event_id JOIN sessions s ON s.id = e.session_pk"
        " WHERE s.host_id = :h AND e.seq = 0",
        h=host_id,
    )
    assert [r.reason for r in reasons] == ["late_redaction"]


def test_a_scrub_timeout_quarantines_the_event_without_storing_its_text(ingest_tiny_budget: Ingest) -> None:
    ingest = ingest_tiny_budget
    host_id, token = ingest.enrolled()
    s = sid()
    marker = "timeout-marker-command --flag"
    response = ingest.send(
        token, ingest.batch(host_id, [session([event(0, text=marker), event(1, "exec", marker)], s)])
    )
    assert response.status_code == 202
    body = response.json()
    assert [q["kinds"] for q in body["quarantined"]] == [["scrub_timeout"], ["scrub_timeout"]]
    assert body["unscored"] == {"scrub_timeout": 1}  # only the typed line would have been scored
    rows = stored_events(ingest, host_id)
    assert {row["text"] for row in rows.values()} == {store.TIMEOUT_TEXT}
    assert {row["status"] for row in rows.values()} == {"quarantined"}
    assert count_everywhere(ingest, "timeout-marker") == {}


def test_the_worker_still_cannot_read_what_ingest_wrote(ingest: Ingest, migrated: Cluster) -> None:
    host_id, token = ingest.enrolled()
    assert ingest.send(token, ingest.batch(host_id, [session([event(0)])])).status_code == 202
    for table in ("event_context", "session_context", "ingest_batches", "host_tokens", "enrollment_tokens"):
        with migrated.connect(WORKER) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(f"SELECT 1 FROM {table}")
    with migrated.connect(WORKER) as conn:
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] > 0  # ty: ignore[not-subscriptable]


def test_no_log_record_carries_a_token_or_command_text(ingest: Ingest, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    host_id, enrollment = ingest.host()
    marker = "canary-command-text --xyzzy"
    leaked = f"echo {SECRET} {marker}"
    enrolled = ingest.enroll(enrollment).json()["host_token"]
    rotated = ingest.rotate(enrolled).json()["host_token"]
    ingest.config(rotated)
    data = ingest.batch(host_id, [session([event(0, text=leaked), event(1, text=marker)])])
    assert ingest.send(rotated, data).status_code == 202
    assert ingest.send(rotated, data, gzipped=True).status_code == 200
    ingest.send(rotated, {**data, "host_id": str(uuid.uuid4())})  # a mismatch
    ingest.send(rotated, {**data, "sessions": "x"})  # a bad body
    ingest.send(enrolled, data)  # a replaced token, now in grace
    ingest.config(enrollment)  # a bad token
    assert caplog.records
    everything = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    for token in (enrollment, enrolled, rotated):
        assert token not in everything
        assert token.partition(".")[2] not in everything
    for text in (SECRET, marker, "canary"):
        assert text not in everything
