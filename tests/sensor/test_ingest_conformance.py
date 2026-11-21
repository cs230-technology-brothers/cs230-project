"""What the agent and the replay client send is what the server's ingest schema accepts (architecture.md section 4).

`rogue_server.api.ingest.schema` is the source of truth: every batch built here goes through `Batch` as the server
validates it (strict, `extra="forbid"`, 16 KiB text, 256-byte context strings, 100 sessions and 1000 events per batch,
no time more than a day ahead of the server clock). A schema violation rejects the whole batch with 422, so one bad
event would cost a thousand good ones.
"""

import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from rogue_data.scrub import SCRUBBER_VERSION, scrub
from rogue_sensor import replay
from rogue_sensor.agent import Agent, AgentState, Shipper
from rogue_sensor.build import FUTURE_MARGIN, MAX_FUTURE, Builder, Limits, clamp_future, encode, future_ceiling
from rogue_sensor.client import ROTATION_ID_RE, Ingest
from rogue_sensor.inputs import InputError, ReplayEvent, ReplaySession
from rogue_sensor.pipeline import NS
from rogue_sensor.spool import Spool
from rogue_server.api.ingest import schema

from .test_agent import ENROLL_TOKEN, HOST, Server, config, enrolled, reply
from .test_pipeline import CANARY, Sim, hello, human_login

BIG = 40 * 1024  # well past the 16 KiB text limit and the kernel's own bounds


def validate(body: bytes) -> schema.Batch:
    """The server's check of a stored gzip body."""
    return schema.Batch.model_validate_json(gzip.decompress(body))


def shipper(spool: Spool) -> Shipper:
    ship = Shipper(cast(Agent, SimpleNamespace(host_id=HOST, scrubber_version=SCRUBBER_VERSION)))  # make() reads two
    ship.spool = spool
    return ship


def form(spool: Spool, ship: Shipper, ceiling: datetime | None = None) -> list[bytes]:
    bodies = []
    while True:
        pending = spool.form_batch(
            lambda sessions: ship.make(sessions, ceiling),
            max_events=schema.MAX_EVENTS,
            max_sessions=schema.MAX_SESSIONS,
            max_bytes=Limits().max_inflated_bytes - 2048,
        )
        if pending is None:
            return bodies
        bodies.append(pending[1])
        spool.drop_batch(pending[0])


def test_oversized_lines_commands_and_names_still_make_a_valid_batch(tmp_path: Path) -> None:
    sim = Sim()
    human_login(sim)
    secret_line = f"export AWS_ACCESS_KEY_ID={CANARY} " + "x " * 12_000  # 24 KB: under the 64 KiB line buffer
    sim.type(100, secret_line)
    sim.exec(110, ["bash", "-c", "echo " + "é" * BIG], parent=100, tty=True)
    sim.exec(111, ["curl", "-H", "X-Data: " + "a" * BIG, "https://example.test"], parent=100, tty=True)
    sim.exec(112, ["/usr/bin/" + "n" * 600], parent=100, tty=True)  # a long name becomes comm and parent_comm
    sim.exec(113, ["ls"], parent=112, tty=True)
    spool = Spool(tmp_path / "spool.db")
    spool.commit(**sim.p.drain())
    bodies = form(spool, shipper(spool))
    assert len(bodies) == 1
    batch = validate(bodies[0])
    events = [event for session in batch.sessions for event in session.events]
    assert {event.kind for event in events} == {"exec", "typed_line", "shell_c"}
    for event in events:
        assert len(event.text.encode()) <= schema.MAX_TEXT_BYTES
        assert len(event.context.comm.encode()) <= schema.MAX_CONTEXT_BYTES
        assert len(event.context.parent_comm.encode()) <= schema.MAX_CONTEXT_BYTES
    for session in batch.sessions:
        assert len(session.context.anchor_comm.encode()) <= schema.MAX_CONTEXT_BYTES
    typed = next(event for event in events if event.kind == "typed_line")
    assert typed.truncated and typed.redactions == {"aws_access_key": 1} and CANARY not in typed.text
    shell_c = next(event for event in events if event.kind == "shell_c")
    assert shell_c.truncated and shell_c.text == "echo"  # the cut token is dropped whole (ADR 0003)
    child = next(event for event in events if event.context.parent_comm.startswith("nnn"))
    assert child.context.comm == "ls"


def test_more_sessions_and_events_than_one_batch_holds_split_into_valid_batches(tmp_path: Path) -> None:
    sim = Sim()
    for n in range(150):  # 150 logins, 10 commands each: over both the session and the event limit
        leader = 1000 + n * 20
        sim.exec(leader, ["-bash"], parent=1, tty=True, sid=leader)
        for i in range(10):
            sim.type(leader, f"echo {n} {i}")
    spool = Spool(tmp_path / "spool.db", max_events=10_000)
    spool.commit(**sim.p.drain())
    bodies = form(spool, shipper(spool))
    batches = [validate(body) for body in bodies]
    assert len(batches) > 1
    assert all(len(b.sessions) <= schema.MAX_SESSIONS for b in batches)
    assert all(sum(len(s.events) for s in b.sessions) <= schema.MAX_EVENTS for b in batches)
    assert sum(len(s.events) for b in batches for s in b.sessions) == 150 * 11


def test_a_host_clock_days_ahead_is_capped_below_the_servers_bound(tmp_path: Path) -> None:
    sim = Sim()
    ahead = datetime.now(UTC) + timedelta(days=3)
    sim.p.process({**hello(), "clock": {"boot_ns": 0, "realtime_ns": int(ahead.timestamp()) * NS}})
    human_login(sim)
    sim.type(100, "ls")
    sim.exit(100)
    drained = sim.p.drain()
    spool = Spool(tmp_path / "spool.db")
    spool.commit(**drained)
    ship = shipper(spool)
    unclamped = spool.form_batch(ship.make, max_events=1000, max_sessions=100, max_bytes=1 << 20)
    assert unclamped is not None
    with pytest.raises(ValidationError, match="timestamp in the future"):
        validate(unclamped[1])  # what a 422 would quarantine

    spool2 = Spool(tmp_path / "spool2.db")
    spool2.commit(**drained)
    ship2 = shipper(spool2)
    server_now = datetime.now(UTC)
    batch = validate(form(spool2, ship2, future_ceiling(server_now))[0])
    ceiling = server_now + MAX_FUTURE - FUTURE_MARGIN
    times = [t for s in batch.sessions for t in (s.started_at, s.ended_at, *(e.ts for e in s.events)) if t]
    assert times and all(t <= ceiling for t in times)
    assert ship2.future_clamped == len(times)


def test_times_within_the_bound_are_left_alone() -> None:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    session = {"started_at": "2026-11-01T00:00:00.000000Z", "events": [{"ts": "2026-11-01T22:59:59.000000Z"}]}
    assert clamp_future([session], future_ceiling(now)) == 0
    assert session["events"][0]["ts"] == "2026-11-01T22:59:59.000000Z"


def test_the_agent_learns_the_server_clock_from_live_replies(tmp_path: Path) -> None:
    enrolled(tmp_path)
    local = datetime(2026, 11, 20, tzinfo=UTC)
    server_time = "2026-11-17T12:00:00.000000Z"  # the host runs 2.5 days fast
    server = Server(
        {
            "/api/v1/ingest/config": reply(200, {**config(), "server_time": server_time}),
            "/api/v1/ingest/batches": reply(202, {"accepted": 0, "server_time": "2026-11-17T12:00:05.000000Z"}),
        }
    )
    ingest = Ingest("http://localhost:8080", AgentState(tmp_path), transport=server, now=lambda: local)
    assert ingest.server_now() == local  # nothing seen yet: our own clock
    ingest.fetch_config()
    assert ingest.server_now() == datetime(2026, 11, 17, 12, tzinfo=UTC)
    spool = Spool(tmp_path / "spool.db")
    ingest.state = AgentState(tmp_path, spool)
    ingest.send_batch("b", b"")
    assert ingest.server_now() == datetime(2026, 11, 17, 12, 0, 5, tzinfo=UTC)


def test_a_cached_config_does_not_set_the_server_clock(tmp_path: Path) -> None:
    enrolled(tmp_path)
    AgentState(tmp_path).save_config({**config(), "server_time": "2020-01-01T00:00:00Z"})
    server = Server({"/api/v1/ingest/config": OSError("down")})
    ingest = Ingest(
        "http://localhost:8080", AgentState(tmp_path), transport=server, max_attempts=1, sleep=lambda _s: None
    )
    ingest.fetch_config()
    assert ingest.server_offset is None


def builder(limits: Limits | None = None) -> Builder:
    return Builder(
        host_id=HOST,
        sensor_version="0.1.0",
        scrubber_version=SCRUBBER_VERSION,
        scrub=scrub,
        hmac_key="k" * 32,
        limits=limits or Limits(),
        now=datetime.now(UTC),
        spacing=1.0,
    )


def test_replay_batches_validate_and_respect_the_limits() -> None:
    sessions = []
    for n in range(250):
        events = [ReplayEvent(seq=i, kind="typed_line", text=f"echo {n} {i}") for i in range(9)]
        events.append(ReplayEvent(seq=9, kind="shell_c", text="x" * BIG, cause_seq=8))
        events.append(ReplayEvent(seq=10, kind="exec", text="ls", cause_seq=9, is_shell=False))
        sessions.append(ReplaySession(key=f"jsonl/s{n}", uid=1000, user="alice", events=events))
    batches = [validate(encode(batch)) for batch in builder().batches(sessions)]
    assert len(batches) >= 3
    assert all(len(b.sessions) <= schema.MAX_SESSIONS for b in batches)
    assert all(sum(len(s.events) for s in b.sessions) <= schema.MAX_EVENTS for b in batches)
    assert sum(len(s.events) for b in batches for s in b.sessions) == 250 * 11
    big = [e for b in batches for s in b.sessions for e in s.events if e.kind == "shell_c"]
    assert all(e.truncated and len(e.text.encode()) <= schema.MAX_TEXT_BYTES for e in big)


def test_replay_refuses_input_stamped_more_than_a_day_ahead(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    ahead = (datetime.now(UTC) + timedelta(days=2)).isoformat()
    path.write_text(json.dumps({"session": "s", "kind": "typed_line", "text": "ls", "ts": ahead}) + "\n")
    server = Server(
        {
            "/api/v1/ingest/enroll": reply(
                200,
                {
                    "host_id": HOST,
                    "host_token": "rgh_" + "A" * 12 + "." + "b" * 43,
                    "expires_at": "2099-01-01T00:00:00Z",
                    "rotate_after": "2098-01-01T00:00:00Z",
                },
            ),
            "/api/v1/ingest/config": reply(200, {**config(), "server_time": datetime.now(UTC).isoformat()}),
            "/api/v1/ingest/batches": reply(202, {}),
        }
    )
    args = replay.parser().parse_args(
        [str(path), "--url", "http://localhost:8080", "--state-dir", str(tmp_path / "state")]
    )
    with pytest.raises(InputError, match="more than a day ahead"):
        replay.run(args, transport=server, environ={replay.ENROLL_ENV: ENROLL_TOKEN}, sleep=lambda _s: None)
    assert server.bodies("/batches") == []


def test_enroll_and_rotate_bodies_match_the_server_models(tmp_path: Path) -> None:
    issued: dict[str, Any] = {
        "host_id": HOST,
        "host_token": "rgh_" + "A" * 12 + "." + "b" * 43,
        "expires_at": "2099-01-01T00:00:00Z",
        "rotate_after": "2000-01-01T00:00:00Z",
    }
    server = Server(
        {
            "/api/v1/ingest/enroll": reply(200, issued),
            "/api/v1/ingest/token/rotate": reply(200, issued),
            "/api/v1/ingest/config": reply(200, config()),
        }
    )
    state = AgentState(tmp_path)
    state.open()
    ingest = Ingest("http://localhost:8080", state, transport=server)
    ingest.enroll(ENROLL_TOKEN, "0.1.0+g089fa5c")
    assert ingest.rotation_due()
    ingest.rotate()
    (enroll_body,) = server.bodies("/enroll")
    (rotate_body,) = server.bodies("/rotate")
    schema.EnrollRequest.model_validate_json(enroll_body)
    schema.RotateRequest.model_validate_json(rotate_body)
    assert ROTATION_ID_RE.pattern == schema.RotateRequest.model_fields["rotation_id"].metadata[0].pattern


def test_the_client_limits_match_the_server_schema() -> None:
    limits = Limits()
    assert limits.max_text_bytes == schema.MAX_TEXT_BYTES
    assert limits.max_context_bytes == schema.MAX_CONTEXT_BYTES
    assert limits.max_events == schema.MAX_EVENTS
    assert limits.max_sessions == schema.MAX_SESSIONS
    assert set(schema.CaptureStats.model_fields) == {"lost", "dropped", "truncated", "commands_without_text"}
