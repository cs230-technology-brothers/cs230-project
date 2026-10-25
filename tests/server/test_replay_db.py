"""The replay client against the real ingest app and a real Postgres, through its injectable transport."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rogue_data import scrub_load
from rogue_sensor import replay
from rogue_sensor.client import Response
from rogue_sensor.state import State

from .ingest_util import Ingest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "replay_sessions.jsonl"
URL = "http://localhost:8080"
EVENTS, SESSIONS = 13, 3
SECRETS = ("AKIAIOSFODNN7EXAMPLE", "correcthorsebattery", "abcdef0123456789abcdef0123456789")


class AppTransport:
    """Sends the client's requests to the FastAPI app in-process, and records (method, path)."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
        assert url.startswith(URL)
        path = url.removeprefix(URL)
        self.calls.append((method, path))
        reply = self.client.request(method, path, content=body, headers=dict(headers))
        return Response(reply.status_code, {k.lower(): v for k, v in reply.headers.items()}, reply.content)

    def count(self, path: str) -> int:
        return sum(1 for _, p in self.calls if p == path)


def run_replay(
    ingest: Ingest, state_dir: Path, enroll_token: str | None, *extra: str
) -> tuple[replay.Summary, AppTransport]:
    args = replay.parser().parse_args([str(FIXTURE), "--url", URL, "--state-dir", str(state_dir), *extra])
    transport = AppTransport(ingest.client)
    environ = {replay.ENROLL_ENV: enroll_token} if enroll_token else {}
    summary = replay.run(
        args,
        scrubber=scrub_load.load(allow_stub=True),
        transport=transport,
        sleep=lambda _seconds: None,
        environ=environ,
        log=lambda _message: None,
    )
    return summary, transport


def stored(ingest: Ingest, host_id: str) -> list[Any]:
    return ingest.q(
        "SELECT s.session_id, e.seq, e.kind, e.text, e.status, e.redactions FROM events e"
        " JOIN sessions s ON s.id = e.session_pk WHERE s.host_id = :h ORDER BY s.session_id, e.seq",
        h=host_id,
    )


@pytest.fixture
def replay_host(ingest: Ingest) -> tuple[str, str]:
    return ingest.host(kind="replay")


def host_id_of(state_dir: Path) -> str:
    host = State(state_dir).load_host()
    assert host is not None
    return host["host_id"]


def test_enroll_and_ship_the_fixture(ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path) -> None:
    expected_host, enroll_token = replay_host
    state_dir = tmp_path / "state"
    summary, transport = run_replay(ingest, state_dir, enroll_token)
    assert (summary.sessions, summary.events) == (SESSIONS, EVENTS)
    assert (summary.batches, summary.accepted, summary.duplicates) == (1, EVENTS, 0)
    assert (summary.server_quarantined, summary.quarantined_batches, summary.unresolved_causes) == (0, 0, 0)
    assert not summary.unscored
    assert transport.count("/api/v1/ingest/enroll") == 1
    assert host_id_of(state_dir) == expected_host

    rows = stored(ingest, expected_host)
    assert len(rows) == EVENTS
    assert {r.status for r in rows} == {"ok"}
    kinds = sorted(r.kind for r in rows)
    assert kinds == sorted(["typed_line"] * 6 + ["shell_c"] * 5 + ["exec"] * 2)
    assert not any(secret in r.text for r in rows for secret in SECRETS)
    assert sum(1 for r in rows if "<REDACTED:" in r.text) == 3
    assert {k for r in rows for k in (r.redactions or {})} == {
        "aws_access_key",
        "credential_assignment",
        "bearer_token",
    }

    [(n_sessions,)] = ingest.q("SELECT count(*) FROM sessions WHERE host_id = :h", h=expected_host)
    assert n_sessions == SESSIONS
    [(n_jobs,)] = ingest.q(
        "SELECT count(*) FROM jobs j JOIN sessions s ON j.key = s.id::text"
        " WHERE j.kind = 'score_session' AND s.host_id = :h AND j.state = 'queued'",
        h=expected_host,
    )
    assert n_jobs == SESSIONS
    # The only on-disk copy of the secrets would be a pending or quarantined body: none are left behind.
    assert list((state_dir / "pending").iterdir()) == []
    assert list((state_dir / "quarantine").iterdir()) == []


def test_a_second_run_reuses_the_token_and_counts_duplicates(
    ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path
) -> None:
    host_id, enroll_token = replay_host
    state_dir = tmp_path / "state"
    run_replay(ingest, state_dir, enroll_token)
    token_before = json.loads((state_dir / "host.json").read_bytes())["host_token"]

    summary, transport = run_replay(ingest, state_dir, None)  # no enrollment token any more
    assert transport.count("/api/v1/ingest/enroll") == 0
    assert (summary.accepted, summary.duplicates) == (0, EVENTS)
    assert json.loads((state_dir / "host.json").read_bytes())["host_token"] == token_before
    assert len(stored(ingest, host_id)) == EVENTS
    [(n_sessions,)] = ingest.q("SELECT count(*) FROM sessions WHERE host_id = :h", h=host_id)
    assert n_sessions == SESSIONS


def test_a_used_enrollment_token_is_not_needed_and_a_wrong_one_is_refused(
    ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path
) -> None:
    _, enroll_token = replay_host
    run_replay(ingest, tmp_path / "one", enroll_token)
    with pytest.raises(replay.ClientError, match="enrollment refused"):
        run_replay(ingest, tmp_path / "two", enroll_token)  # single use


def test_rotation_swaps_the_token_and_keeps_the_batches_flowing(
    ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path
) -> None:
    host_id, enroll_token = replay_host
    state_dir = tmp_path / "state"
    run_replay(ingest, state_dir, enroll_token)
    state = State(state_dir)
    host = state.load_host()
    assert host is not None
    old_token = host["host_token"]
    state.save_host({**host, "rotate_after": "2020-01-01T00:00:00Z"})

    summary, transport = run_replay(ingest, state_dir, None)
    assert transport.count("/api/v1/ingest/token/rotate") == 1
    assert (summary.accepted, summary.duplicates) == (0, EVENTS)
    rotated = state.load_host()
    assert rotated is not None
    assert rotated["host_token"] != old_token
    assert rotated["pending_rotation_id"] is None
    assert rotated["rotate_after"] > "2026"
    assert host_id_of(state_dir) == host_id

    again, transport = run_replay(ingest, state_dir, None)  # the new token is not due
    assert transport.count("/api/v1/ingest/token/rotate") == 0
    assert again.duplicates == EVENTS
    # Using the predecessor after its successor was used is the theft signal (ADR 0005): rejected.
    assert ingest.config(old_token).status_code == 401


def test_a_crash_after_saving_the_rotation_id_retries_with_the_same_id(
    ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path
) -> None:
    _, enroll_token = replay_host
    state_dir = tmp_path / "state"
    run_replay(ingest, state_dir, enroll_token)
    state = State(state_dir)
    host = state.load_host()
    assert host is not None
    state.save_host({**host, "rotate_after": "2020-01-01T00:00:00Z", "pending_rotation_id": "rot-crashed-0001"})
    # The server got that rotation before the client died; the retry with the same id is the allowed crash recovery.
    first = ingest.rotate(host["host_token"], "rot-crashed-0001").json()["host_token"]

    run_replay(ingest, state_dir, None)
    after = state.load_host()
    assert after is not None
    assert after["host_token"] != first  # the unused successor was revoked and a fresh token issued
    assert after["pending_rotation_id"] is None
    assert ingest.config(first).status_code == 401
    assert ingest.config(after["host_token"]).status_code == 200


def test_the_state_files_are_private_and_hold_no_text(
    ingest: Ingest, replay_host: tuple[str, str], tmp_path: Path
) -> None:
    _, enroll_token = replay_host
    state_dir = tmp_path / "state"
    run_replay(ingest, state_dir, enroll_token)
    assert state_dir.stat().st_mode & 0o777 == 0o700
    for path in state_dir.rglob("*"):
        assert path.stat().st_mode & 0o077 == 0, path
        if path.is_file():
            data = path.read_bytes()
            assert not any(secret.encode() in data for secret in SECRETS)
