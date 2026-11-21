"""The replay client's state directory, auth handling, retry policy, quarantine and CLI (fake transport, no server)."""

import gzip
import json
import os
import stat
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from rogue_data import scrub_load, scrub_stub
from rogue_sensor import replay
from rogue_sensor.client import (
    ClientError,
    Ingest,
    ReenrollRequiredError,
    Response,
    check_url,
    retry_after_seconds,
)
from rogue_sensor.state import State, StateError, write_private

HOST_TOKEN = "rgh_" + "A" * 12 + "." + "b" * 43
ENROLL_TOKEN = "rge_" + "C" * 12 + "." + "d" * 43
NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)


class Script:
    """A fake transport: answers from a list (an exception in it is raised) and records every request."""

    def __init__(self, *answers: Response | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str, Mapping[str, str], bytes | None]] = []

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
        self.calls.append((method, url, dict(headers), body))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def reply(status: int = 200, body: Any = None, **headers: str) -> Response:
    return Response(status, {k.replace("_", "-"): v for k, v in headers.items()}, json.dumps(body or {}).encode())


def host_file(**extra: Any) -> dict[str, Any]:
    return {
        "url": "http://localhost:8080",
        "host_id": "00000000-0000-0000-0000-000000000007",
        "host_token": HOST_TOKEN,
        "expires_at": "2027-01-01T00:00:00Z",
        "rotate_after": "2026-12-01T00:00:00Z",
        "pending_rotation_id": None,
        **extra,
    }


def make(
    tmp_path: Path, transport: Script, *, host: dict[str, Any] | None = None, seed: int = 1
) -> tuple[Ingest, list[float]]:
    state = State(tmp_path / "state")
    state.open()
    if host is not None:
        state.save_host(host)
    sleeps: list[float] = []
    ingest = Ingest(
        "http://localhost:8080",
        state,
        transport=transport,
        sleep=sleeps.append,
        now=lambda: NOW,
        seed=seed,
    )
    return ingest, sleeps


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# -- state directory ------------------------------------------------------------------------------------------------


def test_the_state_directory_is_0700_and_its_files_0600_whatever_the_umask(tmp_path: Path) -> None:
    old = os.umask(0)
    try:
        state = State(tmp_path / "a" / "state")
        state.open()
        state.save_host(host_file())
        state.save_config({"limits": {}})
        state.save_pending("b1", b"x")
        state.quarantine("b2", 422, "invalid_body", sessions=1, events=2)
    finally:
        os.umask(old)
    for directory in (state.root, state.pending_dir, state.quarantine_dir):
        assert mode(directory) == 0o700
    for file in (*state.root.glob("*.json"), *state.pending_dir.iterdir(), *state.quarantine_dir.iterdir()):
        assert mode(file) == 0o600, file


def test_an_existing_directory_with_group_or_other_access_is_refused_and_left_alone(tmp_path: Path) -> None:
    for loose in (0o755, 0o750, 0o701, 0o770):
        root = tmp_path / f"state{loose:o}"
        root.mkdir()
        root.chmod(loose)
        with pytest.raises(StateError, match="group or others"):
            State(root).open()
        assert mode(root) == loose  # never tightened behind the user's back
        assert list(root.iterdir()) == []


def test_an_existing_private_directory_is_used_as_it_is(tmp_path: Path) -> None:
    root = tmp_path / "state"
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    (root / "mine.txt").write_text("keep")
    State(root).open()
    assert mode(root) == 0o700
    assert (root / "mine.txt").read_text() == "keep"


def test_an_existing_directory_with_loose_subdirectories_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "state"
    root.mkdir(mode=0o700)
    (root / "pending").mkdir()
    (root / "pending").chmod(0o755)
    with pytest.raises(StateError, match="group or others"):
        State(root).open()


def test_a_new_directory_is_created_0700_whatever_the_umask(tmp_path: Path) -> None:
    old = os.umask(0)
    try:
        State(tmp_path / "x" / "y" / "state").open()
    finally:
        os.umask(old)
    assert mode(tmp_path / "x" / "y" / "state") == 0o700


def test_a_symlinked_state_directory_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(StateError, match="symlink"):
        State(link).open()
    assert list(real.iterdir()) == []


def test_a_symlinked_subdirectory_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "state"
    root.mkdir(mode=0o700)
    target = tmp_path / "elsewhere"
    target.mkdir(mode=0o700)
    (root / "pending").symlink_to(target)
    with pytest.raises(StateError, match="symlink"):
        State(root).open()


def test_a_file_in_place_of_the_directory_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "state"
    path.write_text("x")
    with pytest.raises(StateError):
        State(path).open()


def test_a_directory_of_another_user_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "state"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(root).st_uid + 1)
    with pytest.raises(StateError, match="another user"):
        State(root).open()


def test_an_atomic_write_fsyncs_the_directory_after_the_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("fsync-dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync-file")
        real_fsync(fd)

    def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    write_private(tmp_path / "f.json", b"x")
    assert events == ["fsync-file", "replace", "fsync-dir"]


def test_a_write_leaves_no_temp_file_and_replaces_atomically(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    write_private(path, b"one")
    write_private(path, b"two")
    assert path.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


def test_quarantine_keeps_the_reason_and_counts_never_the_text(tmp_path: Path) -> None:
    state = State(tmp_path / "state")
    state.open()
    state.save_pending("b1", gzip.compress(b'{"sessions": [{"events": [{"text": "SECRETTEXT"}]}]}'))
    state.quarantine("b1", 422, "invalid_body", sessions=1, events=1)
    assert state.pending() == []
    [record] = state.quarantine_dir.iterdir()
    data = json.loads(record.read_text())
    assert (data["code"], data["status"], data["events"]) == ("invalid_body", 422, 1)
    assert "SECRETTEXT" not in record.read_text()


def test_the_quarantine_is_capped(tmp_path: Path) -> None:
    state = State(tmp_path / "state")
    state.open()
    for n in range(25):
        state.quarantine(f"b{n:02d}", 400, "invalid_body", sessions=0, events=0)
    assert len(list(state.quarantine_dir.iterdir())) == 20


# -- the enrollment token never goes through argv -------------------------------------------------------------------


def test_the_cli_has_no_option_that_takes_the_token(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["x.jsonl", "--enroll-token", ENROLL_TOKEN], ["x.jsonl", "--enroll", ENROLL_TOKEN]):
        with pytest.raises(SystemExit) as exit_info:
            replay.parser().parse_args(argv)
        assert exit_info.value.code == 2
    assert ENROLL_TOKEN not in capsys.readouterr().out
    options = {opt for action in replay.parser()._actions for opt in action.option_strings}
    assert "--enroll-token-file" in options
    assert not {o for o in options if o.startswith("--enroll-token") and o != "--enroll-token-file"}


def test_the_token_comes_from_a_file_or_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "token"
    path.write_text(ENROLL_TOKEN + "\n")
    path.chmod(0o600)
    assert replay.read_enroll_token(path, {}) == ENROLL_TOKEN
    assert replay.read_enroll_token(None, {"ROGUE_ENROLL_TOKEN": f" {ENROLL_TOKEN} "}) == ENROLL_TOKEN
    with pytest.raises(ClientError, match="not enrolled"):
        replay.read_enroll_token(None, {})
    with pytest.raises(ClientError, match="must start with rge_") as error:
        replay.read_enroll_token(None, {"ROGUE_ENROLL_TOKEN": HOST_TOKEN})
    assert HOST_TOKEN not in str(error.value)


def test_a_readable_token_file_gets_a_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "token"
    path.write_text(ENROLL_TOKEN)
    path.chmod(0o644)
    replay.read_enroll_token(path, {})
    assert "readable by others" in capsys.readouterr().err


def test_the_stub_must_be_allowed_and_a_missing_scrubber_exits_with_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def refuse(*, allow_stub: bool) -> Any:
        raise scrub_load.ScrubberUnavailableError("rogue_data.scrub is not importable")

    monkeypatch.setattr(replay, "load", refuse)
    assert replay.main([str(tmp_path / "x.jsonl")]) == replay.EXIT_USAGE
    assert "--allow-stub" in capsys.readouterr().err


# -- URL rule -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://[::1]:8080",
        "http://x.localhost",
        "https://rogue.example",
    ],
)
def test_allowed_urls(url: str) -> None:
    assert check_url(url).startswith(url.split("//")[0])


@pytest.mark.parametrize(
    "url",
    [
        "http://rogue.example",
        "http://10.0.0.5:8080",
        "http://proxy:8080",
        "ftp://localhost",
        "http://u:p@localhost",
        "http://localhost/api",
        "localhost:8080",
    ],
)
def test_refused_urls(url: str) -> None:
    with pytest.raises(ClientError):
        check_url(url)


def test_plain_http_to_another_host_needs_the_explicit_flag() -> None:
    assert check_url("http://proxy:8080", allow_insecure_http=True) == "http://proxy:8080"


# -- retry policy ---------------------------------------------------------------------------------------------------


def test_retry_after_is_honoured_for_429_and_503_and_capped() -> None:
    assert retry_after_seconds("7") == 7.0
    assert retry_after_seconds(None) == 1.0
    assert retry_after_seconds("soon") == 1.0
    assert retry_after_seconds("99999") == 300.0
    assert retry_after_seconds("-5") == 0.0
    assert retry_after_seconds("0") == 0.0
    assert retry_after_seconds("300") == 300.0


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity", "-Infinity", "", "1e999"])
def test_a_non_finite_retry_after_falls_back_to_one_second_and_never_reaches_sleep(value: str) -> None:
    assert retry_after_seconds(value) == 1.0


def test_a_nan_retry_after_does_not_crash_the_client(tmp_path: Path) -> None:
    script = Script(reply(429, retry_after="nan"), reply(200, {"ok": True}))
    ingest, sleeps = make(tmp_path, script, host=host_file())
    outcome, _ = ingest.send_batch("00000000-0000-0000-0000-0000000000aa", b"x")
    assert outcome != "quarantined"
    assert sleeps == [1.0]


def test_429_and_503_wait_the_retry_after_then_resend(tmp_path: Path) -> None:
    script = Script(reply(429, retry_after="7"), reply(503), reply(200, {"ok": True}))
    ingest, sleeps = make(tmp_path, script, host=host_file())
    assert ingest.request("GET", "/x", HOST_TOKEN).status == 200
    assert sleeps == [7.0, 1.0]
    assert len(script.calls) == 3


def test_5xx_and_network_errors_back_off_exponentially_with_seeded_jitter(tmp_path: Path) -> None:
    def waits(seed: int) -> list[float]:
        script = Script(reply(500), OSError("down"), reply(502), reply(500), reply(200))
        ingest, sleeps = make(tmp_path / str(seed), script, host=host_file(), seed=seed)
        assert ingest.request("GET", "/x", HOST_TOKEN).status == 200
        return sleeps

    first = waits(1)
    assert first == waits(1)  # the same seed gives the same delays
    assert first != waits(2)
    assert all(0 <= delay <= 2**n for n, delay in enumerate(first))  # full jitter below base * 2**attempt


def test_the_backoff_is_capped(tmp_path: Path) -> None:
    ingest, _ = make(tmp_path, Script(), host=host_file())
    assert max(ingest._backoff(40) for _ in range(50)) <= 300.0


def test_the_client_gives_up_after_max_attempts_without_losing_the_batch(tmp_path: Path) -> None:
    script = Script(*[reply(500) for _ in range(8)])
    ingest, sleeps = make(tmp_path, script, host=host_file())
    ingest.state.save_pending("b1", b"body")
    with pytest.raises(ClientError, match="failed after 8 attempts"):
        ingest.send_batch("b1", b"body")
    assert len(sleeps) == 8
    assert [bid for bid, _ in ingest.state.pending()] == ["b1"]


def test_every_retry_sends_the_same_bytes_and_batch_id(tmp_path: Path) -> None:
    script = Script(reply(503, retry_after="1"), OSError("reset"), reply(202, {"accepted": 3}))
    ingest, _ = make(tmp_path, script, host=host_file())
    body = gzip.compress(b'{"batch_id": "x", "sessions": []}', mtime=0)
    ingest.state.save_pending("b1", body)
    outcome, response = ingest.send_batch("b1", body)
    assert (outcome, response) == ("sent", {"accepted": 3})
    assert {call[3] for call in script.calls} == {body}
    assert {call[2]["Content-Encoding"] for call in script.calls} == {"gzip"}
    assert ingest.state.pending() == []


# -- quarantine and auth failures -----------------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 413, 415, 422])
def test_4xx_batches_are_quarantined_with_the_reason_code_only(tmp_path: Path, status: int) -> None:
    script = Script(Response(status, {}, b'{"error": "invalid_body"}'))
    ingest, _ = make(tmp_path, script, host=host_file())
    body = gzip.compress(json.dumps({"sessions": [{"events": [{"text": "SECRETTEXT"}, {"text": "b"}]}]}).encode())
    ingest.state.save_pending("b1", body)
    assert ingest.send_batch("b1", body) == ("quarantined", None)
    assert ingest.state.pending() == []
    [record] = ingest.state.quarantine_dir.iterdir()
    data = json.loads(record.read_text())
    assert (data["status"], data["code"], data["sessions"], data["events"]) == (status, "invalid_body", 1, 2)
    assert "SECRETTEXT" not in record.read_text()


@pytest.mark.parametrize("status", [404, 408, 409, 421])
def test_other_4xx_keep_the_batch_pending_for_a_retry(tmp_path: Path, status: int) -> None:
    ingest, _ = make(tmp_path, Script(Response(status, {}, b'{"error": "x"}')), host=host_file())
    ingest.state.save_pending("b1", b"body")
    with pytest.raises(ClientError, match=f"unexpected status {status}"):
        ingest.send_batch("b1", b"body")
    assert [bid for bid, _ in ingest.state.pending()] == ["b1"]
    assert list(ingest.state.quarantine_dir.iterdir()) == []


def test_an_untrusted_error_body_never_becomes_the_reason(tmp_path: Path) -> None:
    script = Script(Response(422, {}, b'{"error": "<script>SECRETTEXT</script>"}'))
    ingest, _ = make(tmp_path, script, host=host_file())
    ingest.send_batch("b1", b"x")
    [record] = ingest.state.quarantine_dir.iterdir()
    assert json.loads(record.read_text())["code"] == "http_422"


@pytest.mark.parametrize("status", [401, 403])
def test_401_and_403_stop_with_a_reenrollment_message_and_keep_the_batch(tmp_path: Path, status: int) -> None:
    ingest, _ = make(tmp_path, Script(Response(status, {}, b"{}")), host=host_file())
    ingest.state.save_pending("b1", b"body")
    with pytest.raises(ReenrollRequiredError, match="Re-enrollment is required") as error:
        ingest.send_batch("b1", b"body")
    assert HOST_TOKEN not in str(error.value)
    assert [bid for bid, _ in ingest.state.pending()] == ["b1"]


# -- enroll, config, rotation ---------------------------------------------------------------------------------------


def test_enroll_stores_the_host_token_before_anything_else(tmp_path: Path) -> None:
    issued = {
        "host_id": "h",
        "host_token": HOST_TOKEN,
        "expires_at": "2027-01-01T00:00:00Z",
        "rotate_after": "2026-12-01T00:00:00Z",
    }
    script = Script(reply(200, issued))
    ingest, _ = make(tmp_path, script)
    ingest.enroll(ENROLL_TOKEN, "0.1.0")
    assert script.calls[0][2]["Authorization"] == f"Bearer {ENROLL_TOKEN}"
    assert json.loads(script.calls[0][3] or b"") == {"sensor_version": "0.1.0"}
    stored = State(tmp_path / "state").load_host()
    assert stored is not None and stored["host_token"] == HOST_TOKEN
    assert mode(tmp_path / "state" / "host.json") == 0o600


def test_a_refused_enrollment_says_so_without_echoing_the_token(tmp_path: Path) -> None:
    ingest, _ = make(tmp_path, Script(reply(401, {"error": "unauthorized"})))
    with pytest.raises(ClientError, match="enrollment refused") as error:
        ingest.enroll(ENROLL_TOKEN, "0.1.0")
    assert ENROLL_TOKEN not in str(error.value)


def test_config_is_cached_and_used_when_the_server_is_unreachable(tmp_path: Path) -> None:
    config = {"limits": {"max_events": 5}, "scrubber_version": "v", "name_hmac_key": "k" * 40}
    ingest, _ = make(tmp_path, Script(reply(200, config)), host=host_file())
    assert ingest.fetch_config() == config
    assert mode(tmp_path / "state" / "config.json") == 0o600
    down, _ = make(tmp_path, Script(*[OSError("down")] * 8), host=host_file())
    assert down.fetch_config() == config


def test_rotation_is_due_after_rotate_after_and_saves_the_id_before_the_call(tmp_path: Path) -> None:
    ingest, _ = make(tmp_path, Script(*[reply(500)] * 8), host=host_file(rotate_after="2026-10-25T11:00:00Z"))
    assert ingest.rotation_due()
    with pytest.raises(ClientError):
        ingest.rotate()
    saved = State(tmp_path / "state").load_host()
    assert saved is not None
    rotation_id = saved["pending_rotation_id"]
    assert isinstance(rotation_id, str) and len(rotation_id) >= 8
    assert saved["host_token"] == HOST_TOKEN  # not replaced until the server answered

    # A new process (crash recovery) retries with the same id and then stores the successor.
    new_token = "rgh_" + "E" * 12 + "." + "f" * 43
    issued = {"host_token": new_token, "expires_at": "2027-02-01T00:00:00Z", "rotate_after": "2027-01-01T00:00:00Z"}
    config = {"limits": {}, "scrubber_version": "v", "name_hmac_key": "k" * 40}
    script = Script(reply(200, issued), reply(200, config))
    again, _ = make(tmp_path, script)
    again.rotate()
    assert json.loads(script.calls[0][3] or b"") == {"rotation_id": rotation_id}
    assert script.calls[0][2]["Authorization"] == f"Bearer {HOST_TOKEN}"
    assert script.calls[1][2]["Authorization"] == f"Bearer {new_token}"  # config re-read with the new token
    final = State(tmp_path / "state").load_host()
    assert final is not None
    assert (final["host_token"], final["pending_rotation_id"]) == (new_token, None)


def test_rotation_is_not_due_before_rotate_after(tmp_path: Path) -> None:
    ingest, _ = make(tmp_path, Script(), host=host_file(rotate_after=(NOW + timedelta(days=1)).isoformat()))
    assert not ingest.rotation_due()


# -- the replay client does not need the server --------------------------------------------------------------------


def test_the_client_imports_without_the_server_package_or_its_dependencies() -> None:
    code = (
        "import sys, rogue_sensor.replay\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in {'rogue_server', 'fastapi', 'sqlalchemy', 'pydantic',"
        " 'psycopg', 'alembic', 'uvicorn', 'httpx'}]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_the_stub_is_one_module_for_both_sides() -> None:
    from rogue_server import scrub as server_scrub

    sensor_side = scrub_load.load(allow_stub=True)
    if server_scrub.REAL:
        pytest.skip("rogue_data.scrub is installed: both sides load the real one")
    assert sensor_side.version == server_scrub.SCRUBBER_VERSION == scrub_stub.STUB_VERSION
    assert sensor_side.kinds == server_scrub.KINDS == list(scrub_stub.STUB_PATTERNS)
    assert server_scrub.scrub is scrub_stub.stub_scrub
    sample = "token=abcdefgh1234 Bearer abcdefghijklmnopqrstuvwx AKIAIOSFODNN7EXAMPLE"
    assert sensor_side.scrub(sample) == server_scrub.scrub(sample)


def test_without_the_real_scrubber_the_stub_needs_allow_stub() -> None:
    if scrub_load.load(allow_stub=True).real:
        pytest.skip("rogue_data.scrub is installed")
    with pytest.raises(scrub_load.ScrubberUnavailableError):
        scrub_load.load(allow_stub=False)


def test_the_cli_defaults_do_not_derive_kind_or_tty_from_the_labels() -> None:
    args = replay.parser().parse_args(["x.parquet"])
    assert (args.kind, args.tty) == ("typed_line", "true")
    args = replay.parser().parse_args(["x.parquet", "--kind", "label", "--tty", "label"])
    assert (args.kind, args.tty) == ("label", "label")
    with pytest.raises(SystemExit):
        replay.parser().parse_args(["x.parquet", "--kind", "exec"])
    helps = {a.dest: a.help or "" for a in replay.parser()._actions}
    assert "CIRCULAR" in helps["kind"] and "CIRCULAR" in helps["tty"]
