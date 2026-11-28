"""The agent's spool, shipper and CLI: caps, byte-identical retries, quarantine, http refusal, enrollment, status and a
whole run against a fake capture socket and a fake server (no kernel, no root, no network)."""

import functools
import gzip
import io
import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from rogue_data.scrub import SCRUBBER_VERSION, scrub
from rogue_sensor import agent as agent_mod
from rogue_sensor import capture_proto as cp
from rogue_sensor import cli
from rogue_sensor.agent import Agent, AgentState
from rogue_sensor.build import envelope
from rogue_sensor.client import ClientError, Ingest, Response, check_url
from rogue_sensor.spool import Spool

from .test_pipeline import Sim

HOST = "00000000-0000-0000-0000-000000000007"
HOST_TOKEN = "rgh_" + "A" * 12 + "." + "b" * 43
ENROLL_TOKEN = "rge_" + "C" * 12 + "." + "d" * 43
HMAC_KEY = "k" * 32
CANARY = "AKIA" + "IOSFODNN7EXAMPLE"


class Server:
    """A fake transport: per-route answers (a list is consumed in order), every request recorded."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, str, dict[str, str], bytes | None]] = []
        self.lock = threading.Lock()

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
        with self.lock:
            self.calls.append((method, url, dict(headers), body))
            path = url.split("://", 1)[1].split("/", 1)[1]
            answer = self.routes["/" + path]
            if isinstance(answer, list):
                answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def bodies(self, path: str) -> list[bytes]:
        return [body or b"" for _, url, _, body in self.calls if url.endswith(path)]


def reply(status: int = 200, body: Any = None, **headers: str) -> Response:
    return Response(status, {k.replace("_", "-"): v for k, v in headers.items()}, json.dumps(body or {}).encode())


def config() -> dict[str, Any]:
    return {"limits": {}, "scrubber_version": SCRUBBER_VERSION, "name_hmac_key": HMAC_KEY}


def enrolled(state_dir: Path, url: str = "http://localhost:8080") -> None:
    state = AgentState(state_dir)
    state.open()
    host = {"url": url, "host_id": HOST, "host_token": HOST_TOKEN, "pending_rotation_id": None}
    state.save_host({**host, "expires_at": "2099-01-01T00:00:00Z", "rotate_after": "2098-01-01T00:00:00Z"})
    state.save_config(config())


def event(seq: int, text: str = "ls") -> dict[str, Any]:
    return {"seq": seq, "ts": "2026-10-25T00:00:00.000000Z", "kind": "typed_line", "text": text, "redactions": {}}


def header(session_id: str) -> dict[str, Any]:
    return {"session_id": session_id, "started_at": "2026-10-25T00:00:00.000000Z"}


def make(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    return envelope(host_id=HOST, sensor_version="t", scrubber_version="s", capture_stats={}, sessions=sessions)


def pending_body(spool: Spool) -> bytes:
    pending = spool.pending_batch()
    assert pending is not None
    return pending[1]


# -- spool ---------------------------------------------------------------------------------------------------------


def test_spool_files_are_private(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[("s1", event(0))], sessions=[header("s1")])
    spool.close()
    for path in tmp_path.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


def test_spool_caps_drop_the_oldest_and_count(tmp_path: Path) -> None:
    now = [1000.0]
    spool = Spool(tmp_path / "spool.db", max_events=5, clock=lambda: now[0])
    spool.commit(events=[("s1", event(i, f"cmd{i}")) for i in range(8)], sessions=[header("s1")])
    assert spool.get("spool_dropped") == 3  # the insert over the cap enforced it, without waiting for a sweep
    assert spool.enforce() == 0
    texts = [json.loads(b)["text"] for (b,) in spool.db.execute("SELECT body FROM events ORDER BY id")]
    assert texts == ["cmd3", "cmd4", "cmd5", "cmd6", "cmd7"]

    size = spool.db.execute("SELECT size FROM events LIMIT 1").fetchone()[0]
    spool.max_bytes = size * 2
    assert spool.enforce() == 3
    now[0] += 8 * 86400  # past the age cap
    assert spool.enforce() == 2
    assert spool.get("spool_dropped") == 8
    spool.close()


def test_batches_count_against_the_cap_and_go_first(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db", max_events=4)
    spool.commit(events=[("s1", event(i)) for i in range(3)], sessions=[header("s1")])
    spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20)
    spool.commit(events=[("s1", event(i)) for i in range(3, 6)])
    assert spool.get("spool_dropped") == 3
    assert spool.pending_batch() is None
    spool.close()


def test_batch_limits_and_dirty_headers(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[(f"s{i}", event(0)) for i in range(5)], sessions=[header(f"s{i}") for i in range(5)])
    _, body = spool.form_batch(make, max_events=10, max_sessions=2, max_bytes=1 << 20) or ("", b"")
    assert [s["session_id"] for s in json.loads(gzip.decompress(body))["sessions"]] == ["s0", "s1"]
    spool.db.execute("DELETE FROM batches")
    spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20)
    spool.db.execute("DELETE FROM batches")
    assert spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20) is None
    # a closed session's header is sent again, with no events
    spool.commit(sessions=[{**header("s0"), "end_reason": "exit"}])
    _, body = spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20) or ("", b"")
    [session] = json.loads(gzip.decompress(body))["sessions"]
    assert session["end_reason"] == "exit" and session["events"] == []
    spool.close()


def test_a_session_header_goes_in_only_with_something_that_fits(tmp_path: Path) -> None:
    """No session is sent empty because its first event (or its header) did not fit; it goes whole next time."""
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[("s0", event(0, "a" * 400)), ("s1", event(0, "b" * 400))], sessions=[header("s0")])
    spool.commit(sessions=[header("s1"), {**header("s2"), "end_reason": "exit"}])  # s2: a dirty header, no events
    sizes = dict(spool.db.execute("SELECT session_id, size FROM events"))
    headers = dict(spool.db.execute("SELECT session_id, LENGTH(header) FROM sessions"))
    assert headers["s2"] < sizes["s1"]
    # after s0 (header and event) there is room for s1's event but not its header too, nor for s2's header
    limit = headers["s0"] + sizes["s0"] + headers["s2"] - 1

    def sessions(pending: tuple[str, bytes] | None) -> list[dict[str, Any]]:
        assert pending is not None
        return json.loads(gzip.decompress(pending[1]))["sessions"]

    first = sessions(spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=limit))
    assert [(s["session_id"], len(s["events"])) for s in first] == [("s0", 1)]
    dirty = {sid for (sid,) in spool.db.execute("SELECT session_id FROM sessions WHERE dirty = 1")}
    assert dirty == {"s1", "s2"}
    spool.db.execute("DELETE FROM batches")
    second = sessions(spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=limit))
    assert [(s["session_id"], len(s["events"])) for s in second] == [("s1", 1)]
    spool.db.execute("DELETE FROM batches")
    [third] = sessions(spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=limit))
    assert third["session_id"] == "s2" and third["end_reason"] == "exit" and third["events"] == []
    spool.db.execute("DELETE FROM batches")
    assert spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=limit) is None
    spool.close()


def test_a_dirty_session_with_events_left_waits_for_them(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[("s0", event(0)), ("s1", event(0))], sessions=[header("s0"), header("s1")])
    _, body = spool.form_batch(make, max_events=1, max_sessions=10, max_bytes=1 << 20) or ("", b"")
    assert [s["session_id"] for s in json.loads(gzip.decompress(body))["sessions"]] == ["s0"]
    spool.close()


def test_retries_are_byte_identical_across_failures_and_restarts(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[("s1", event(0))], sessions=[header("s1")])
    batch_id, body = spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20) or ("", b"")
    spool.close()

    spool = Spool(tmp_path / "spool.db")  # a restart
    assert spool.pending_batch() == (batch_id, body)
    state = AgentState(tmp_path / "state", spool)
    enrolled(state.root)
    server = Server({"/api/v1/ingest/batches": [OSError("down"), reply(503, retry_after="0"), reply(202, {})]})
    ingest = Ingest("http://localhost:8080", state, transport=server, sleep=lambda _s: None, max_attempts=1)
    with pytest.raises(ClientError):
        ingest.send_batch(batch_id, body)
    with pytest.raises(ClientError):
        ingest.send_batch(batch_id, pending_body(spool))
    assert ingest.send_batch(batch_id, pending_body(spool)) == ("sent", {})
    assert server.bodies("/batches") == [body, body, body]
    assert {headers["Content-Encoding"] for _, _, headers, _ in server.calls} == {"gzip"}
    assert spool.pending_batch() is None
    spool.close()


def test_rejected_batches_are_quarantined_and_capped(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db", quarantine_keep=2)
    state = AgentState(tmp_path / "state", spool)
    enrolled(state.root)
    server = Server({"/api/v1/ingest/batches": [reply(422, {"error": "schema"})]})
    ingest = Ingest("http://localhost:8080", state, transport=server, sleep=lambda _s: None)
    for i in range(3):
        spool.commit(events=[("s1", event(i))], sessions=[header("s1")])
        pending = spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20)
        assert pending is not None
        assert ingest.send_batch(*pending) == ("quarantined", None)
    assert spool.summary()["quarantine"] == 2
    assert spool.get("quarantined_events") == 3
    assert spool.pending_batch() is None
    codes = {row[0] for row in spool.db.execute("SELECT code FROM quarantine")}
    assert codes == {"schema"}
    spool.close()


def test_batches_of_a_previous_enrollment_are_dropped(tmp_path: Path) -> None:
    spool = Spool(tmp_path / "spool.db")
    spool.commit(events=[("s1", event(0))], sessions=[header("s1")])
    spool.form_batch(make, max_events=10, max_sessions=10, max_bytes=1 << 20)
    assert spool.drop_batches_not_for(HOST) == 0
    assert spool.drop_batches_not_for("00000000-0000-0000-0000-000000000008") == 1
    assert spool.get("spool_dropped") == 1
    spool.close()


# -- transport -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url", ["http://10.0.0.5:8080", "http://rogue.lab", "http://proxy:8080", "http://proxy.evil:8080"]
)
def test_plain_http_is_refused_off_loopback_without_opt_in(url: str) -> None:
    with pytest.raises(ClientError, match="plain http"):
        check_url(url)
    assert check_url(url, allow_insecure_http=True) == url


@pytest.mark.parametrize(
    "url", ["http://localhost:8080", "http://127.0.0.1:8080", "http://[::1]:8080", "https://x.lab"]
)
def test_allowed_origins(url: str) -> None:
    assert check_url(url) == url


def test_agent_refuses_a_plain_http_server_from_config(tmp_path: Path) -> None:
    enrolled(tmp_path, url="http://proxy:8080")
    with pytest.raises(ClientError, match="plain http"):
        Agent(
            state_dir=tmp_path, socket_path=tmp_path / "s", server=None, ca_file=None, scrub=scrub, scrubber_version="x"
        )


# -- CLI -----------------------------------------------------------------------------------------------------------


def test_enroll_refuses_http_before_reading_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    code = cli.main(
        [
            "enroll",
            "--no-service",
            "--server",
            "http://10.0.0.5:8080",
            "--token-stdin",
            "--state-dir",
            str(tmp_path / "s"),
        ]
    )
    assert code == cli.EXIT_ERROR
    assert not (tmp_path / "s").exists()


def test_service_commands_ask_for_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "is_root", lambda: False)
    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    for argv in (
        ["enroll", "--server", "http://proxy:8080", "--token-stdin", "--state-dir", str(tmp_path / "s")],
        ["start"],
        ["restart"],
        ["stop"],
        ["uninstall", "--yes"],
    ):
        assert cli.main(argv) == cli.EXIT_ERROR
        assert "sudo rogue-sensor" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_enroll_from_stdin_stores_the_token_privately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    issued = {"host_id": HOST, "host_token": HOST_TOKEN, "expires_at": "2099-01-01T00:00:00Z"}
    issued["rotate_after"] = "2098-01-01T00:00:00Z"
    server = Server({"/api/v1/ingest/enroll": reply(200, issued), "/api/v1/ingest/config": reply(200, config())})
    monkeypatch.setattr(cli, "UrllibTransport", lambda **_kwargs: server)
    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    state_dir = tmp_path / "state"
    args = ["enroll", "--no-service", "--server", "http://proxy:8080", "--token-stdin", "--state-dir", str(state_dir)]
    assert cli.main([*args, "--config", str(tmp_path / "none.toml")]) == cli.EXIT_ERROR  # an explicit missing config
    assert cli.main(args) == cli.EXIT_ERROR  # plain http to `proxy` without the opt-in
    assert not state_dir.exists()
    args.append("--allow-insecure-http")
    assert cli.main(args) == cli.EXIT_OK
    assert server.calls[0][2]["Authorization"] == f"Bearer {ENROLL_TOKEN}"
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    for name in ("host.json", "config.json"):
        assert stat.S_IMODE((state_dir / name).stat().st_mode) == 0o600
    assert json.loads((state_dir / "host.json").read_text())["host_token"] == HOST_TOKEN

    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    assert cli.main(args) == cli.EXIT_ERROR  # already enrolled without --force
    assert cli.main(["status", "--json", "--state-dir", str(state_dir)]) == cli.EXIT_OK
    out = capsys.readouterr()
    for secret in (HOST_TOKEN, ENROLL_TOKEN, HMAC_KEY):
        assert secret not in out.out + out.err
    assert json.loads(out.out)["host"]["host_id"] == HOST


def test_enroll_undoes_itself_on_a_scrubber_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The server shows its scrubber version only after enrollment (no public endpoint has it), so the token is
    spent; what must not happen is a host token left behind that would start shipping text redacted differently."""
    issued = {"host_id": HOST, "host_token": HOST_TOKEN, "expires_at": "2099-01-01T00:00:00Z"}
    issued["rotate_after"] = "2098-01-01T00:00:00Z"
    other = {**config(), "scrubber_version": "scrub-000000000000"}
    server = Server({"/api/v1/ingest/enroll": reply(200, issued), "/api/v1/ingest/config": reply(200, other)})
    monkeypatch.setattr(cli, "UrllibTransport", lambda **_kwargs: server)
    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    state_dir = tmp_path / "s"
    args = ["enroll", "--no-service", "--server", "http://proxy:8080", "--token-stdin", "--allow-insecure-http"]
    assert cli.main([*args, "--state-dir", str(state_dir)]) == cli.EXIT_ERROR
    assert [url.rsplit("/", 1)[1] for _, url, _, _ in server.calls] == ["enroll", "config"]
    assert not (state_dir / "host.json").exists()
    assert not (state_dir / "config.json").exists()
    err = capsys.readouterr().err
    assert "undone" in err and f"host {HOST}" in err and "revoke" in err
    assert "enrolled as host" not in err
    for secret in (HOST_TOKEN, ENROLL_TOKEN, HMAC_KEY):
        assert secret not in err
    assert cli.main(["status", "--json", "--state-dir", str(state_dir)]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["enrolled"] is False


def test_enroll_does_not_trust_a_config_cached_by_an_earlier_enrollment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-enrollment whose `/config` call fails must not pass the scrubber check on the old host's cached config."""
    state_dir = tmp_path / "s"
    enrolled(state_dir)  # its config.json has the matching scrubber version
    issued = {"host_id": HOST, "host_token": HOST_TOKEN, "expires_at": "2099-01-01T00:00:00Z"}
    issued["rotate_after"] = "2098-01-01T00:00:00Z"
    server = Server({"/api/v1/ingest/enroll": reply(200, issued), "/api/v1/ingest/config": ConnectionError()})
    monkeypatch.setattr(cli, "UrllibTransport", lambda **_kwargs: server)
    monkeypatch.setattr(cli, "Ingest", functools.partial(Ingest, sleep=lambda _delay: None))
    monkeypatch.setattr("sys.stdin", io.StringIO(ENROLL_TOKEN + "\n"))
    args = ["enroll", "--no-service", "--server", "http://proxy:8080", "--token-stdin", "--allow-insecure-http"]
    assert cli.main([*args, "--force", "--state-dir", str(state_dir)]) == cli.EXIT_ERROR
    assert not (state_dir / "config.json").exists()


def test_enroll_rejects_a_host_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(HOST_TOKEN + "\n"))
    args = [
        "enroll",
        "--no-service",
        "--server",
        "http://localhost:8080",
        "--token-stdin",
        "--state-dir",
        str(tmp_path / "s"),
    ]
    assert cli.main(args) == cli.EXIT_ERROR


def test_config_file_keys_are_checked(tmp_path: Path) -> None:
    path = tmp_path / "sensor.toml"
    path.write_text(
        'server = "https://x.lab"\nsocket = "/run/x.sock"\nscope = "cgroup:/"\nlab_host = false\n'
        "allow_insecure_http = true\n"
    )
    assert cli.load_config(path) == {"server": "https://x.lab", "socket": "/run/x.sock", "allow_insecure_http": True}
    path.write_text('lab_host = "yes"\n')
    with pytest.raises(ClientError, match="lab_host"):
        cli.load_config(path)
    path.write_text('allow_insecure_http = "true"\n')
    with pytest.raises(ClientError, match="allow_insecure_http"):
        cli.load_config(path)
    path.write_text('token = "rge_x"\n')
    with pytest.raises(ClientError, match="unknown keys"):
        cli.load_config(path)


def test_the_installed_version_comes_from_the_package_version_file(tmp_path: Path) -> None:
    path = tmp_path / "VERSION"
    assert agent_mod.installed_version(path) == agent_mod.MODULE_VERSION
    path.write_text("version=0.1.0+g30cb7cc\narch=arm64\n")
    assert agent_mod.installed_version(path) == "0.1.0+g30cb7cc"
    path.write_text("version=../0.1 x\n")
    assert agent_mod.installed_version(path) == agent_mod.MODULE_VERSION


def test_paths_handed_to_the_service_user_child_are_absolute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    args = cli.parser().parse_args(["status", "--config", "conf/sensor.toml", "--state-dir", "state"])
    assert cli.common_args(args) == [
        "--config",
        str(tmp_path / "conf/sensor.toml"),
        "--state-dir",
        str(tmp_path / "state"),
    ]


def test_status_reads_a_spool_whose_path_has_uri_characters(tmp_path: Path) -> None:
    state_dir = tmp_path / "odd?mode=rw#x%20"
    state_dir.mkdir(mode=0o700)
    Spool(state_dir / agent_mod.SPOOL_NAME).close()
    assert cli.read_status(state_dir)["spool"]["events"] == 0


# -- a whole agent run ---------------------------------------------------------------------------------------------


class FakeCapture(threading.Thread):
    """Listens like rogue-capture: hello, read the ack, then the given records, then stays open."""

    def __init__(self, path: Path, records: list[dict[str, Any]]) -> None:
        super().__init__(daemon=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(path))
        self.listener.listen(1)
        self.records = records
        self.ack = b""
        self.done = threading.Event()

    def run(self) -> None:
        conn, _ = self.listener.accept()
        with conn:
            conn.sendall(cp.encode_frame(self.records[0]))
            while len(self.ack) < len(cp.ACK_FRAME):
                self.ack += conn.recv(64)
            conn.sendall(b"".join(cp.encode_frame(r) for r in self.records[1:]))
            self.done.wait(30)


@pytest.fixture
def short_tmp_path() -> Iterator[Path]:
    """
    macOS doesn't like long socket paths
    """
    path = Path(tempfile.mkdtemp(prefix="rs-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_agent_run_end_to_end(tmp_path: Path, short_tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []
    sim = Sim(sink=sent.append)
    sim.exec(50, ["sshd-session", "alice"], parent=1)
    sim.exec(100, ["-bash"], parent=50, tty=True, sid=100)
    sim.type(100, f"export AWS_ACCESS_KEY_ID={CANARY}")
    sim.type(100, "bash -c 'ls /'")
    sim.exec(101, ["bash", "-c", "ls /"], parent=100, tty=True)
    sim.exec(102, ["ls", "/"], parent=101, tty=True)

    monkeypatch.setattr(agent_mod, "FLUSH_AGE_S", 0.0)
    state_dir = tmp_path / "state"
    enrolled(state_dir)
    sock = short_tmp_path / "capture.sock"
    capture = FakeCapture(sock, sent)
    capture.start()
    server = Server({"/api/v1/ingest/config": reply(200, config()), "/api/v1/ingest/batches": reply(202, {})})
    agent = Agent(
        state_dir=state_dir,
        socket_path=sock,
        server=None,
        ca_file=None,
        scrub=scrub,
        scrubber_version=config()["scrubber_version"],
        transport=server,
    )

    def events() -> list[dict[str, Any]]:
        out = []
        for body in server.bodies("/batches"):
            for session in json.loads(gzip.decompress(body))["sessions"]:
                out += session["events"]
        return out

    runner = threading.Thread(target=agent.run, daemon=True)
    runner.start()
    deadline = time.monotonic() + 20
    while len(events()) < 6 and time.monotonic() < deadline:
        time.sleep(0.1)
    agent.stop.set()
    capture.done.set()
    runner.join(15)
    assert not runner.is_alive()
    assert capture.ack == cp.ACK_FRAME
    got = events()
    assert [e["kind"] for e in got] == ["exec", "exec", "typed_line", "typed_line", "shell_c", "exec"]
    assert got[2]["text"] == "export AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key>"
    assert got[4]["text"] == "ls /" and got[4]["cause"] == {"seq": 2}
    first = json.loads(gzip.decompress(server.bodies("/batches")[0]))
    assert first["host_id"] == HOST and set(first["capture_stats"]) == {
        "lost",
        "dropped",
        "truncated",
        "commands_without_text",
    }
    for _, _, headers, _ in server.calls:
        assert headers["User-Agent"].startswith("rogue-sensor/")
    for path in state_dir.iterdir():
        if path.is_file():
            assert CANARY.encode() not in path.read_bytes(), path.name
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name
    assert os.stat(state_dir).st_mode & 0o077 == 0
    status = cli.read_status(state_dir)
    assert status["agent"]["capture_version"] == "test"
    assert HOST_TOKEN not in json.dumps(status)
