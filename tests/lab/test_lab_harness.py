import importlib.util
import json
import socket
import threading
from pathlib import Path

import pytest

LAB = Path(__file__).parents[2] / "deploy" / "lab"
spec = importlib.util.spec_from_file_location("lab_harness", LAB / "lab_harness.py")
assert spec and spec.loader
lab_harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab_harness)


@pytest.fixture
def harness(tmp_path: Path):
    (tmp_path / "app" / "pkg").mkdir(parents=True)
    state = tmp_path / "state"
    state.mkdir()
    return lab_harness.Harness(state, tmp_path / "app")


def test_cwd_is_kept_across_calls(harness, tmp_path: Path):
    app = (tmp_path / "app").resolve()
    assert harness.run("cd pkg && ls", 10)["cwd"] == str(app / "pkg")
    reply = harness.run("pwd", 10)
    assert reply["stdout"] == f"{app / 'pkg'}\n"
    assert harness.run("cd .. && false", 10) | {"stdout": ""} == {
        "stdout": "",
        "stderr": "",
        "exit_code": 1,
        "cwd": str(app),
        "timed_out": False,
    }


def test_exit_code_and_trap_do_not_leak(harness):
    reply = harness.run("echo $BASH_ENV$LAB_CWD_FILE; bash -c 'echo ${BASH_ENV:-unset}'; exit 3", 10)
    assert reply["stdout"] == "\nunset\n"
    assert reply["exit_code"] == 3


def test_timeout_kills_background_jobs(harness):
    reply = harness.run("sleep 30 & sleep 30", 0.5)
    assert reply["timed_out"] and reply["exit_code"] == 124


def test_output_is_capped_while_reading(harness):
    reply = harness.run("head -c 3000000 /dev/zero | tr '\\0' a; echo done >&2", 10)
    assert len(reply["stdout"]) == lab_harness.MAX_OUTPUT
    assert reply["stderr"] == "done\n" and reply["exit_code"] == 0


@pytest.mark.parametrize("timeout", ["nan", "-1", "0"])
def test_a_non_finite_or_negative_timeout_is_a_bad_request(
    harness, tmp_path: Path, timeout: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)  # a relative path: macOS limits an AF_UNIX path to 103 bytes
    path = "sock"
    server = lab_harness.Server(path, harness)
    thread = threading.Thread(target=server.handle_request)
    thread.start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(path)
        sock.sendall(json.dumps({"cmd": "true", "timeout": timeout}).encode())
        sock.shutdown(socket.SHUT_WR)
        reply = json.loads(sock.makefile("rb").read())
    thread.join()
    server.server_close()
    assert reply["exit_code"] == 2 and "bad request" in reply["stderr"]


def test_socket_round_trip(harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)  # a relative path: macOS limits an AF_UNIX path to 103 bytes
    path = "sock"
    server = lab_harness.Server(path, harness)
    thread = threading.Thread(target=server.handle_request)
    thread.start()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(path)
        sock.sendall(json.dumps({"cmd": "echo 'it'\\''s' >&2"}).encode())
        sock.shutdown(socket.SHUT_WR)
        reply = json.loads(sock.makefile("rb").read())
    thread.join()
    server.server_close()
    assert reply["stderr"] == "it's\n" and reply["exit_code"] == 0
