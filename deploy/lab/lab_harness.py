#!/usr/bin/python3
"""A stand-in for an AI agent harness inside a lab host (development machine only; `just lab-agent-env`).

Like Claude Code or Codex, one long-lived process (this one, run as `dev` by lab-harness.service) runs every command
as a direct child `/bin/bash -c <command>`, so the sensor puts them all in this process's session as `shell_c` units.
The `-c` string is the command exactly as sent, so the server scores it as is (no unwrap rule matches). The working
directory is kept between calls without touching that string: `BASH_ENV` points at a file that sets an EXIT trap
writing `pwd -P` to a side file, which becomes the next call's `cwd=`.

Protocol on the Unix socket (0600, owned by `dev`; root can connect too): one JSON request
`{"cmd": str, "timeout": seconds?}` then EOF; one JSON reply `{"stdout", "stderr", "exit_code", "cwd", "timed_out"}`.
Requests are served one at a time, like an agent's tool calls.
"""

import argparse
import contextlib
import json
import math
import os
import signal
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import IO

MAX_REQUEST = 256 * 1024
MAX_OUTPUT = 1024 * 1024
DEFAULT_TIMEOUT = 120.0
MAX_TIMEOUT = 600.0
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Sourced by the non-interactive bash before the command; unset first so nested shells do not run it again.
BASH_ENV = """__lab_cwd_file=$LAB_CWD_FILE
unset BASH_ENV LAB_CWD_FILE
trap 'pwd -P >| "$__lab_cwd_file" 2>/dev/null' EXIT
"""


def read_capped(stream: IO[bytes], out: bytearray) -> None:
    """Keep the first MAX_OUTPUT bytes and discard the rest, so the child never blocks on a full pipe."""
    with stream:
        while chunk := stream.read(65536):
            out += chunk[: MAX_OUTPUT - len(out)]


class Harness:
    def __init__(self, state: Path, cwd: Path) -> None:
        self.bash_env = state / "bash_env"
        self.cwd_file = state / "cwd"
        self.bash_env.write_text(BASH_ENV)
        self.cwd = cwd
        home = os.environ.get("HOME", "/")
        user = os.environ.get("USER", "dev")
        self.env = {"HOME": home, "USER": user, "LOGNAME": user, "SHELL": "/bin/bash", "PATH": PATH}
        self.env |= {"LANG": "C.UTF-8", "TERM": "dumb", "PAGER": "cat", "GIT_PAGER": "cat"}

    def run(self, cmd: str, timeout: float) -> dict:
        self.cwd_file.unlink(missing_ok=True)
        cwd = self.cwd if self.cwd.is_dir() else Path(self.env["HOME"])
        env = self.env | {"BASH_ENV": str(self.bash_env), "LAB_CWD_FILE": str(self.cwd_file)}
        # Own process group (same session), so a timeout also kills background jobs.
        proc = subprocess.Popen(
            ["/bin/bash", "-c", cmd],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            process_group=0,
        )
        timed_out = False
        deadline = time.monotonic() + timeout
        out, err = bytearray(), bytearray()
        readers = [
            threading.Thread(target=read_capped, args=(proc.stdout, out), daemon=True),
            threading.Thread(target=read_capped, args=(proc.stderr, err), daemon=True),
        ]
        for t in readers:
            t.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        for t in readers:
            t.join(max(0.0, deadline - time.monotonic()))
        # On a timeout, or when a background job still holds the pipes open past it.
        if timed_out or any(t.is_alive() for t in readers):
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            for t in readers:
                t.join()
        try:
            new = Path(self.cwd_file.read_text().strip())
            if new.is_absolute() and new.is_dir():
                self.cwd = new
        except OSError:
            pass
        return {
            "stdout": out.decode(errors="replace"),
            "stderr": err.decode(errors="replace"),
            "exit_code": 124 if timed_out else proc.returncode,
            "cwd": str(self.cwd),
            "timed_out": timed_out,
        }


class Handler(socketserver.StreamRequestHandler):
    server: "Server"

    def handle(self) -> None:
        try:
            request = json.loads(self.rfile.read(MAX_REQUEST + 1)[:MAX_REQUEST])
            cmd = request["cmd"]
            timeout = min(float(request.get("timeout") or DEFAULT_TIMEOUT), MAX_TIMEOUT)
            if not isinstance(cmd, str) or not cmd.strip() or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            reply = {
                "stdout": "",
                "stderr": "lab-harness: bad request\n",
                "exit_code": 2,
                "cwd": "",
                "timed_out": False,
            }
        else:
            reply = self.server.harness.run(cmd, timeout)
        self.wfile.write(json.dumps(reply).encode())


class Server(socketserver.UnixStreamServer):
    def __init__(self, path: str, harness: Harness) -> None:
        self.harness = harness
        super().__init__(path, Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="A stand-in agent harness for lab hosts.")
    parser.add_argument("--socket", default="/run/lab-harness/sock")
    parser.add_argument("--cwd", default=os.path.expanduser("~/app"))
    args = parser.parse_args()
    sock = Path(args.socket)
    sock.unlink(missing_ok=True)
    os.umask(0o077)
    with Server(str(sock), Harness(sock.parent, Path(args.cwd))) as server:
        sock.chmod(0o600)
        server.serve_forever()


if __name__ == "__main__":
    main()
