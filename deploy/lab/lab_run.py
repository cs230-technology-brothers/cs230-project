#!/usr/bin/python3
"""Run one command through the lab harness, as an agent's tool call: `lab-run '<command>'`, or `lab-run -` to read
the command from stdin. Prints the command's stdout and stderr, then `[exit N] <cwd>` on stderr, and exits with N.

Call it directly (`docker exec rogue-lab-ubuntu lab-run 'ls -la'`), never through `sh -c`, so that this call stays a
context-only `exec` and only the harness's `bash -c` is scored."""

import argparse
import json
import socket
import sys

parser = argparse.ArgumentParser(description="Run a command through the lab harness (lab-harness.service).")
parser.add_argument("command", help="the shell command, or - to read it from stdin")
parser.add_argument("--timeout", type=float, default=120.0, help="seconds (at most 600; default 120)")
parser.add_argument("--socket", default="/run/lab-harness/sock")
args = parser.parse_args()
cmd = sys.stdin.read() if args.command == "-" else args.command

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
    try:
        sock.connect(args.socket)
    except OSError as e:
        sys.exit(f"lab-run: cannot reach the harness at {args.socket} ({e.strerror}); is lab-harness.service up?")
    sock.sendall(json.dumps({"cmd": cmd, "timeout": args.timeout}).encode())
    sock.shutdown(socket.SHUT_WR)
    data = b""
    while chunk := sock.recv(65536):
        data += chunk

reply = json.loads(data)
sys.stdout.write(reply["stdout"])
sys.stdout.flush()
sys.stderr.write(reply["stderr"])
note = " (timed out)" if reply["timed_out"] else ""
sys.stderr.write(f"[exit {reply['exit_code']}{note}] {reply['cwd']}\n")
sys.exit(reply["exit_code"])
