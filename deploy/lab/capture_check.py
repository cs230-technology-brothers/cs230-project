"""Assertions for deploy/lab/capture-check.sh: reads /tmp/capture-<distro>.* and fails on any missing record,
out-of-scope marker, foreign cgroup or drop. Prints a one-screen summary."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

OUT_OF_SCOPE = ("outside-M2", "outside-readline-M2", "other-lab-M2", "host-M2")
TYPED = ["echo typed-M2", "ls /tmp | wc -l", "echo cont-M2 \\", "second-line", "exit"]
ZERO = ("exec_ring_drops", "line_ring_drops", "queue_drops", "decode_errors", "send_errors")

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_stats_log(path: Path) -> dict:
    stats = [r for r in load(path) if r.get("msg") == "stats"]
    return stats[-1] if stats else {}


def exec_with(execs: list[dict], marker: str, argv0: str | None = None) -> dict:
    word = re.compile(rf"(?<![\w-]){re.escape(marker)}(?![\w-])")
    found = [e for e in execs if any(word.search(a) for a in e["argv"]) and (argv0 is None or e["argv"][0] == argv0)]
    # The innermost exec carrying the marker is the shell that ran it.
    return found[-1] if found else {}


def main() -> int:
    out = sys.argv[1]
    raw = Path(out + ".jsonl").read_text()
    recs = load(Path(out + ".jsonl"))
    by_type = Counter(r["type"] for r in recs)
    execs = [r for r in recs if r["type"] == "exec"]
    exits = {(r["tgid"], r["start_ns"]): r for r in recs if r["type"] == "exit"}
    cgroups = {int(x) for x in Path(out + ".cgroups").read_text().split()}

    hello = recs[0]
    check(hello["type"] == "hello" and hello["proto"] == 1, "first record is hello v1")
    check(any(b["status"] == 0 and b["symbols"] == 3 for b in hello["bash"]), "bash hooked (readline + read_command)")
    check(not hello["lab_host"], "hello.lab_host is false")

    for m in OUT_OF_SCOPE:
        check(m not in raw, f"out-of-scope marker {m} absent")
    foreign = {r["cgroup_id"] for r in recs if "cgroup_id" in r} - cgroups
    check(not foreign, f"every cgroup_id is in the lab host's subtree (foreign: {sorted(foreign)})")

    bash = exec_with(execs, "bash-c-M2")
    sh = exec_with(execs, "sh-c-M2")
    dash = exec_with(execs, "dash-c-M2")
    expect = {
        "bash -c": (bash, "/usr/bin/bash", None),
        "sh -c": (sh, "/usr/bin/dash", "/usr/bin/sh"),
        "dash -c": (dash, "/usr/bin/dash", None),
        "zsh -c": (exec_with(execs, "zsh-c-M2"), "/usr/bin/zsh", None),
        "hardlink": (exec_with(execs, "hardlink-M2"), "/usr/local/bin/hl-dash", None),
        "exec -a": (exec_with(execs, "exec-a-M2", "fakename"), "/usr/bin/bash", None),
        "busybox sh -c": (exec_with(execs, "busybox-sh-M2", "busybox"), "/usr/bin/busybox", None),
        "ash symlink": (exec_with(execs, "busybox-ash-symlink-M2", "ash"), "/usr/bin/busybox", "/usr/local/bin/ash"),
        "busybox exec -a sh": (exec_with(execs, "busybox-exec-a-sh-M2", "sh"), "/usr/bin/busybox", "/bin/busybox"),
        "copy": (exec_with(execs, "copy-M2"), "/usr/local/bin/bash-copy", None),
    }
    for name, (e, path, filename) in expect.items():
        check(bool(e), f"{name}: exec record")
        if e:
            check(e["path"] == path, f"{name}: path {e['path']!r} == {path!r}")
            check(filename is None or e["filename"] == filename, f"{name}: filename {e['filename']!r}")
            check(not e["path_missing"], f"{name}: path present")
    if sh and dash:
        check(sh["ino"] == dash["ino"], "sh and dash share an inode")
        check(expect["hardlink"][0].get("ino") == dash["ino"], "hardlink shares dash's inode")
    if bash:
        check(expect["copy"][0].get("ino") != bash["ino"], "copy has a new inode")
        check(bash["loginuid"] == 4294967295, "docker exec loginuid unset")

    e7 = exec_with(execs, "exit7-M2")
    x7 = exits.get((e7.get("tgid"), e7.get("start_ns")), {})
    check(x7.get("code") == 7 and x7.get("signal") == 0, f"exit code 7 ({x7})")
    es = exec_with(execs, "sig-M2")
    xs = exits.get((es.get("tgid"), es.get("start_ns")), {})
    check(xs.get("signal") == 15, f"killed by SIGTERM ({xs})")
    long = exec_with(execs, "long-argv-M2")
    check(long.get("argv_truncated") is True, "long argv flagged truncated")
    check(len("\0".join(long.get("argv", []))) == 16384, "long argv cut at 16 KiB")

    lines = [r for r in recs if r["type"] in ("line", "boundary")]
    by_tgid: dict[int, list[dict]] = {}
    for r in lines:
        by_tgid.setdefault(r["tgid"], []).append(r)
    pty = next((v for v in by_tgid.values() if any(r.get("text") == TYPED[0] for r in v)), [])
    typed = [r["text"] for r in pty if r["type"] == "line"]
    check(typed == TYPED, f"typed lines exact: {typed}")
    seq = ["B" if r["type"] == "boundary" else r["text"] for r in pty]
    if "echo cont-M2 \\" in seq:
        i = seq.index("echo cont-M2 \\")
        check(seq[i + 1] == "second-line", f"no boundary inside the continuation: {seq}")
    check(seq.count("B") >= 4, f"a boundary per command: {seq}")
    tmux = [r for r in lines if r.get("text") == "echo tmux-M2"]
    check(len(tmux) == 1 and tmux[0]["has_tty"], "tmux line once, has_tty")

    final = [r for r in recs if r["type"] == "stats"][-1]["counters"]
    for k in ZERO:
        check(final.get(k) == 0, f"dump: {k} == 0 ({final.get(k)})")
    check(final.get("path_miss") == 0, f"dump: path_miss == 0 ({final.get('path_miss')})")

    # Socket phase.
    mode = Path(out + ".sock.mode").read_text().split()
    check(mode == ["660", "rogue-capture", "rogue"], f"socket mode/owner {mode}")
    check("ermission denied" in Path(out + ".sock.nobody").read_text(), "nobody: permission denied")
    sock = load(Path(out + ".sock.jsonl"))
    check(sock[0]["type"] == "hello", "socket: hello first")
    check(any(r["type"] == "exec" and "echo sock-M2" in r["argv"] for r in sock), "socket: sock-M2 exec decoded")
    sst = last_stats_log(Path(out + ".sock.err"))
    for k in ZERO:
        if k != "send_errors":
            check(sst.get(k) == 0, f"socket: {k} == 0 ({sst.get(k)})")
    check(sst.get("peer_rejected", 0) >= 1, "socket: root peer rejected")
    check(sst.get("busy_rejected", 0) >= 1, "socket: second agent rejected")
    check(sst.get("connections", 0) >= 2, "socket: agent connections served")
    check(sst.get("self_excluded", 0) >= 2, f"socket: agent exec/exit self-excluded ({sst.get('self_excluded')})")
    check("self-excl-M2" not in Path(out + ".sock.jsonl").read_text(), "socket: self-excluded marker absent")

    print(
        f"records: {dict(by_type)}; in-scope exec {final['exec_in_scope']}/{final['exec_seen']} seen, "
        f"lines {final['line_in_scope']}/{final['line_seen']}, boundaries "
        f"{final['boundary_in_scope']}/{final['boundary_seen']}; drops "
        f"{final['exec_ring_drops']}+{final['line_ring_drops']} ring, {final['queue_drops']} queue; "
        f"out-of-scope markers 0 of {len(OUT_OF_SCOPE)} checked; socket stats: "
        + ", ".join(f"{k}={sst.get(k)}" for k in ("connections", "peer_rejected", "busy_rejected", "self_excluded"))
    )
    for f in failures:
        print("FAIL:", f)
    print("capture check:", "FAILED" if failures else "ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
