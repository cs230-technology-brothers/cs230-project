"""The agent pipeline: units, sessions, cause links, rate limits, truncation and redaction (no kernel, no root)."""

import gzip
from collections.abc import Callable
from typing import Any

import pytest

from rogue_data.scrub import scrub
from rogue_sensor import capture_proto as cp
from rogue_sensor.pipeline import NS, UNSET_UID, Pipeline, Reorder
from rogue_sensor.spool import Spool

HOST = "00000000-0000-0000-0000-000000000007"
BOOT = "0b7c6b5e-6a39-4d0e-9a51-3f3c6a1d2e4f"
CANARY = "AKIA" + "IOSFODNN7EXAMPLE"
PATHS = {"bash": 100, "sh": 101, "dash": 101, "ls": 200, "git": 201, "node": 202, "sshd-session": 203, "cat": 204}
PATHS |= {"containerd-shim-runc-v2": 205, "wc": 206}


def hello(boot_id: str = BOOT) -> dict[str, Any]:
    return {
        "type": "hello",
        "proto": 1,
        "lab_host": False,
        "clock": {"boot_ns": 0, "realtime_ns": 1_793_000_000 * NS},
        "scope_cgroup_id": 1,
        "capture_version": "test",
        "kernel": "6.8",
        "machine": "x86_64",
        "boot_id": boot_id,
        "scope": "/sys/fs/cgroup",
        "bash": [],
    }


class Sim:
    """Builds capture records with consistent pids, sessions and start times, and feeds them to a pipeline."""

    def __init__(
        self, pipeline: Pipeline | None = None, sink: Callable[[dict[str, Any]], None] | None = None, **kwargs: Any
    ) -> None:
        self.p = pipeline or Pipeline(host_id=HOST, scrub=scrub, hmac_key="k", user_name=lambda _uid: "alice", **kwargs)
        self.sink = sink or self.p.process
        self.ts = 10 * NS
        self.sids: dict[int, int] = {}
        self.sink(hello())

    def tick(self, seconds: float = 0.01) -> int:
        self.ts += int(seconds * NS)
        return self.ts

    def exec(
        self,
        tgid: int,
        argv: list[str],
        *,
        parent: int = 1,
        tty: bool = False,
        loginuid: int = 1000,
        sid: int | None = None,
        mnt_ns: int = 1,
        truncated: bool = False,
    ) -> None:
        name = argv[0].rsplit("/", 1)[-1].lstrip("-")
        if sid is None:
            sid = self.sids.get(parent, tgid)
        self.sids[tgid] = sid
        directory = "/usr/sbin" if name.startswith(("sshd", "containerd")) else "/usr/bin"
        rec = {
            "type": "exec",
            "ts": self.tick(),
            "start_ns": tgid * 1000,
            "parent_start_ns": parent * 1000,
            "cgroup_id": 9,
            "ino": PATHS.get(name, 999),
            "pid": tgid,
            "tgid": tgid,
            "ppid": parent,
            "ns_tgid": tgid,
            "ns_sid": sid,
            "uid": 1000,
            "loginuid": loginuid,
            "mnt_ns": mnt_ns,
            "dev_major": 0,
            "dev_minor": 5,
            "argc": len(argv),
            "has_tty": tty,
            "argv_truncated": truncated,
            "path_missing": False,
            "path_truncated": False,
            "filename_truncated": False,
            "interp_truncated": False,
            "dentry_truncated": False,
            "path": f"{directory}/{name}",
            "filename": f"{directory}/{name}",
            "interp": f"{directory}/{name}",
            "dentry": name,
            "argv": argv,
        }
        self.sink(rec)

    def type(self, tgid: int, *lines: str, boundary: bool = True, ret: int = 0) -> None:
        base = {"start_ns": tgid * 1000, "cgroup_id": 9, "pid": tgid, "tgid": tgid}
        for text in lines:
            self.sink({"type": "line", "ts": self.tick(), **base, "has_tty": True, "truncated": False, "text": text})
        if boundary:
            self.sink({"type": "boundary", "ts": self.tick(), **base, "ret": ret})

    def exit(self, tgid: int) -> None:
        rec = {"type": "exit", "ts": self.tick(), "start_ns": tgid * 1000, "cgroup_id": 9, "pid": tgid, "tgid": tgid}
        self.sink({**rec, "code": 0, "signal": 0, "core_dumped": False})

    def drain(self) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
        out = self.p.drain()
        return out["events"], {h["session_id"]: h for h in out["sessions"]}


def by_kind(events: list[tuple[str, dict[str, Any]]], kind: str) -> list[tuple[str, dict[str, Any]]]:
    return [(sid, e) for sid, e in events if e["kind"] == kind]


def human_login(sim: Sim) -> None:
    sim.exec(50, ["sshd-session", "alice@pts/0"], parent=1)
    sim.exec(100, ["-bash"], parent=50, tty=True, sid=100)


def test_typed_lines_children_and_nested_shell_c() -> None:
    sim = Sim()
    human_login(sim)
    sim.type(100, "ls /tmp | wc -l")
    sim.exec(110, ["ls", "/tmp"], parent=100, tty=True)
    sim.type(100, "bash -c 'sh -c ls'")
    sim.exec(111, ["bash", "-c", "sh -c ls"], parent=100, tty=True)
    sim.exec(112, ["sh", "-c", "ls"], parent=111, tty=True)
    sim.exec(113, ["ls"], parent=112, tty=True)
    events, headers = sim.drain()
    bash_session = next(sid for sid, e in events if e["kind"] == "typed_line")
    mine = [e for sid, e in events if sid == bash_session]
    assert [(e["seq"], e["kind"], e["text"]) for e in mine] == [
        (0, "exec", "-bash"),
        (1, "typed_line", "ls /tmp | wc -l"),
        (2, "exec", "ls /tmp"),
        (3, "typed_line", "bash -c 'sh -c ls'"),
        (4, "shell_c", "sh -c ls"),
        (5, "shell_c", "ls"),
        (6, "exec", "ls"),
    ]
    sshd_session = next(sid for sid in headers if sid != bash_session)
    assert [e.get("cause") for e in mine] == [
        {"session_id": sshd_session, "seq": 0},  # the login shell was caused by sshd, in its own session
        None,
        {"seq": 1},
        None,
        {"seq": 3},
        {"seq": 4},
        {"seq": 5},
    ]
    assert mine[2]["is_shell"] is False and mine[0]["is_shell"] is True
    assert "is_shell" not in mine[4] and "cause" not in mine[1]
    header = headers[bash_session]
    assert header["context"] == {"has_tty": True, "anchor_comm": "bash"}
    assert header["user"]["uid"] == 1000 and len(header["user"]["name_hmac"]) == 16
    assert mine[1]["context"] == {
        "pid": 100,
        "ppid": 50,
        "comm": "bash",
        "parent_comm": "sshd-session",
        "has_tty": True,
    }
    # the sshd process (a service) is its own anchor, not the bash login's
    assert len(headers) == 2


def test_agent_harness_shell_c_is_caused_by_a_non_shell() -> None:
    sim = Sim()
    sim.exec(200, ["node", "/opt/agent.js"], parent=1)
    sim.exec(201, ["bash", "-lc", "git status"], parent=200)
    sim.exec(202, ["git", "status"], parent=201)
    events, headers = sim.drain()
    assert len(headers) == 1
    assert [(e["seq"], e["kind"], e.get("cause"), e.get("is_shell")) for _, e in events] == [
        (0, "exec", None, False),
        (1, "shell_c", {"seq": 0}, None),
        (2, "exec", {"seq": 1}, False),
    ]


def test_docker_exec_with_unset_loginuid_anchors_on_sid() -> None:
    sim = Sim()
    sim.exec(300, ["containerd-shim-runc-v2", "-id", "c1"], parent=1, mnt_ns=7)
    sim.exec(301, ["bash", "-c", "sleep 5 & ls"], parent=300, loginuid=UNSET_UID, mnt_ns=7, sid=301)
    sim.exec(302, ["ls"], parent=301, loginuid=UNSET_UID, mnt_ns=7)
    # a process whose parent capture never saw: the session leader of its sid in the same mount namespace anchors it
    sim.exec(303, ["cat"], parent=999, loginuid=UNSET_UID, mnt_ns=7, sid=301)
    # the same sid number in another mount namespace is another session
    sim.exec(304, ["cat", "other"], parent=998, loginuid=UNSET_UID, mnt_ns=8, sid=301)
    events, headers = sim.drain()
    shell_session = next(sid for sid, e in events if e["kind"] == "shell_c")
    assert [e["text"] for sid, e in events if sid == shell_session] == ["sleep 5 & ls", "ls", "cat"]
    assert len(headers) == 3  # the shim, the docker exec session, the other namespace
    assert headers[shell_session]["user"]["uid"] == 1000


def test_loginuid_change_starts_a_new_anchor() -> None:
    sim = Sim()
    sim.exec(400, ["node", "x"], parent=1, loginuid=1000)
    sim.exec(401, ["ls"], parent=400, loginuid=1001)
    _, headers = sim.drain()
    assert len(headers) == 2


def test_restart_rebuilds_the_same_session_ids_and_seq(tmp_path: Any) -> None:
    spool = Spool(tmp_path / "spool.db")
    sim = Sim()
    human_login(sim)
    sim.type(100, "echo one")
    sim.exec(120, ["sh", "-c", "true"], parent=100, tty=True)
    first = sim.p.drain()
    spool.commit(**first)
    session_id = next(sid for sid, e in first["events"] if e["kind"] == "typed_line")

    fresh = Pipeline(host_id=HOST, scrub=scrub, hmac_key="k", user_name=lambda _uid: "alice")
    fresh.restore(
        meta={key: spool.get(key) for key in ("boot_id", "counters", "clock") if spool.get(key) is not None},
        procs=spool.load_state("proc"),
        sessions=spool.load_state("session"),
    )
    sim2 = Sim(fresh)
    sim2.ts = sim.ts
    sim2.sids = sim.sids
    sim2.type(100, "echo two")
    sim2.exec(121, ["ls"], parent=100, tty=True)
    events, headers = sim2.drain()
    assert {sid for sid, _ in events} == {session_id}
    assert [(e["seq"], e["kind"], e.get("cause")) for _, e in events] == [
        (3, "typed_line", None),
        (4, "exec", {"seq": 3}),
    ]
    assert headers == {}  # an open session needs no new header
    spool.close()


def test_idle_gap_opens_a_linked_segment_and_exit_closes() -> None:
    sim = Sim()
    human_login(sim)
    sim.type(100, "echo a")
    first_events, _ = sim.drain()
    first = next(sid for sid, e in first_events if e["kind"] == "typed_line")
    sim.tick(31 * 60)
    sim.type(100, "echo b")
    events, headers = sim.drain()
    [(second, event)] = events
    assert second != first and event["seq"] == 0
    assert headers[first]["end_reason"] == "idle"
    assert headers[second]["parent_session_id"] == first
    sim.exit(100)
    _, headers = sim.drain()
    assert headers[second]["end_reason"] == "exit" and headers[second]["ended_at"]


def test_reboot_closes_everything() -> None:
    sim = Sim()
    human_login(sim)
    sim.type(100, "echo a")
    sim.drain()
    sim.p.process(hello("another-boot"))
    _, headers = sim.drain()
    assert {h["end_reason"] for h in headers.values()} == {"exit"}
    assert sim.p.sessions == {} and sim.p.procs == {}


def new_boot(boot_ns: int, realtime_ns: int) -> dict[str, Any]:
    return {**hello("another-boot"), "clock": {"boot_ns": boot_ns, "realtime_ns": realtime_ns}}


def test_a_reboot_restarts_the_idle_clock() -> None:
    sim = Sim()
    sim.ts = 10 * 86_400 * NS  # ten days of uptime
    human_login(sim)
    sim.type(100, "echo old boot")
    sim.drain()
    sim.ts = 5 * NS
    sim.p.process(new_boot(sim.ts, 1_793_000_000 * NS + 10 * 86_400 * NS + 60 * NS))
    sim.drain()
    human_login(sim)
    for minute in range(4):  # a line every 20 s, and the agent's 60 s sweep
        for _ in range(3):
            sim.tick(20)
            sim.type(100, f"echo {minute}")
        sim.p.sweep()
    events, headers = sim.drain()
    typed = {sid for sid, e in events if e["kind"] == "typed_line"}
    assert len(typed) == 1 and len(by_kind(events, "typed_line")) == 12
    assert all(h.get("end_reason") != "idle" for h in headers.values())


def test_a_reboot_closes_the_old_sessions_on_the_old_boot_clock() -> None:
    sim = Sim()  # boot clock 0 is realtime 1_793_000_000 s
    sim.ts = 10 * 86_400 * NS
    human_login(sim)
    sim.type(100, "echo old boot")
    events, _ = sim.drain()
    last = max(e["ts"] for _, e in events)
    sim.p.process(new_boot(5 * NS, 1_793_000_000 * NS + 10 * 86_400 * NS + 60 * NS))
    _, headers = sim.drain()
    assert {h["ended_at"] for h in headers.values() if h["end_reason"] == "exit"} >= {last}
    assert all(h["ended_at"] <= last for h in headers.values())


def test_send_errors_are_not_lost_frames() -> None:
    sim = Sim()
    counters = [(cp.COUNTER_IDS["exec_seen"], 10), (cp.COUNTER_IDS["send_errors"], 3)]
    sim.p.process({"type": "stats", "ts": sim.tick(), "ncpu": 1, "counters": counters})
    assert sim.p.capture_stats(0)["lost"] == 0  # capture requeues a frame whose write failed


def test_context_execs_are_rate_limited_but_units_are_not() -> None:
    sim = Sim(exec_rate=0.0, exec_burst=2.0)
    sim.exec(500, ["node", "x"], parent=1)  # token 1
    sim.exec(501, ["ls"], parent=500)  # token 2
    sim.exec(502, ["git", "log"], parent=500)  # limited
    sim.exec(503, ["git", "log"], parent=502)  # limited; its cause is the limited parent
    sim.exec(504, ["bash", "-c", "echo unit"], parent=503)
    events, _ = sim.drain()
    assert [(e["seq"], e["kind"]) for _, e in events] == [(0, "exec"), (1, "exec"), (4, "shell_c")]
    assert events[-1][1]["cause"] == {"seq": 3}  # a seq never sent: the server counts an unresolved cause
    assert sim.p.capture_stats(spool_dropped=5)["dropped"] == 7


def test_long_shell_c_is_truncated_after_scrubbing() -> None:
    sim = Sim()
    text = f"echo {CANARY} " + "word " * 5000
    sim.exec(600, ["bash", "-c", text], parent=1)
    [(_, event)] = sim.drain()[0]
    assert event["truncated"] is True
    assert len(event["text"].encode()) <= 16 * 1024
    assert event["text"].startswith("echo <REDACTED:aws_access_key> word")
    assert sim.p.capture_stats(0)["truncated"] == 1


def test_argv_cut_inside_the_c_string_marks_truncation() -> None:
    sim = Sim()
    sim.exec(601, ["bash", "-c", "echo partial"], parent=1, truncated=True)
    sim.exec(602, ["bash", "-c", "echo whole", "arg0", "cut-ar"], parent=1, truncated=True)
    events, _ = sim.drain()
    assert [e["truncated"] for _, e in events] == [True, False]


def test_read_e_answers_and_canary_never_leave_memory(tmp_path: Any) -> None:
    sim = Sim()
    human_login(sim)
    sim.type(100, "read -e answer")
    sim.type(100, CANARY, boundary=False)  # what `read -e` read: no boundary of its own
    sim.type(100, "ls")
    sim.type(100, f"export AWS_ACCESS_KEY_ID={CANARY}")
    sim.exec(130, ["sh", "-c", f"curl -H 'x: {CANARY}' http://x"], parent=100, tty=True)
    out = sim.p.drain()
    texts = [e["text"] for _, e in out["events"]]
    assert "ls" in texts
    assert "export AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key>" in texts
    assert sim.p.counters["lines_discarded"] == 1
    typed = [e for _, e in out["events"] if e["text"].startswith("export")][0]
    assert typed["redactions"] == {"aws_access_key": 1}

    spool = Spool(tmp_path / "spool.db")
    spool.commit(**out)
    spool.form_batch(
        lambda sessions: {"batch_id": "b1", "sessions": sessions}, max_events=10, max_sessions=10, max_bytes=1 << 20
    )
    body = spool.pending_batch()
    assert body is not None
    assert CANARY.encode() not in gzip.decompress(body[1])
    spool.close()
    for path in tmp_path.iterdir():
        assert CANARY.encode() not in path.read_bytes(), path.name


def test_boundary_without_text_is_counted_for_interactive_shells_only() -> None:
    sim = Sim()
    human_login(sim)
    sim.type(100)  # --noediting or stdin bash
    sim.type(100, ret=1)  # EOF: nothing ran
    sim.exec(140, ["bash", "run.sh"], parent=100)
    sim.type(140)  # a script's commands
    sim.drain()
    assert sim.p.capture_stats(0)["commands_without_text"] == 1


def test_capture_loss_counters_survive_a_capture_restart() -> None:
    sim = Sim()

    def stats(**values: int) -> dict[str, Any]:
        counters = [(cp.COUNTER_IDS[name], value) for name, value in values.items()]
        return {"type": "stats", "ts": sim.tick(), "ncpu": 1, "counters": counters}

    sim.p.process(stats(exec_seen=100, exec_ring_drops=3, queue_drops=2))
    assert sim.p.capture_stats(0)["lost"] == 5
    sim.p.process(stats(exec_seen=4, exec_ring_drops=1))
    assert sim.p.capture_stats(0)["lost"] == 6
    assert set(sim.p.capture_stats(0)) == {"lost", "dropped", "truncated", "commands_without_text"}


def test_reorder_buffer_orders_the_two_rings_by_ts() -> None:
    now = [0.0]
    reorder = Reorder(window_s=1.0, clock=lambda: now[0])
    reorder.push({"ts": 20, "type": "exit"})
    reorder.push({"ts": 10, "type": "boundary"})
    assert reorder.ready() == []
    now[0] = 1.5
    assert [r["ts"] for r in reorder.ready()] == [10, 20]


def test_reorder_buffer_is_bounded_by_bytes() -> None:
    reorder = Reorder(window_s=60.0, max_bytes=100_000, clock=lambda: 0.0)
    for ts in range(50):
        reorder.push({"ts": ts, "type": "line", "text": "x" * 10_000})
    assert reorder.full()
    out = reorder.ready()
    assert [r["ts"] for r in out] == list(range(len(out)))
    assert not reorder.full() and reorder.bytes <= 100_000 and len(reorder.heap) == 50 - len(out)


def test_admit_trims_context_argv_but_keeps_shell_c_strings() -> None:
    sim = Sim()
    records: list[dict[str, Any]] = []
    sim.sink = lambda rec: records.append(sim.p.admit(rec))
    sim.exec(700, ["/bin/true", *(["y" * 4000] * 4)], parent=1)
    sim.exec(701, ["bash", "-c", "echo " + "z" * 15_000, "zero"], parent=1)
    context, shell = records
    assert sum(map(len, context["argv"])) <= sim.p.limits.max_context_bytes + 1024
    assert context["argv_truncated"] and context["argv"][0] == "/bin/true"
    assert shell["argv"][2] == "echo " + "z" * 15_000 and not shell["argv_truncated"]
    for rec in records:
        sim.p.process(rec)
    events = [event for _, event in sim.drain()[0]]
    assert [(e["kind"], e["truncated"]) for e in events] == [("exec", True), ("shell_c", False)]


def test_shell_c_is_truncated_only_when_the_cut_is_inside_it() -> None:
    sim = Sim()
    sim.exec(700, ["bash", "-c", "echo hi", "zero", "cut"], parent=1, truncated=True)
    sim.exec(701, ["bash", "-c", "echo cut"], parent=1, truncated=True)
    events = [event for _, event in sim.drain()[0]]
    assert [e["truncated"] for e in events] == [False, True]
    assert [e["text"] for e in events] == ["echo hi", "echo"]  # the last token of a cut string is dropped


GHP = "ghp_" + "a1B2" * 9  # 40 characters: the scrubber's github_token needs all of them


def test_a_secret_cut_by_the_kernel_never_ships_as_a_fragment() -> None:
    assert scrub(f"export GH={GHP}")[0] == "export GH=<REDACTED:github_token>"
    sim = Sim()
    head = "echo " + "w " * 8_175 + "export GH="  # the kernel's 16384-byte argv cut falls 30 characters into GHP
    sim.exec(710, ["bash", "-c", head + GHP[:30]], parent=1, truncated=True)
    typed = ["curl -H 'X-Tok: " + GHP[:14]]
    human_login(sim)
    sim.p.process(
        {"type": "line", "ts": sim.tick(), "start_ns": 100_000, "cgroup_id": 9, "pid": 100, "tgid": 100}
        | {"has_tty": True, "truncated": True, "text": typed[0]}
    )
    sim.type(100, boundary=True)
    events = [e for _, e in sim.drain()[0] if e["kind"] in ("shell_c", "typed_line")]
    assert [e["kind"] for e in events] == ["shell_c", "typed_line"]
    assert events[0]["text"].endswith(" w export") and events[0]["truncated"] is True
    assert events[1]["text"] == "curl -H 'X-Tok:" and events[1]["truncated"] is True
    assert not any("ghp_" in e["text"] for e in events)


def test_a_secret_cut_by_the_exec_budget_never_ships_as_a_fragment() -> None:
    sim = Sim()
    records: list[dict[str, Any]] = []
    sim.sink = lambda rec: records.append(sim.p.admit(rec))
    budget = sim.p.limits.max_context_bytes + 1024
    pad = "p" * (budget - len("curl") - 1 - len("-H") - 1 - len("X-Tok: ") - 14)
    sim.exec(720, ["curl", pad, "-H", "X-Tok: " + GHP], parent=1)
    [rec] = records
    assert rec["argv_truncated"] and rec["argv"][-1] == "X-Tok: " + GHP[:13]  # admit() cut inside the token
    sim.p.process(rec)
    [(_, event)] = sim.drain()[0]
    assert event["truncated"] is True and "ghp_" not in event["text"]


@pytest.mark.parametrize("raw", ["a\x00b", "a\udcffb"])
def test_nul_and_invalid_bytes_are_cleaned(raw: str) -> None:
    sim = Sim()
    sim.exec(700, ["bash", "-c", raw], parent=1)
    [(_, event)] = sim.drain()[0]
    assert event["text"] in ("ab", "a\ufffdb")
