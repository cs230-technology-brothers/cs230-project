"""From capture records to redacted session events (architecture.md section 3).

The pipeline keeps a table of processes keyed by (tgid, start_ns) and, per anchor process, the current session segment.
It decides the unit of every record (`typed_line`, `shell_c` or context `exec`), its session and its `cause`, scrubs the
text with the training scrubber, and hands redacted events to the spool. Unredacted text lives only in memory: the line
buffers of interactive shells and the record being processed. Capture-path metadata goes only into `context` fields.
"""

import heapq
import pwd
import shlex
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from rogue_sensor.build import Limits, iso, name_hmac, prepare_text
from rogue_sensor.capture_proto import named_counters
from rogue_sensor.lines import command_lines
from rogue_sensor.shells import ShellIdentity, command_index

UNSET_UID = 0xFFFFFFFF
NS = 1_000_000_000
SERVICE_COMMS = frozenset(
    {"systemd", "init", "sshd", "sshd-session", "cron", "crond", "runc", "runc:[2:INIT]", "dockerd", "containerd"}
)
SERVICE_PREFIXES = ("containerd-shim",)
IDLE_NS = 30 * 60 * NS
ROTATE_NS = 24 * 3600 * NS
ROTATE_EVENTS = 10_000
EXITED_KEEP_NS = 60 * NS
MAX_PROCS = 65_536
MAX_SESSIONS = 100_000
MAX_LINE_BUFFER = 64 * 1024  # raw bytes of one interactive shell's pending lines
EXEC_RATE = 20.0  # context execs per second per session, after the burst
EXEC_BURST = 500.0
# send_errors is not here: capture puts a frame whose write failed back at the head of its queue (server.go).
LOST_COUNTERS = ("exec_ring_drops", "line_ring_drops", "queue_drops", "decode_errors")
REORDER_MAX_BYTES = 32 << 20
RECORD_OVERHEAD = 512  # a decoded record's dict and ints, roughly
ARG_OVERHEAD = 56  # one str object
EXEC_KEEP_SLACK = 1024  # argv bytes kept beyond max_context_bytes, so the scrubber sees past the cut

ProcKey = tuple[int, int]
Scrub = Callable[[str], tuple[str, Counter[str]]]


@dataclass
class Proc:
    tgid: int
    start: int
    ppid: int = 0
    pstart: int = 0
    comm: str = ""  # redacted, bounded
    has_tty: bool = False
    uid: int = UNSET_UID
    loginuid: int = UNSET_UID
    mnt_ns: int = 0
    ns_tgid: int = 0
    ns_sid: int = 0
    anchor: tuple[int, int] = (0, 0)
    owner: tuple[str, int] | None = None  # the event that caused what this process does next
    script: bool = False  # a shell running a script file: its boundaries carry no typed text
    exited: int | None = None

    @classmethod
    def load(cls, data: dict[str, Any]) -> "Proc":
        data = dict(data)
        data["anchor"] = tuple(data["anchor"])
        data["owner"] = tuple(data["owner"]) if data.get("owner") else None
        return cls(**data)


@dataclass
class Session:
    anchor: tuple[int, int]
    segment: int
    session_id: str
    parent_session_id: str | None
    started: int
    last_ts: int
    last_unit: int
    uid: int
    name_hmac: str
    has_tty: bool
    anchor_comm: str
    next_seq: int = 0
    events: int = 0
    ended: int | None = None
    end_reason: str | None = None
    tokens: float = EXEC_BURST
    tokens_ts: int = 0

    @classmethod
    def load(cls, data: dict[str, Any]) -> "Session":
        data = dict(data)
        data["anchor"] = tuple(data["anchor"])
        return cls(**data)


@dataclass
class LineBuffer:
    lines: list[str] = field(default_factory=list)
    size: int = 0
    truncated: bool = False
    has_tty: bool = False


def _key(rec: dict[str, Any]) -> ProcKey:
    return rec["tgid"], rec["start_ns"]


def _skey(key: ProcKey) -> str:
    return f"{key[0]}:{key[1]}"


def _is_service(comm: str) -> bool:
    return comm in SERVICE_COMMS or comm.startswith(SERVICE_PREFIXES)


def record_size(rec: dict[str, Any]) -> int:
    """Rough in-memory size of a decoded record."""
    if rec["type"] == "exec":
        strings = [rec["path"], rec["filename"], rec["interp"], rec["dentry"], *rec["argv"]]
        return RECORD_OVERHEAD + sum(len(s) + ARG_OVERHEAD for s in strings)
    if rec["type"] == "line":
        return RECORD_OVERHEAD + len(rec["text"])
    return RECORD_OVERHEAD


class Reorder:
    """Order records of the two rings by `ts`: each waits `window_s` after arrival, or less once `max_items` or
    `max_bytes` pile up."""

    def __init__(
        self,
        window_s: float = 1.0,
        max_items: int = 50_000,
        max_bytes: int = REORDER_MAX_BYTES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.window_s = window_s
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.clock = clock
        self.heap: list[tuple[int, int, float, int, dict[str, Any]]] = []
        self.count = 0
        self.bytes = 0

    def push(self, rec: dict[str, Any]) -> None:
        self.count += 1
        size = record_size(rec)
        self.bytes += size
        heapq.heappush(self.heap, (rec["ts"], self.count, self.clock(), size, rec))

    def full(self) -> bool:
        return len(self.heap) > self.max_items or self.bytes > self.max_bytes

    def ready(self, *, force: bool = False) -> list[dict[str, Any]]:
        out = []
        now = self.clock()
        while self.heap and (force or self.full() or now - self.heap[0][2] >= self.window_s):
            item = heapq.heappop(self.heap)
            self.bytes -= item[3]
            out.append(item[4])
        return out


class Pipeline:
    def __init__(
        self,
        *,
        host_id: str,
        scrub: Scrub,
        hmac_key: str,
        limits: Limits | None = None,
        identity: ShellIdentity | None = None,
        user_name: Callable[[int], str | None] | None = None,
        exec_rate: float = EXEC_RATE,
        exec_burst: float = EXEC_BURST,
    ) -> None:
        self.host_id = uuid.UUID(host_id)
        self.scrub = scrub
        self.hmac_key = hmac_key
        self.limits = limits or Limits()
        self.identity = identity or ShellIdentity()
        self.user_name = user_name or _passwd_name
        self.exec_rate = exec_rate
        self.exec_burst = exec_burst
        self.boot_id = ""
        self.clock = (0, 0)  # (boot_ns, realtime_ns)
        self.procs: dict[ProcKey, Proc] = {}
        self.leaders: dict[tuple[int, int], ProcKey] = {}  # (mnt_ns, ns_tgid) -> key, for parents we never saw
        self.sessions: dict[ProcKey, Session] = {}
        self.buffers: dict[ProcKey, LineBuffer] = {}
        self.counters: Counter[str] = Counter()
        self.capture: dict[str, int] = {}  # the latest capture counters
        self.capture_lost_base = 0
        self.latest_ts = 0
        self.hello: dict[str, Any] | None = None
        self._out_events: list[tuple[str, dict[str, Any]]] = []
        self._out_sessions: dict[str, dict[str, Any]] = {}
        self._dirty_procs: set[ProcKey] = set()
        self._dirty_sessions: set[ProcKey] = set()

    # -- persistence -----------------------------------------------------------------------------------------------

    def restore(self, *, meta: dict[str, Any], procs: dict[str, Any], sessions: dict[str, Any]) -> None:
        """Rebuild from the spool after a restart: the same anchors give the same session ids and seq continues."""
        self.boot_id = meta.get("boot_id", "")
        self.counters = Counter(meta.get("counters", {}))
        self.capture = dict(meta.get("capture", {}))
        self.capture_lost_base = int(meta.get("capture_lost_base", 0))
        self.latest_ts = int(meta.get("latest_ts", 0))
        clock = meta.get("clock")
        if clock:
            self.clock = (int(clock[0]), int(clock[1]))
        for value in procs.values():
            proc = Proc.load(value)
            self.procs[(proc.tgid, proc.start)] = proc
            self.leaders[(proc.mnt_ns, proc.ns_tgid)] = (proc.tgid, proc.start)
        for value in sessions.values():
            session = Session.load(value)
            self.sessions[session.anchor] = session

    def drain(self) -> dict[str, Any]:
        """Everything produced since the last drain, as `Spool.commit` arguments (one transaction)."""
        state: list[tuple[str, str, Any]] = []
        for key in self._dirty_procs:
            proc = self.procs.get(key)
            state.append(("proc", _skey(key), asdict(proc) if proc and proc.exited is None else None))
        for key in self._dirty_sessions:
            session = self.sessions.get(key)
            state.append(("session", _skey(key), asdict(session) if session else None))
        out = {
            "events": self._out_events,
            "sessions": list(self._out_sessions.values()),
            "state": state,
            "meta": self.drain_meta(),
        }
        self._out_events, self._out_sessions = [], {}
        self._dirty_procs, self._dirty_sessions = set(), set()
        return out

    def capture_stats(self, spool_dropped: int) -> dict[str, int]:
        return capture_stats(self.drain_meta(), spool_dropped)

    def drain_meta(self) -> dict[str, Any]:
        return {
            "boot_id": self.boot_id,
            "counters": dict(self.counters),
            "capture": self.capture,
            "capture_lost_base": self.capture_lost_base,
            "latest_ts": self.latest_ts,
            "clock": list(self.clock),
        }

    # -- records ---------------------------------------------------------------------------------------------------

    def process(self, rec: dict[str, Any]) -> None:
        kind = rec["type"]
        if "ts" in rec:
            self.latest_ts = max(self.latest_ts, rec["ts"])
        handler = getattr(self, f"_on_{kind}", None)
        if handler is not None:
            handler(rec)

    def _on_hello(self, rec: dict[str, Any]) -> None:
        self.hello = rec
        clock = (rec["clock"]["boot_ns"], rec["clock"]["realtime_ns"])
        if rec["boot_id"] != self.boot_id:
            if self.boot_id:  # a reboot: every process and session of the old boot is gone
                # Close them on the old boot's clock: their last_ts is a time on that boot.
                for session in list(self.sessions.values()):
                    if session.ended is None:
                        self._close(session, session.last_ts, "exit")
                self._dirty_procs.update(self.procs)
                self._dirty_sessions.update(self.sessions)
                self.procs, self.sessions, self.leaders, self.buffers = {}, {}, {}, {}
                # The boot clock starts again; sweep() uses latest_ts as "now".
                self.latest_ts = clock[0]
            self.boot_id = rec["boot_id"]
        self.clock = clock

    def _on_heartbeat(self, rec: dict[str, Any]) -> None:
        self.clock = (rec["clock"]["boot_ns"], rec["clock"]["realtime_ns"])

    def _on_stats(self, rec: dict[str, Any]) -> None:
        counters = named_counters(rec)
        # A restarted capture starts its counters at 0: keep what the previous one had lost.
        if counters.get("exec_seen", 0) < self.capture.get("exec_seen", 0):
            self.capture_lost_base += sum(self.capture.get(name, 0) for name in LOST_COUNTERS)
        self.capture = counters

    def wall(self, ts: int) -> str:
        boot, real = self.clock
        return iso(datetime.fromtimestamp((real + ts - boot) / NS, UTC))

    def _bounded(self, text: str) -> str:
        return prepare_text(text, self.scrub, self.limits.max_context_bytes)[0]

    # -- sessions --------------------------------------------------------------------------------------------------

    def _anchor_for(self, rec: dict[str, Any], parent: Proc | None) -> ProcKey:
        key = _key(rec)
        if parent is None:
            leader = self.leaders.get((rec["mnt_ns"], rec["ns_sid"]))
            found = self.procs.get(leader) if leader is not None and leader != key else None
            return found.anchor if found is not None and found.exited is None else key
        if _is_service(parent.comm):
            return key
        if rec["has_tty"] and rec["ns_sid"] == rec["ns_tgid"]:
            return key  # a tty session leader: ssh login, console, tmux pane
        if rec["loginuid"] != UNSET_UID and rec["loginuid"] != parent.loginuid:
            return key
        return parent.anchor

    def _session(self, anchor: ProcKey, ts: int, *, unit: bool) -> Session:
        session = self.sessions.get(anchor)
        if session is not None and session.ended is None:
            if ts - session.last_unit > IDLE_NS:
                self._close(session, session.last_ts, "idle")
            elif ts - session.started > ROTATE_NS or session.events >= ROTATE_EVENTS:
                self._close(session, session.last_ts, "rotate")
        if session is None or session.ended is not None:
            session = self._open(anchor, ts, session)
        session.last_ts = max(session.last_ts, ts)
        if unit:
            session.last_unit = max(session.last_unit, ts)
        self._dirty_sessions.add(anchor)
        return session

    def _open(self, anchor: ProcKey, ts: int, previous: Session | None) -> Session:
        segment = previous.segment + 1 if previous else 0
        name = f"{self.boot_id}:{anchor[0]}:{anchor[1]}:{segment}"
        proc = self.procs.get(anchor)
        uid = proc.uid if proc else UNSET_UID
        user = self.user_name(uid) if uid != UNSET_UID else None
        session = Session(
            anchor=anchor,
            segment=segment,
            session_id=str(uuid.uuid5(self.host_id, name)),
            parent_session_id=previous.session_id if previous else None,
            started=ts,
            last_ts=ts,
            last_unit=ts,
            uid=uid,
            name_hmac=name_hmac(self.hmac_key, user if user is not None else "?"),
            has_tty=proc.has_tty if proc else False,
            anchor_comm=proc.comm if proc else "",
            tokens=self.exec_burst,
            tokens_ts=ts,
        )
        self.sessions[anchor] = session
        self._header(session)
        if len(self.sessions) > MAX_SESSIONS:
            self._evict_sessions()
        return session

    def _close(self, session: Session, ts: int, reason: str) -> None:
        session.ended, session.end_reason = max(ts, session.started), reason
        self._dirty_sessions.add(session.anchor)
        self._header(session)

    def _header(self, session: Session) -> None:
        header: dict[str, Any] = {
            "session_id": session.session_id,
            "started_at": self.wall(session.started),
            "user": {"uid": session.uid, "name_hmac": session.name_hmac},
            "context": {"has_tty": session.has_tty, "anchor_comm": session.anchor_comm},
        }
        if session.parent_session_id:
            header["parent_session_id"] = session.parent_session_id
        if session.ended is not None:
            header["ended_at"], header["end_reason"] = self.wall(session.ended), session.end_reason
        self._out_sessions[session.session_id] = header

    def sweep(self, now_ts: int | None = None) -> None:
        """Close sessions idle for 30 minutes and forget processes that exited a while ago."""
        now = self.latest_ts if now_ts is None else now_ts
        for session in self.sessions.values():
            if session.ended is None and now - session.last_unit > IDLE_NS:
                self._close(session, session.last_ts, "idle")
        for key, proc in list(self.procs.items()):
            if proc.exited is not None and now - proc.exited > EXITED_KEEP_NS:
                self._forget(key)
        if len(self.procs) > MAX_PROCS:
            for key in sorted(self.procs, key=lambda k: k[1])[: len(self.procs) - MAX_PROCS]:
                self._forget(key)

    def _forget(self, key: ProcKey) -> None:
        proc = self.procs.pop(key, None)
        self.buffers.pop(key, None)
        self._dirty_procs.add(key)
        if proc is not None and self.leaders.get((proc.mnt_ns, proc.ns_tgid)) == key:
            del self.leaders[(proc.mnt_ns, proc.ns_tgid)]

    def _evict_sessions(self) -> None:
        closed = sorted((s for s in self.sessions.values() if s.ended is not None), key=lambda s: s.ended or 0)
        for session in closed[: len(self.sessions) - MAX_SESSIONS]:
            del self.sessions[session.anchor]
            self._dirty_sessions.add(session.anchor)

    # -- events ----------------------------------------------------------------------------------------------------

    def _emit(
        self,
        session: Session,
        kind: str,
        ts: int,
        raw: str,
        *,
        raw_truncated: bool,
        context: dict[str, Any],
        cause: tuple[str, int] | None = None,
        is_shell: bool | None = None,
    ) -> int:
        seq = session.next_seq
        session.next_seq += 1
        session.events += 1
        text, redactions, truncated = prepare_text(
            raw, self.scrub, self.limits.max_text_bytes, cut_upstream=raw_truncated
        )
        if truncated:
            self.counters["truncated"] += 1
        event: dict[str, Any] = {
            "seq": seq,
            "ts": self.wall(ts),
            "kind": kind,
            "text": text,
            "redactions": redactions,
            "truncated": truncated,
        }
        if cause is not None:
            event["cause"] = (
                {"seq": cause[1]} if cause[0] == session.session_id else {"session_id": cause[0], "seq": cause[1]}
            )
        if is_shell is not None:
            event["is_shell"] = is_shell
        event["context"] = context
        self._out_events.append((session.session_id, event))
        self.counters[f"events_{kind}"] += 1
        return seq

    def _context(self, proc: Proc, has_tty: bool) -> dict[str, Any]:
        parent = self.procs.get((proc.ppid, proc.pstart))
        return {
            "pid": min(proc.tgid, 2**31 - 1),
            "ppid": min(proc.ppid, 2**31 - 1),
            "comm": proc.comm,
            "parent_comm": parent.comm if parent else "",
            "has_tty": has_tty,
        }

    def _rate_ok(self, session: Session, ts: int) -> bool:
        elapsed = max(ts - session.tokens_ts, 0) / NS
        session.tokens = min(self.exec_burst, session.tokens + elapsed * self.exec_rate)
        session.tokens_ts = max(ts, session.tokens_ts)
        if session.tokens < 1.0:
            return False
        session.tokens -= 1.0
        return True

    def admit(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Trim a non-shell exec's argv to what its context event can use, before it waits in the reorder buffer."""
        if rec["type"] != "exec":
            return rec
        rec["shell"] = self.identity.classify(rec)
        if rec["shell"][0]:
            return rec
        budget = self.limits.max_context_bytes + EXEC_KEEP_SLACK
        kept: list[str] = []
        for arg in rec["argv"]:
            if budget <= 0:
                rec["argv_truncated"] = True
                break
            if len(arg) > budget:
                arg, rec["argv_truncated"] = arg[:budget], True
            kept.append(arg)
            budget -= len(arg) + 1
        rec["argv"] = kept
        return rec

    def _on_exec(self, rec: dict[str, Any]) -> None:
        key = _key(rec)
        existing = self.procs.get(key)
        parent = self.procs.get((rec["ppid"], rec["parent_start_ns"]))
        if existing is not None:  # the same process exec'd again (`exec cmd`, or a shell exec'ing its last command)
            anchor, cause = existing.anchor, existing.owner
        else:
            anchor, cause = self._anchor_for(rec, parent), parent.owner if parent else None
        is_shell, start, _family = rec.get("shell") or self.identity.classify(rec)
        c_index, script = command_index(rec["argv"], start) if is_shell else (None, False)
        c_string = rec["argv"][c_index] if c_index is not None else None
        proc = Proc(
            tgid=rec["tgid"],
            start=rec["start_ns"],
            ppid=rec["ppid"],
            pstart=rec["parent_start_ns"],
            comm=self._bounded(rec["dentry"] or rec["filename"].rsplit("/", 1)[-1]),
            has_tty=rec["has_tty"],
            uid=rec["uid"],
            loginuid=rec["loginuid"],
            mnt_ns=rec["mnt_ns"],
            ns_tgid=rec["ns_tgid"],
            ns_sid=rec["ns_sid"],
            anchor=anchor,
            owner=cause,
            script=script,
        )
        self.procs[key] = proc
        self.buffers.pop(key, None)
        self.leaders[(proc.mnt_ns, proc.ns_tgid)] = key
        self._dirty_procs.add(key)
        unit = c_string is not None and c_string.strip() != ""
        session = self._session(anchor, rec["ts"], unit=unit)
        context = self._context(proc, rec["has_tty"])
        if unit:
            assert c_string is not None
            truncated = rec["argv_truncated"] and c_index == len(rec["argv"]) - 1  # the cut fell inside the string
            seq = self._emit(
                session, "shell_c", rec["ts"], c_string, raw_truncated=truncated, context=context, cause=cause
            )
        elif self._rate_ok(session, rec["ts"]):
            text = shlex.join(rec["argv"]) if rec["argv"] else rec["filename"]
            seq = self._emit(
                session,
                "exec",
                rec["ts"],
                text,
                raw_truncated=rec["argv_truncated"],
                context=context,
                cause=cause,
                is_shell=is_shell,
            )
        else:  # the seq is spent, so children still point at it; the server counts it as an unresolved cause
            seq = session.next_seq
            session.next_seq += 1
            self.counters["rate_limited"] += 1
        proc.owner = (session.session_id, seq)

    def _on_exit(self, rec: dict[str, Any]) -> None:
        key = _key(rec)
        self.buffers.pop(key, None)
        proc = self.procs.get(key)
        if proc is not None:
            proc.exited = rec["ts"]
            self._dirty_procs.add(key)
        session = self.sessions.get(key)
        if session is not None and session.ended is None:
            self._close(session, rec["ts"], "exit")

    def _proc_for_line(self, rec: dict[str, Any]) -> Proc:
        key = _key(rec)
        proc = self.procs.get(key)
        if proc is None:  # a shell that started before capture saw it
            proc = Proc(tgid=rec["tgid"], start=rec["start_ns"], comm="bash", has_tty=rec["has_tty"], anchor=key)
            self.procs[key] = proc
            self._dirty_procs.add(key)
        return proc

    def _on_line(self, rec: dict[str, Any]) -> None:
        self._proc_for_line(rec)
        buffer = self.buffers.setdefault(_key(rec), LineBuffer())
        buffer.has_tty = buffer.has_tty or rec["has_tty"]
        buffer.truncated = buffer.truncated or rec["truncated"]
        size = len(rec["text"].encode("utf-8", "surrogateescape")) + 1
        if buffer.size + size > MAX_LINE_BUFFER:
            buffer.truncated = True
            return
        buffer.lines.append(rec["text"])
        buffer.size += size

    def _on_boundary(self, rec: dict[str, Any]) -> None:
        key = _key(rec)
        buffer = self.buffers.pop(key, None)
        proc = self._proc_for_line(rec)
        if rec["ret"] != 0:
            return  # EOF or a parse error: nothing ran
        if buffer is None or not buffer.lines:
            if not proc.script:
                self.counters["commands_without_text"] += 1
            return
        lines, discarded = command_lines(buffer.lines)
        self.counters["lines_discarded"] += discarded
        raw = "\n".join(lines)
        if not raw.strip():
            return
        session = self._session(proc.anchor, rec["ts"], unit=True)
        seq = self._emit(
            session,
            "typed_line",
            rec["ts"],
            raw,
            raw_truncated=buffer.truncated,
            context=self._context(proc, buffer.has_tty),
        )
        proc.owner = (session.session_id, seq)
        self._dirty_procs.add(key)


def capture_stats(meta: dict[str, Any], spool_dropped: int) -> dict[str, int]:
    """The batch `capture_stats`, cumulative: capture's loss counters (kept across capture restarts) and the agent's."""
    capture = meta.get("capture") or {}
    counters = meta.get("counters") or {}
    current = sum(int(capture.get(name, 0)) for name in LOST_COUNTERS)
    return {
        "lost": int(meta.get("capture_lost_base", 0)) + current + int(counters.get("agent_decode_errors", 0)),
        "dropped": spool_dropped + int(counters.get("rate_limited", 0)),
        "truncated": int(counters.get("truncated", 0)),
        "commands_without_text": int(counters.get("commands_without_text", 0)),
    }


def _passwd_name(uid: int) -> str | None:
    try:
        return pwd.getpwuid(uid).pw_name
    except (KeyError, OverflowError):
        return None
