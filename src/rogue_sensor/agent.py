"""The unprivileged agent (`rogue-sensor agent run`, architecture.md section 3): read `rogue-capture`'s socket, turn the
records into redacted sessions, spool them and ship batches.

Two threads, each with its own SQLite connection: the main thread reads the socket and runs the pipeline; the shipper
forms batches from the spool and sends them one at a time. Logs are JSON lines on stderr with counts and reasons only,
never a token or command text.
"""

import json
import os
import random
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rogue_sensor import capture_proto as cp
from rogue_sensor.build import ENVELOPE_SLACK, Limits, clamp_future, envelope, future_ceiling
from rogue_sensor.client import (
    ClientError,
    Ingest,
    ReenrollRequiredError,
    Transport,
    UrllibTransport,
    check_url,
)
from rogue_sensor.pipeline import Pipeline, Reorder, capture_stats
from rogue_sensor.shells import ShellIdentity
from rogue_sensor.spool import Spool
from rogue_sensor.state import State, StateError, ensure_dir

MODULE_VERSION = "0.1.0"
VERSION_FILE = Path("/opt/rogue/VERSION")  # written by build.sh: version=<base>+g<commit>


def installed_version(path: Path = VERSION_FILE) -> str:
    """The package version from install.sh's VERSION file; the module version when not installed."""
    try:
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key == "version" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}", value):
                return value
    except (OSError, UnicodeDecodeError):
        pass
    return MODULE_VERSION


SENSOR_VERSION = installed_version()
USER_AGENT = f"rogue-sensor/{SENSOR_VERSION}"
DEFAULT_STATE_DIR = Path("/var/lib/rogue")
DEFAULT_SOCKET = Path("/run/rogue/capture.sock")
SPOOL_NAME = "spool.db"
FLUSH_EVENTS = 500
FLUSH_BYTES = 256 * 1024
FLUSH_AGE_S = 5.0
HEARTBEAT_S = 60.0
COMMIT_S = 0.5
SWEEP_S = 60.0
META_KEYS = ("boot_id", "counters", "capture", "capture_lost_base", "latest_ts", "clock")
EXIT_REENROLLED = 75  # the host id changed under a running agent: restart to rebuild session ids


def log(message: str, **fields: Any) -> None:
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "msg": message, **fields}
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


class AgentState(State):
    """`host.json` and `config.json` as files; batches and quarantine in the spool."""

    def __init__(self, root: Path, spool: Spool | None = None) -> None:
        super().__init__(root)
        self.spool = spool

    def open(self) -> None:
        ensure_dir(self.root)

    def drop_pending(self, batch_id: str) -> None:
        assert self.spool is not None
        self.spool.drop_batch(batch_id)

    def quarantine(self, batch_id: str, status: int, code: str, *, sessions: int, events: int) -> None:
        assert self.spool is not None
        self.spool.quarantine(batch_id, status, code, sessions=sessions, events=events)


class CaptureClient:
    """One connection to `rogue-capture`: hello in, ack out, then records."""

    def __init__(self, path: Path, *, timeout: float = 0.2, handshake_timeout: float = 5.0) -> None:
        self.path = path
        self.timeout = timeout
        self.handshake_timeout = handshake_timeout
        self.sock: socket.socket | None = None
        self.reader = cp.FrameReader()

    def connect(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """(hello, records that followed it in the same read)."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.handshake_timeout)
            sock.connect(str(self.path))
            records: list[dict[str, Any]] = []
            while not records:
                data = sock.recv(65536)
                if not data:
                    raise ConnectionError("capture closed the connection before hello")
                records = self.reader.feed(data)
            hello = records[0]
            if hello["type"] != "hello":
                raise cp.ProtocolError(f"expected hello, got {hello['type']}")
            if hello["proto"] != cp.PROTO:
                raise cp.ProtocolError(f"capture speaks proto {hello['proto']}, the agent {cp.PROTO}")
            sock.sendall(cp.ACK_FRAME)
            sock.settimeout(self.timeout)
        except BaseException:
            sock.close()
            raise
        self.sock = sock
        return hello, records[1:]

    def read(self) -> list[dict[str, Any]]:
        """Records available within the timeout ([] on timeout); raises ConnectionError at EOF."""
        assert self.sock is not None
        try:
            data = self.sock.recv(1 << 20)
        except TimeoutError:
            return []
        if not data:
            raise ConnectionError("capture closed the connection")
        return self.reader.feed(data)

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class Shipper(threading.Thread):
    def __init__(self, agent: "Agent") -> None:
        super().__init__(name="shipper", daemon=True)
        self.agent = agent
        self.spool: Spool | None = None
        self.last_sent = 0.0
        self.failures = 0
        self.future_clamped = 0  # times capped because the host clock ran more than a day ahead of the server
        self.rng = random.Random()

    def run(self) -> None:
        agent = self.agent
        self.spool = Spool(agent.spool_path)
        state = AgentState(agent.state_dir, self.spool)
        ingest = Ingest(
            agent.url,
            state,
            transport=agent.transport,
            sleep=agent.stop.wait,
            max_attempts=4,
            log=lambda message: log("ingest", detail=message),
        )
        ingest.user_agent = USER_AGENT
        dropped = self.spool.drop_batches_not_for(agent.host_id)
        if dropped:
            log("dropped batches of a previous enrollment", events=dropped)
        try:
            while not agent.stop.is_set():
                try:
                    busy = self.step(ingest)
                except ReenrollRequiredError as error:
                    self.spool.put("shipper", {"state": "reenroll_required", "status": error.status, "at": _now()})
                    log("the server refused the host token; re-enrollment required", status=error.status)
                    self.wait_for_enrollment(ingest)
                    continue
                except ClientError as error:
                    self.failures += 1
                    delay = self.rng.uniform(0, min(300.0, 2.0**self.failures))
                    self.spool.put("shipper", {"state": "retrying", "reason": str(error)[:200], "at": _now()})
                    log("shipping failed", reason=str(error)[:200], retry_in=round(delay, 1))
                    agent.stop.wait(delay)
                    continue
                except Exception as error:  # a bug or a busy database must not stop shipping; class name only
                    self.failures += 1
                    delay = self.rng.uniform(0, min(300.0, 2.0**self.failures))
                    log("shipper error", error=type(error).__name__, retry_in=round(delay, 1))
                    agent.stop.wait(delay)
                    continue
                if not busy:
                    agent.stop.wait(1.0)
        finally:
            self.spool.close()

    def wait_for_enrollment(self, ingest: Ingest) -> None:
        agent = self.agent
        before = ingest.host
        while not agent.stop.wait(5.0):
            try:
                host = ingest.state.load_host()
            except StateError:
                continue
            if host is None or host == before:
                continue
            if host.get("host_id") != agent.host_id or host.get("url") != agent.url:
                log("enrolled as another host; restarting")
                agent.exit_code = EXIT_REENROLLED
                agent.stop.set()
                return
            ingest.host = host
            log("new host token found; shipping resumes")
            return

    def make(self, sessions: list[dict[str, Any]], ceiling: datetime | None = None) -> dict[str, Any]:
        assert self.spool is not None
        if ceiling is not None:
            clamped = clamp_future(sessions, ceiling)
            if clamped:
                self.future_clamped += clamped
                log("capped times more than a day ahead of the server clock", times=clamped)
        meta = {key: value for key in META_KEYS if (value := self.spool.get(key)) is not None}
        stats = capture_stats(meta, int(self.spool.get("spool_dropped", 0)))
        return envelope(
            host_id=self.agent.host_id,
            sensor_version=SENSOR_VERSION,
            scrubber_version=self.agent.scrubber_version,
            capture_stats=stats,
            sessions=sessions,
        )

    def step(self, ingest: Ingest) -> bool:
        """Send at most one batch; True when another may be ready right away."""
        spool = self.spool
        assert spool is not None
        if ingest.rotation_due():
            ingest.rotate()
            log("host token rotated")
        limits = self.agent.limits
        pending = spool.pending_batch()
        if pending is None:
            now = time.monotonic()
            heartbeat = now - self.last_sent >= HEARTBEAT_S
            if heartbeat or spool.ready(events=FLUSH_EVENTS, size=FLUSH_BYTES, age_s=FLUSH_AGE_S):
                ceiling = future_ceiling(ingest.server_now())
                pending = spool.form_batch(
                    lambda sessions: self.make(sessions, ceiling),
                    max_events=min(limits.max_events, 1000),
                    max_sessions=limits.max_sessions,
                    max_bytes=min(limits.max_body_bytes, limits.max_inflated_bytes) - ENVELOPE_SLACK,
                    empty=heartbeat,
                )
        if pending is None:
            return False
        batch_id, body = pending
        outcome, reply = ingest.send_batch(batch_id, body)
        self.last_sent = time.monotonic()
        self.failures = 0
        record: dict[str, Any] = {"batch_id": batch_id, "outcome": outcome, "bytes": len(body), "at": _now()}
        if self.future_clamped:
            record["future_clamped"] = self.future_clamped
        if reply is not None:
            for name in ("accepted", "duplicates", "unresolved_causes"):
                record[name] = reply.get(name)
            record["quarantined"] = len(reply.get("quarantined") or [])
        spool.put("last_batch", record)
        spool.put("shipper", {"state": "ok", "at": _now()})
        if outcome == "quarantined":
            log("batch quarantined by the server", batch_id=batch_id)
        return True


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Agent:
    def __init__(
        self,
        *,
        state_dir: Path,
        socket_path: Path,
        server: str | None,
        ca_file: str | None,
        scrub: Callable[[str], Any],
        scrubber_version: str,
        transport: Transport | None = None,
        allow_insecure_http: bool = False,
    ) -> None:
        self.state_dir = state_dir
        self.socket_path = socket_path
        self.spool_path = state_dir / SPOOL_NAME
        self.scrub = scrub
        self.scrubber_version = scrubber_version
        self.stop = threading.Event()
        self.exit_code = 0
        state = AgentState(state_dir)
        state.open()
        host = state.load_host()
        if host is None:
            raise ClientError(f"not enrolled: run `rogue-sensor enroll --server URL --state-dir {state_dir}` first")
        self.host_id: str = host["host_id"]
        self.url = check_url(server or host["url"], allow_insecure_http=allow_insecure_http)
        if self.url != host["url"]:
            raise ClientError("the configured server differs from the one this host enrolled with; enroll again")
        self.transport = transport or UrllibTransport(ca_file=ca_file)
        config = state.load_config()
        if config is None:
            raise ClientError("no cached ingest config; run `rogue-sensor selftest` or enroll again")
        self.config = config
        self.limits = Limits.from_config(config)
        if config.get("scrubber_version") != scrubber_version:
            log(
                "scrubber version differs from the server's",
                agent=scrubber_version,
                server=config.get("scrubber_version"),
            )

    def refresh_config(self) -> None:
        """Re-read `/ingest/config` once at start (cached copy on failure)."""
        state = AgentState(self.state_dir)
        ingest = Ingest(self.url, state, transport=self.transport, max_attempts=1, sleep=lambda _s: None)
        ingest.user_agent = USER_AGENT
        try:
            self.config = ingest.fetch_config()
        except ReenrollRequiredError:
            log("the server refused the host token; spooling until re-enrollment")
        except ClientError as error:
            log("config refresh failed; using the cached copy", reason=str(error)[:200])
        self.limits = Limits.from_config(self.config)

    def run(self) -> int:
        self.refresh_config()
        spool = Spool(self.spool_path)
        identity = ShellIdentity()
        identity.seed_local()
        pipeline = Pipeline(
            host_id=self.host_id,
            scrub=self.scrub,
            hmac_key=self.config["name_hmac_key"],
            limits=self.limits,
            identity=identity,
        )
        pipeline.restore(
            meta={key: spool.get(key) for key in META_KEYS if spool.get(key) is not None},
            procs=spool.load_state("proc"),
            sessions=spool.load_state("session"),
        )
        shipper = Shipper(self)
        shipper.start()
        reorder = Reorder()
        client: CaptureClient | None = None
        backoff = 0.5
        last_commit = last_sweep = time.monotonic()
        status: dict[str, Any] = {"connected": False, "pid": os.getpid(), "started_at": _now()}
        spool.put("agent", status)
        log("agent started", host_id=self.host_id, scrubber_version=self.scrubber_version, url=self.url)

        def handle(records: list[dict[str, Any]]) -> None:
            for rec in records:
                kind = rec["type"]
                if kind in ("exec", "exit", "line", "boundary"):
                    reorder.push(pipeline.admit(rec))
                    if reorder.full():
                        for ready in reorder.ready():
                            safe(ready)
                elif kind == "hello":
                    for ready in reorder.ready(force=True):
                        safe(ready)
                    safe(rec)
                elif kind in ("stats", "heartbeat"):
                    safe(rec)
                else:
                    pipeline.counters["unknown_records"] += 1

        def safe(rec: dict[str, Any]) -> None:
            try:
                pipeline.process(rec)
            except Exception as error:  # a pipeline bug must not stop capture; record type and class only
                pipeline.counters["agent_errors"] += 1
                log("record failed", type=rec.get("type"), error=type(error).__name__)

        try:
            while not self.stop.is_set():
                if client is None:
                    client = CaptureClient(self.socket_path)
                    try:
                        hello, rest = client.connect()
                    except (OSError, cp.ProtocolError) as error:
                        client = None
                        if isinstance(error, cp.ProtocolError):
                            pipeline.counters["agent_decode_errors"] += 1
                        status.update(connected=False, error=type(error).__name__)
                        spool.put("agent", status)
                        self.stop.wait(random.uniform(backoff / 2, backoff))
                        backoff = min(backoff * 2, 30.0)
                        continue
                    backoff = 0.5
                    status.update(
                        connected=True,
                        error=None,
                        connected_at=_now(),
                        capture_version=hello["capture_version"],
                        scope=hello["scope"],
                        lab_host=hello["lab_host"],
                        kernel=hello["kernel"],
                        bash=[{k: b[k] for k in ("path", "status", "symbols")} for b in hello["bash"]],
                    )
                    spool.put("agent", status)
                    log("connected to capture", capture_version=hello["capture_version"], scope=hello["scope"])
                    handle([hello, *rest])
                try:
                    handle(client.read())
                except (OSError, cp.ProtocolError) as error:
                    if isinstance(error, cp.ProtocolError):
                        pipeline.counters["agent_decode_errors"] += 1
                    log("capture connection lost", error=type(error).__name__)
                    client.close()
                    client = None
                    status.update(connected=False, error=type(error).__name__)
                    spool.put("agent", status)
                now = time.monotonic()
                if now - last_commit >= COMMIT_S:
                    for rec in reorder.ready():
                        safe(rec)
                    if now - last_sweep >= SWEEP_S:
                        pipeline.sweep()
                        spool.enforce()
                        last_sweep = now
                    spool.commit(**pipeline.drain())
                    last_commit = now
        finally:
            for rec in reorder.ready(force=True):
                safe(rec)
            spool.commit(**pipeline.drain())
            status.update(connected=False, stopped_at=_now())
            spool.put("agent", status)
            if client is not None:
                client.close()
            spool.close()
            shipper.join(timeout=10.0)
            log("agent stopped")
        return self.exit_code
