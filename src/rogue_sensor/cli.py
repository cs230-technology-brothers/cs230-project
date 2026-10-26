"""`rogue-sensor`: the one entry point of the host side.

    rogue-sensor enroll --server URL [--token-stdin]   enroll this host (token from a no-echo prompt or stdin)
    rogue-sensor agent run                             run the agent (reads rogue-capture's socket)
    rogue-sensor status                                connection, last batch, counters (no secrets, no text)
    rogue-sensor selftest                              scrubber, socket, state, server reachability
    rogue-sensor replay ...                            the replay client (python -m rogue_sensor.replay)

Settings come from `/etc/rogue/sensor.toml` (`--config`; keys `server`, `ca_file`, `socket`, `state_dir`), overridden by
flags. The enrollment token is never taken from argv or the environment.
"""

import argparse
import getpass
import json
import os
import signal
import sqlite3
import stat
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rogue_data.scrub_load import Scrubber, ScrubberUnavailableError, load
from rogue_sensor.agent import (
    AGENT_HTTP_HOSTS,
    DEFAULT_SOCKET,
    DEFAULT_STATE_DIR,
    SENSOR_VERSION,
    SPOOL_NAME,
    USER_AGENT,
    Agent,
    AgentState,
)
from rogue_sensor.client import ClientError, Ingest, ReenrollRequiredError, UrllibTransport, check_url
from rogue_sensor.pipeline import capture_stats
from rogue_sensor.state import StateError, check_dir

DEFAULT_CONFIG = Path("/etc/rogue/sensor.toml")
CONFIG_KEYS = ("server", "ca_file", "socket", "state_dir")
EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
CANARY = "AKIA" + "IOSFODNN7EXAMPLE"  # the AWS documentation example key: fake, matches the scrubber


def load_config(path: Path | None) -> dict[str, str]:
    """The TOML settings; a missing default file is an empty config, a missing explicit one an error."""
    target = path or DEFAULT_CONFIG
    try:
        raw = tomllib.loads(target.read_text())
    except FileNotFoundError:
        if path is not None:
            raise ClientError(f"config file {path} not found") from None
        return {}
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ClientError(f"cannot read the config file {target}: {error}") from None
    unknown = sorted(set(raw) - set(CONFIG_KEYS))
    if unknown:
        raise ClientError(f"unknown keys in {target}: {', '.join(unknown)}")
    if not all(isinstance(value, str) for value in raw.values()):
        raise ClientError(f"every value in {target} must be a string")
    return raw


@dataclass(frozen=True)
class Settings:
    server: str | None
    ca_file: str | None
    socket: Path
    state_dir: Path


def settings(args: argparse.Namespace) -> Settings:
    config = load_config(args.config)
    return Settings(
        server=getattr(args, "server", None) or config.get("server"),
        ca_file=getattr(args, "ca_file", None) or config.get("ca_file"),
        socket=Path(getattr(args, "socket", None) or config.get("socket") or DEFAULT_SOCKET),
        state_dir=Path(args.state_dir or config.get("state_dir") or DEFAULT_STATE_DIR),
    )


def scrubber_or_exit(allow_stub: bool) -> Scrubber:
    try:
        scrubber = load(allow_stub=allow_stub)
    except ScrubberUnavailableError as error:
        raise ClientError(f"{error}; the agent never ships unscrubbed text") from None
    if not scrubber.real:
        print(f"warning: using the dev stub scrubber ({scrubber.version}); not for real data", file=sys.stderr)
    return scrubber


# -- enroll --------------------------------------------------------------------------------------------------------


def read_token(from_stdin: bool) -> str:
    if from_stdin:
        token = sys.stdin.readline().strip()
    else:
        token = getpass.getpass("enrollment token (rge_..., not echoed): ").strip()
    if not token:
        raise ClientError("no enrollment token given")
    if not token.startswith("rge_"):
        raise ClientError("the enrollment token must start with rge_ (a host token cannot enroll)")
    return token


def cmd_enroll(args: argparse.Namespace) -> int:
    conf = settings(args)
    if not conf.server:
        raise ClientError("give --server URL (or `server` in the config file)")
    url = check_url(conf.server, http_hosts=AGENT_HTTP_HOSTS)
    os.umask(0o077)
    state = AgentState(conf.state_dir)
    state.open()
    if state.load_host() is not None and not args.force:
        raise ClientError("this host is already enrolled; pass --force to enroll again with a new token")
    token = read_token(args.token_stdin)
    ingest = Ingest(url, state, transport=UrllibTransport(ca_file=conf.ca_file), max_attempts=3)
    ingest.user_agent = USER_AGENT
    ingest.host = None
    ingest.enroll(token, SENSOR_VERSION)
    ingest.fetch_config()
    assert ingest.host is not None
    print(f"enrolled as host {ingest.host['host_id']} at {url}; state in {conf.state_dir}", file=sys.stderr)
    return EXIT_OK


# -- agent run -----------------------------------------------------------------------------------------------------


def cmd_agent_run(args: argparse.Namespace) -> int:
    conf = settings(args)
    os.umask(0o077)
    scrubber = scrubber_or_exit(args.allow_stub)
    agent = Agent(
        state_dir=conf.state_dir,
        socket_path=conf.socket,
        server=conf.server,
        ca_file=conf.ca_file,
        scrub=scrubber.scrub,
        scrubber_version=scrubber.version,
    )
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: agent.stop.set())
    return agent.run()


# -- status --------------------------------------------------------------------------------------------------------


def read_status(state_dir: Path) -> dict[str, Any]:
    """What `status` shows: no token, no key, no text."""
    state = AgentState(state_dir)
    check_dir(state_dir)
    host = state.load_host()
    out: dict[str, Any] = {"state_dir": str(state_dir), "enrolled": host is not None}
    if host is not None:
        out["host"] = {key: host.get(key) for key in ("host_id", "url", "expires_at", "rotate_after")}
    config = state.load_config()
    if config is not None:
        out["server_scrubber_version"] = config.get("scrubber_version")
    spool = state_dir / SPOOL_NAME
    if spool.exists():
        db = sqlite3.connect(f"file:{spool}?mode=ro", uri=True)
        try:
            meta = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM meta")}
            events, size = db.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM events").fetchone()
            batches = db.execute("SELECT COUNT(*) FROM batches").fetchone()[0]
            quarantine = db.execute("SELECT COUNT(*) FROM quarantine").fetchone()[0]
        finally:
            db.close()
        out.update(
            agent=meta.get("agent"),
            shipper=meta.get("shipper"),
            last_batch=meta.get("last_batch"),
            spool={"events": events, "event_bytes": size, "batches": batches, "quarantined_batches": quarantine},
            counters=meta.get("counters", {}),
            capture=meta.get("capture", {}),
            capture_stats=capture_stats(meta, int(meta.get("spool_dropped", 0))),
            spool_dropped=meta.get("spool_dropped", 0),
            quarantined_events=meta.get("quarantined_events", 0),
        )
    return out


def cmd_status(args: argparse.Namespace) -> int:
    conf = settings(args)
    status = read_status(conf.state_dir)
    try:
        status["scrubber_version"] = load(allow_stub=True).version
    except ScrubberUnavailableError:
        status["scrubber_version"] = None
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
        return EXIT_OK
    agent = status.get("agent") or {}
    host = status.get("host") or {}
    last = status.get("last_batch") or {}
    lines = [
        f"enrolled: {status['enrolled']}  host: {host.get('host_id')}  server: {host.get('url')}",
        f"token rotates after {host.get('rotate_after')}, expires {host.get('expires_at')}",
        f"capture: connected={agent.get('connected')} version={agent.get('capture_version')}",
        f"capture scope: {agent.get('scope')}  bash: {agent.get('bash')}",
        f"shipper: {status.get('shipper')}",
        f"last batch: {last.get('at')} {last.get('outcome')} accepted={last.get('accepted')}",
        f"spool: {status.get('spool')}  dropped={status.get('spool_dropped')}",
        f"capture_stats: {status.get('capture_stats')}",
        f"counters: {status.get('counters')}",
        f"scrubber: {status['scrubber_version']} (server {status.get('server_scrubber_version')})",
    ]
    print("\n".join(lines))
    return EXIT_OK


# -- selftest ------------------------------------------------------------------------------------------------------


def cmd_selftest(args: argparse.Namespace) -> int:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))

    try:
        conf = settings(args)
        check("config", True, str(args.config or DEFAULT_CONFIG))
    except ClientError as error:
        check("config", False, str(error))
        conf = Settings(server=None, ca_file=None, socket=DEFAULT_SOCKET, state_dir=DEFAULT_STATE_DIR)
    try:
        scrubber = load(allow_stub=args.allow_stub)
        text, found = scrubber.scrub(f"export AWS_ACCESS_KEY_ID={CANARY}")
        redacted = CANARY not in text and sum(found.values()) > 0
        check(
            "scrubber",
            redacted and (scrubber.real or args.allow_stub),
            f"{scrubber.version}, canary redacted: {redacted}",
        )
    except ScrubberUnavailableError as error:
        scrubber = None
        check("scrubber", False, str(error))
    sock = conf.socket
    try:
        info = sock.stat()
        ok = stat.S_ISSOCK(info.st_mode) and os.access(sock, os.R_OK | os.W_OK)
        check("socket", ok, f"{sock} mode {stat.S_IMODE(info.st_mode):04o}" + ("" if ok else ", no access"))
    except OSError as error:
        check("socket", False, f"{sock}: {error.strerror}")
    state_dir = conf.state_dir
    host = None
    try:
        check_dir(state_dir)
        state = AgentState(state_dir)
        host = state.load_host()
        host_file = state_dir / "host.json"
        if host is None:
            check("state", False, f"{state_dir}: not enrolled")
        else:
            mode = stat.S_IMODE(host_file.stat().st_mode)
            check("state", mode == 0o600, f"{state_dir}, host.json mode {mode:04o}")
    except (StateError, OSError) as error:
        check("state", False, str(error))
    server = conf.server or (host or {}).get("url")
    if server:
        try:
            url = check_url(server, http_hosts=AGENT_HTTP_HOSTS)
            transport = UrllibTransport(ca_file=conf.ca_file, timeout=10.0)
            reply = transport("GET", url + "/healthz", {"User-Agent": USER_AGENT}, None)
            check("server", reply.status == 200, f"{url}/healthz {reply.status}")
            if host is not None:
                ingest = Ingest(url, AgentState(state_dir), transport=transport, max_attempts=1)
                ingest.user_agent = USER_AGENT
                config = ingest.fetch_config()
                same = scrubber is not None and config.get("scrubber_version") == scrubber.version
                check("token", True, "host token accepted")
                check("scrubber version", same, f"server {config.get('scrubber_version')}")
        except ReenrollRequiredError as error:
            check("token", False, f"refused ({error.status}): re-enrollment required")
        except (ClientError, OSError) as error:
            check("server", False, str(error)[:200])
    else:
        check("server", False, "no server configured or enrolled")
    for name, ok, detail in results:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    return EXIT_OK if all(ok for _, ok, _ in results) else EXIT_ERROR


# -- entry ---------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rogue-sensor", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    commands = p.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", type=Path, help=f"settings file (default {DEFAULT_CONFIG}, optional)")
        sub.add_argument("--state-dir", type=Path, help=f"state directory (default {DEFAULT_STATE_DIR})")

    enroll = commands.add_parser("enroll", help="enroll this host with a one-time rge_ token")
    common(enroll)
    enroll.add_argument("--server", help="server origin, https://host[:port] (http only for loopback or `proxy`)")
    enroll.add_argument("--ca-file", help="CA bundle for https")
    enroll.add_argument("--token-stdin", action="store_true", help="read the token from stdin instead of a prompt")
    enroll.add_argument("--force", action="store_true", help="replace an existing enrollment")
    enroll.set_defaults(func=cmd_enroll)

    agent = commands.add_parser("agent", help="the agent")
    agent_commands = agent.add_subparsers(dest="agent_command", required=True)
    run = agent_commands.add_parser("run", help="read capture, spool and ship (foreground)")
    common(run)
    run.add_argument("--server", help="server origin (must match the enrollment)")
    run.add_argument("--ca-file", help="CA bundle for https")
    run.add_argument("--socket", type=Path, help=f"capture socket (default {DEFAULT_SOCKET})")
    run.add_argument("--allow-stub", action="store_true", help="dev only: run with the stub scrubber")
    run.set_defaults(func=cmd_agent_run)

    status = commands.add_parser("status", help="connection, last batch and counters")
    common(status)
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.set_defaults(func=cmd_status)

    selftest = commands.add_parser("selftest", help="check scrubber, socket, state and server")
    common(selftest)
    selftest.add_argument("--server", help="server origin (default: the enrolled one)")
    selftest.add_argument("--ca-file", help="CA bundle for https")
    selftest.add_argument("--socket", type=Path, help=f"capture socket (default {DEFAULT_SOCKET})")
    selftest.add_argument("--allow-stub", action="store_true", help="accept the stub scrubber")
    selftest.set_defaults(func=cmd_selftest)

    commands.add_parser("replay", help="replay recorded sessions (see `rogue-sensor replay --help`)", add_help=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["replay"]:
        from rogue_sensor import replay  # needs pyarrow, which the agent does not install

        return replay.main(argv[1:])
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ClientError, StateError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
