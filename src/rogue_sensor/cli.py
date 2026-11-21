"""`rogue-sensor`: the one entry point of the host side.

    rogue-sensor enroll --server URL [--token-stdin]   enroll this host and start the services (root; token from a
                                                       no-echo prompt or stdin)
    rogue-sensor start | stop | restart                the two systemd units (root)
    rogue-sensor status                                units, connection, last batch, counters (no secrets, no text)
    rogue-sensor selftest                              scrubber, socket, state, server reachability
    rogue-sensor uninstall [--yes]                     remove the sensor, its data and its users (root)
    rogue-sensor agent run                             run the agent (reads rogue-capture's socket; the unit runs it)
    rogue-sensor replay ...                            the replay client (python -m rogue_sensor.replay)

Settings come from `/etc/rogue/sensor.toml` (`--config`; keys `server`, `ca_file`, `socket`, `state_dir`,
`allow_insecure_http`, and `scope`, `lab_host` for rogue-capture), overridden by flags. The enrollment token is never
taken from argv or the environment. Run as root, `enroll`, `status` and `selftest` do their state work as the service
user `rogue`, so the state keeps its owner and that work is not captured (capture excludes the agent's uid).
"""

import argparse
import getpass
import json
import os
import pwd
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from rogue_data.scrub_load import Scrubber, ScrubberUnavailableError, load
from rogue_sensor.agent import (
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
CONFIG_KEYS = {"server": str, "ca_file": str, "socket": str, "state_dir": str, "allow_insecure_http": bool}
CAPTURE_KEYS = {"scope": str, "lab_host": bool}  # read by rogue-capture; the agent only checks their type
EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
CANARY = "AKIA" + "IOSFODNN7EXAMPLE"  # the AWS documentation example key: fake, matches the scrubber
SERVICE_USER = "rogue"
UNITS = ("rogue-capture.service", "rogue-agent.service")
AGENT_DROPIN = Path("/etc/systemd/system/rogue-agent.service.d/20-server.conf")
UNINSTALL = Path("/opt/rogue/uninstall.sh")
SAFE_ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"}


def load_config(path: Path | None) -> dict[str, Any]:
    """The agent's TOML settings; a missing default file is an empty config, a missing explicit one an error."""
    target = path or DEFAULT_CONFIG
    try:
        raw = tomllib.loads(target.read_text())
    except FileNotFoundError:
        if path is not None:
            raise ClientError(f"config file {path} not found") from None
        return {}
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ClientError(f"cannot read the config file {target}: {error}") from None
    unknown = sorted(set(raw) - set(CONFIG_KEYS) - set(CAPTURE_KEYS))
    if unknown:
        raise ClientError(f"unknown keys in {target}: {', '.join(unknown)}")
    for key, kind in {**CONFIG_KEYS, **CAPTURE_KEYS}.items():
        if key in raw and not isinstance(raw[key], kind):
            raise ClientError(f"{key} in {target} must be a {'string' if kind is str else 'boolean'}")
    return {key: value for key, value in raw.items() if key in CONFIG_KEYS}


@dataclass(frozen=True)
class Settings:
    server: str | None
    ca_file: str | None
    socket: Path
    state_dir: Path
    allow_insecure_http: bool = False  # plain http to a non-loopback server (the lab compose network only)


def settings(args: argparse.Namespace) -> Settings:
    config = load_config(args.config)
    return Settings(
        server=getattr(args, "server", None) or config.get("server"),
        ca_file=getattr(args, "ca_file", None) or config.get("ca_file"),
        socket=Path(getattr(args, "socket", None) or config.get("socket") or DEFAULT_SOCKET),
        state_dir=Path(args.state_dir or config.get("state_dir") or DEFAULT_STATE_DIR),
        allow_insecure_http=getattr(args, "allow_insecure_http", False) or config.get("allow_insecure_http", False),
    )


def scrubber_or_exit(allow_stub: bool) -> Scrubber:
    try:
        scrubber = load(allow_stub=allow_stub)
    except ScrubberUnavailableError as error:
        raise ClientError(f"{error}; the agent never ships unscrubbed text") from None
    if not scrubber.real:
        print(f"warning: using the dev stub scrubber ({scrubber.version}); not for real data", file=sys.stderr)
    return scrubber


# -- the installed service (install.sh layout) ---------------------------------------------------------------------


def is_root() -> bool:
    return os.geteuid() == 0


def require_root(command: str) -> None:
    if not is_root():
        raise ClientError(f"`{command}` manages the system services and needs root: sudo rogue-sensor {command} ...")


def common_args(args: argparse.Namespace) -> list[str]:
    out = []
    if args.config is not None:
        out += ["--config", str(args.config.absolute())]
    if args.state_dir is not None:
        out += ["--state-dir", str(args.state_dir.absolute())]
    return out


def as_service_user(argv: list[str], *, stdin: str | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    """Run `rogue-sensor <argv>` as the service user, with a clean environment, from /."""
    try:
        user = pwd.getpwnam(SERVICE_USER)
    except KeyError:
        raise ClientError(f"no user {SERVICE_USER}: run install.sh first") from None
    return subprocess.run(
        [sys.executable, "-I", "-B", "-m", "rogue_sensor", *argv],
        user=user.pw_uid,
        group=user.pw_gid,
        extra_groups=[],
        cwd="/",
        env=SAFE_ENV,
        input=stdin,
        text=True,
        capture_output=capture,
        check=False,
    )


def systemctl(*argv: str) -> None:
    done = subprocess.run(["systemctl", *argv], env=SAFE_ENV, check=False)
    if done.returncode:
        raise ClientError(
            f"systemctl {' '.join(argv)} failed ({done.returncode}); see journalctl -u rogue-capture -u rogue-agent"
        )


def unit_states() -> dict[str, str]:
    """`enabled/active` per unit; empty without systemctl."""
    states = {}
    for unit in UNITS:
        try:
            parts = [
                subprocess.run(
                    ["systemctl", verb, unit], env=SAFE_ENV, capture_output=True, text=True, check=False
                ).stdout.strip()
                or "unknown"
                for verb in ("is-enabled", "is-active")
            ]
        except FileNotFoundError:
            return {}
        states[unit] = "/".join(parts)
    return states


def write_agent_network(url: str) -> None:
    """Let rogue-agent.service (IPAddressDeny=any) reach the server's current addresses and the DNS resolvers."""
    parts = urlsplit(url)
    allowed: set[str] = set()
    try:
        for *_, address in socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP):
            allowed.add(str(address[0]).split("%")[0])
    except OSError as error:
        raise ClientError(f"cannot resolve {parts.hostname}: {error}") from None
    try:
        for line in Path("/etc/resolv.conf").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] == "nameserver":
                allowed.add(fields[1].split("%")[0])
    except OSError:
        pass
    AGENT_DROPIN.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    tmp = AGENT_DROPIN.with_suffix(".tmp")
    tmp.write_text(
        f"# Written by rogue-sensor enroll/start/restart: the server {parts.hostname} and the DNS resolvers.\n"
        f"[Service]\nIPAddressAllow={' '.join(sorted(allowed))}\n"
    )
    tmp.chmod(0o644)
    tmp.replace(AGENT_DROPIN)


def service_status(args: argparse.Namespace) -> dict[str, Any]:
    """`status --json` of the agent state, read as the service user."""
    done = as_service_user(["status", "--json", "--here", *common_args(args)], capture=True)
    if done.returncode:
        raise ClientError(done.stderr.strip().removeprefix("error: ") or "status failed")
    return json.loads(done.stdout)


def wait_connected(args: argparse.Namespace, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if (service_status(args).get("agent") or {}).get("connected"):
                return True
        except (ClientError, ValueError):
            pass
        time.sleep(1)
    return False


def cmd_service(args: argparse.Namespace) -> int:
    """start, stop, restart: both units, in dependency order (systemd orders them)."""
    require_root(args.command)
    if args.command in ("start", "restart"):
        url = (service_status(args).get("host") or {}).get("url")
        if not url:
            raise ClientError("not enrolled: sudo rogue-sensor enroll --server URL")
        write_agent_network(check_url(url, allow_insecure_http=settings(args).allow_insecure_http))
        systemctl("daemon-reload")
    systemctl(args.command, *UNITS)
    print("  ".join(f"{unit} {state}" for unit, state in unit_states().items()))
    return EXIT_OK


def cmd_uninstall(args: argparse.Namespace) -> int:
    require_root("uninstall")
    if not UNINSTALL.is_file():
        raise ClientError(f"{UNINSTALL} not found: this is not an install.sh installation")
    if not args.yes:
        answer = input("Remove the ROGUE sensor, its spool and its host token from this machine? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("nothing removed")
            return EXIT_ERROR
    sys.stdout.flush()
    os.execve("/bin/sh", ["sh", str(UNINSTALL), "--yes"], SAFE_ENV)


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
    if args.no_service:
        return enroll_state(args)
    require_root("enroll")
    conf = settings(args)
    if not conf.server:
        raise ClientError("give --server URL (or `server` in the config file)")
    url = check_url(conf.server, allow_insecure_http=conf.allow_insecure_http)
    if args.allow_insecure_http and not load_config(args.config).get("allow_insecure_http"):
        raise ClientError(
            "the agent service reads allow_insecure_http from the config file only:"
            " re-run install.sh --allow-insecure-http (lab compose network only)"
        )
    token = read_token(args.token_stdin)
    # Reachable before the one-time token is spent.
    try:
        reply = UrllibTransport(ca_file=conf.ca_file, timeout=10.0)(
            "GET", url + "/healthz", {"User-Agent": USER_AGENT}, None
        )
    except (ClientError, OSError) as error:
        raise ClientError(f"server {url} not reachable: {str(error)[:200]}") from None
    if reply.status != 200:
        raise ClientError(f"server {url}/healthz answered {reply.status}")
    state_dir = conf.state_dir.absolute()
    try:
        user = pwd.getpwnam(SERVICE_USER)
    except KeyError:
        raise ClientError(f"no user {SERVICE_USER}: run install.sh first") from None
    try:
        state_dir.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        os.mkdir(state_dir, 0o700)
    except FileExistsError:
        pass  # the child checks it as the service user: a real 0700 directory it owns, never a symlink
    except OSError as error:
        raise ClientError(f"cannot create the state directory {state_dir}: {error.strerror}") from None
    else:
        os.chown(state_dir, user.pw_uid, user.pw_gid, follow_symlinks=False)
    child = ["enroll", "--no-service", "--token-stdin", "--server", url, *common_args(args)]
    if conf.ca_file:
        child += ["--ca-file", conf.ca_file]
    if args.force:
        child.append("--force")
    done = as_service_user(child, stdin=token + "\n")
    del token
    if done.returncode:
        return EXIT_ERROR
    write_agent_network(url)
    systemctl("daemon-reload")
    systemctl("enable", "--now", *UNITS)
    if not wait_connected(args):
        print(
            "warning: the agent has not connected to capture yet; see journalctl -u rogue-capture -u rogue-agent",
            file=sys.stderr,
        )
    code = as_service_user(["selftest", "--here", *common_args(args)]).returncode
    print()
    print_status({**service_status(args), "units": unit_states()})
    return code


def enroll_state(args: argparse.Namespace) -> int:
    """Enroll into the state directory as the current user, without touching systemd."""
    conf = settings(args)
    if not conf.server:
        raise ClientError("give --server URL (or `server` in the config file)")
    url = check_url(conf.server, allow_insecure_http=conf.allow_insecure_http)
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
    config = ingest.fetch_config()
    assert ingest.host is not None
    print(f"enrolled as host {ingest.host['host_id']} at {url}; state in {conf.state_dir}", file=sys.stderr)
    try:
        ours = load(allow_stub=False).version
    except ScrubberUnavailableError:
        ours = None
    if config.get("scrubber_version") != ours:
        raise ClientError(
            f"the server expects scrubber {config.get('scrubber_version')}, this sensor has {ours}:"
            " install the sensor package that matches the server's model release"
        )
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
        allow_insecure_http=conf.allow_insecure_http,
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
        db = sqlite3.connect(f"file:{quote(str(spool.absolute()))}?mode=ro", uri=True)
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
    if is_root() and not args.here:
        status = service_status(args)
    else:
        conf = settings(args)
        try:
            status = read_status(conf.state_dir)
        except StateError as error:
            raise ClientError(f"{error} (run as root: sudo rogue-sensor status)") from None
        try:
            status["scrubber_version"] = load(allow_stub=True).version
        except ScrubberUnavailableError:
            status["scrubber_version"] = None
    if not args.here:
        status["units"] = unit_states()
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        print_status(status)
    return EXIT_OK


def print_status(status: dict[str, Any]) -> None:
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
    if status.get("units"):
        lines.insert(0, "units: " + "  ".join(f"{unit} {state}" for unit, state in status["units"].items()))
    print("\n".join(lines))


# -- selftest ------------------------------------------------------------------------------------------------------


def cmd_selftest(args: argparse.Namespace) -> int:
    if is_root() and not args.here:
        return as_service_user([*args.argv, "--here"]).returncode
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
            url = check_url(server, allow_insecure_http=conf.allow_insecure_http)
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

    def insecure(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--allow-insecure-http",
            action="store_true",
            help="lab compose network only: plain http to a non-loopback server (or allow_insecure_http = true)",
        )

    enroll = commands.add_parser("enroll", help="enroll this host with a one-time rge_ token and start the services")
    common(enroll)
    insecure(enroll)
    enroll.add_argument("--server", help="server origin, https://host[:port] (http only for loopback, or opted in)")
    enroll.add_argument("--ca-file", help="CA bundle for https")
    enroll.add_argument("--token-stdin", action="store_true", help="read the token from stdin instead of a prompt")
    enroll.add_argument("--force", action="store_true", help="replace an existing enrollment")
    enroll.add_argument(
        "--no-service", action="store_true", help="only enroll the state directory, as the current user (no systemd)"
    )
    enroll.set_defaults(func=cmd_enroll)

    for name, text in (("start", "start"), ("stop", "stop"), ("restart", "restart")):
        service = commands.add_parser(name, help=f"{text} rogue-capture.service and rogue-agent.service (root)")
        common(service)
        service.set_defaults(func=cmd_service)

    uninstall = commands.add_parser("uninstall", help="remove the units, /opt/rogue, /etc/rogue, /var/lib/rogue, users")
    uninstall.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    uninstall.set_defaults(func=cmd_uninstall)

    agent = commands.add_parser("agent", help="the agent")
    agent_commands = agent.add_subparsers(dest="agent_command", required=True)
    run = agent_commands.add_parser("run", help="read capture, spool and ship (foreground)")
    common(run)
    run.add_argument("--server", help="server origin (must match the enrollment)")
    run.add_argument("--ca-file", help="CA bundle for https")
    run.add_argument("--socket", type=Path, help=f"capture socket (default {DEFAULT_SOCKET})")
    run.add_argument("--allow-stub", action="store_true", help="dev only: run with the stub scrubber")
    insecure(run)
    run.set_defaults(func=cmd_agent_run)

    status = commands.add_parser("status", help="units, connection, last batch and counters")
    common(status)
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.add_argument("--here", action="store_true", help=argparse.SUPPRESS)  # as this user, without the units
    status.set_defaults(func=cmd_status)

    selftest = commands.add_parser("selftest", help="check scrubber, socket, state and server")
    common(selftest)
    selftest.add_argument("--server", help="server origin (default: the enrolled one)")
    selftest.add_argument("--ca-file", help="CA bundle for https")
    selftest.add_argument("--socket", type=Path, help=f"capture socket (default {DEFAULT_SOCKET})")
    selftest.add_argument("--allow-stub", action="store_true", help="accept the stub scrubber")
    insecure(selftest)
    selftest.add_argument("--here", action="store_true", help=argparse.SUPPRESS)  # as this user
    selftest.set_defaults(func=cmd_selftest)

    commands.add_parser("replay", help="replay recorded sessions (see `rogue-sensor replay --help`)", add_help=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["replay"]:
        from rogue_sensor import replay  # needs pyarrow, which the agent does not install

        return replay.main(argv[1:])
    args = parser().parse_args(argv)
    args.argv = argv
    try:
        return args.func(args)
    except (ClientError, StateError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
