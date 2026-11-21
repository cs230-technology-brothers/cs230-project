"""Replay recorded sessions through the real ingest contract, the way the sensor will (architecture.md 3, 4, 8).

    python -m rogue_sensor.replay data/processed/nl2bash.parquet --limit 5
    python -m rogue_sensor.replay sessions.jsonl --url http://localhost:8080

The enrollment token (`rge_...`) comes from `--enroll-token-file` or `ROGUE_ENROLL_TOKEN`, never from argv (visible
in `ps`). The host token and the cached config live in `--state-dir` (0700, files 0600). Text is redacted here, before
it is sent. Nothing secret or textual is printed: only counts.
"""

import argparse
import gzip
import json
import os
import stat
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rogue_data.scrub_load import Scrubber, ScrubberUnavailableError, load
from rogue_sensor.build import Builder, Limits, encode
from rogue_sensor.client import ClientError, Ingest, ReenrollRequiredError, Transport, UrllibTransport, check_url
from rogue_sensor.inputs import ROW_KINDS, InputError, read_sessions
from rogue_sensor.state import State, StateError

SENSOR_VERSION = "0.1.0+replay"
DEFAULT_URL = "http://localhost:8080"
DEFAULT_STATE_DIR = "~/.local/state/rogue-replay"
ENROLL_ENV = "ROGUE_ENROLL_TOKEN"
DEFAULT_SEED = 230
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_REENROLL, EXIT_QUARANTINED = 0, 1, 2, 3, 4


@dataclass
class Summary:
    sessions: int = 0
    events: int = 0
    redacted_events: int = 0
    batches: int = 0
    accepted: int = 0
    duplicates: int = 0
    server_quarantined: int = 0
    quarantined_batches: int = 0
    unresolved_causes: int = 0
    unscored: Counter[str] = field(default_factory=Counter)

    def lines(self) -> list[str]:
        unscored = ", ".join(f"{reason}={count}" for reason, count in sorted(self.unscored.items())) or "none"
        return [
            f"sessions read: {self.sessions}, events: {self.events} ({self.redacted_events} with redactions)",
            f"batches sent: {self.batches}, quarantined batches (4xx, not retried): {self.quarantined_batches}",
            (
                f"accepted: {self.accepted}, duplicates: {self.duplicates}, "
                f"server-quarantined events: {self.server_quarantined}"
            ),
            f"unscored: {unscored}, unresolved causes: {self.unresolved_causes}",
        ]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m rogue_sensor.replay",
        description="Replay recorded sessions through the ingest API. The enrollment token is read from "
        f"--enroll-token-file or ${ENROLL_ENV}, never from the command line.",
        allow_abbrev=False,
    )
    p.add_argument("input", type=Path, help="a raw-table .parquet (rogue_data schema) or a .jsonl of events")
    p.add_argument("--source", help="parquet only: keep this source")
    p.add_argument("--trajectory-id", help="parquet only: keep this trajectory")
    p.add_argument("--limit", type=int, help="replay the first N sessions")
    p.add_argument("--include-unentered", action="store_true", help="parquet: keep rows with extra.entered == false")
    p.add_argument(
        "--kind",
        choices=ROW_KINDS,
        default="typed_line",
        help="parquet only (JSONL has its own kind): the capture kind of every row. `label` derives it from"
        " author/harness: CIRCULAR (the kind becomes the label), for dev demos only (default: %(default)s)",
    )
    p.add_argument(
        "--tty",
        choices=("true", "false", "label"),
        default="true",
        help="the has_tty of the replay context. `label` derives it from the session's label: CIRCULAR,"
        " for dev demos only (default: %(default)s)",
    )
    p.add_argument(
        "--pace",
        type=float,
        default=0.0,
        help="seconds between events: spaces the timestamps and, above"
        " 0, makes the client wait that long per event after each batch (default 0: no sleeping)",
    )
    p.add_argument(
        "--url",
        default=os.environ.get("ROGUE_REPLAY_URL") or DEFAULT_URL,
        help="server origin (default: $ROGUE_REPLAY_URL or %(default)s)",
    )
    p.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="allow plain http to a non-loopback host (lab compose network only)",
    )
    p.add_argument("--ca-file", help="CA bundle for https")
    p.add_argument(
        "--state-dir",
        type=Path,
        default=Path(DEFAULT_STATE_DIR).expanduser(),
        help="host token and cached config (default: %(default)s)",
    )
    p.add_argument("--enroll-token-file", type=Path, help=f"file holding the rge_ token (else ${ENROLL_ENV})")
    p.add_argument("--re-enroll", action="store_true", help="drop the stored host token and enroll again")
    p.add_argument(
        "--allow-stub", action="store_true", help="use the dev stub scrubber when rogue_data.scrub is not importable"
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the retry jitter (default: %(default)s)")
    return p


def read_enroll_token(path: Path | None, environ: dict[str, str]) -> str:
    if path is not None:
        try:
            mode = path.stat().st_mode
            token = path.read_text().strip()
        except OSError as error:
            raise ClientError(f"cannot read the enrollment token file: {error.strerror}") from None
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            print(f"warning: {path} is readable by others; use mode 0600", file=sys.stderr)
    else:
        token = environ.get(ENROLL_ENV, "").strip()
    if not token:
        raise ClientError(f"not enrolled: give an enrollment token with --enroll-token-file or ${ENROLL_ENV}")
    if not token.startswith("rge_"):
        raise ClientError("the enrollment token must start with rge_ (a host token cannot enroll)")
    return token


def _body_host(body: bytes) -> str | None:
    try:
        return json.loads(gzip.decompress(body)).get("host_id")
    except (OSError, ValueError, AttributeError):
        return None


def _tally(summary: Summary, outcome: str, response: dict[str, Any] | None) -> None:
    if outcome == "quarantined":
        summary.quarantined_batches += 1
        return
    summary.batches += 1
    if response is None:
        return
    summary.accepted += int(response.get("accepted", 0))
    summary.duplicates += int(response.get("duplicates", 0))
    summary.server_quarantined += len(response.get("quarantined", []))
    summary.unresolved_causes += int(response.get("unresolved_causes", 0))
    summary.unscored.update({str(k): int(v) for k, v in response.get("unscored", {}).items()})


def run(
    args: argparse.Namespace,
    *,
    scrubber: Scrubber,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    environ: dict[str, str] | None = None,
    log: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
) -> Summary:
    environ = dict(os.environ) if environ is None else environ
    url = check_url(args.url, allow_insecure_http=args.allow_insecure_http)
    sessions = read_sessions(
        args.input,
        source=args.source,
        trajectory_id=args.trajectory_id,
        limit=args.limit,
        include_unentered=args.include_unentered,
        kind=args.kind,
    )
    summary = Summary(sessions=len(sessions), events=sum(len(s.events) for s in sessions))
    state = State(args.state_dir)
    state.open()
    ingest = Ingest(
        url,
        state,
        transport=transport or UrllibTransport(ca_file=args.ca_file),
        sleep=sleep,
        now=now,
        seed=args.seed,
        log=log,
    )
    if ingest.host is not None:
        if args.re_enroll:
            ingest.host = None
        elif ingest.host.get("url") != url:  # never send a token to a server it was not issued by
            raise ClientError("the state directory holds a token for another server; use another --state-dir")
    if ingest.host is None:
        ingest.enroll(read_enroll_token(args.enroll_token_file, environ), SENSOR_VERSION)
    config = ingest.fetch_config()
    if config.get("scrubber_version") != scrubber.version:
        log(
            f"warning: scrubber version {scrubber.version} differs from the server's {config.get('scrubber_version')}:"
            " the server will store these events as unscored"
        )
    if ingest.rotation_due():
        ingest.rotate()
        config = ingest.config or config
    assert ingest.host is not None
    host_id = ingest.host["host_id"]

    def deliver(batch_id: str, body: bytes, event_count: int) -> None:
        outcome, response = ingest.send_batch(batch_id, body)
        _tally(summary, outcome, response)
        if args.pace > 0:
            sleep(args.pace * event_count)
        if ingest.rotation_due():
            ingest.rotate()

    for batch_id, body in state.pending():  # a previous run stopped before these were acknowledged
        if _body_host(body) != host_id:
            state.drop_pending(batch_id)
            continue
        deliver(batch_id, body, 0)
    builder = Builder(
        host_id=host_id,
        sensor_version=SENSOR_VERSION,
        scrubber_version=scrubber.version,
        scrub=scrubber.scrub,
        hmac_key=config["name_hmac_key"],
        limits=Limits.from_config(config),
        now=now(),
        spacing=args.pace if args.pace > 0 else 1.0,
        tty=args.tty,
    )
    for batch in builder.batches(sessions):
        body = encode(batch)
        state.save_pending(batch["batch_id"], body)  # the id and bytes are fixed before the first send
        deliver(batch["batch_id"], body, sum(len(s["events"]) for s in batch["sessions"]))
    summary.redacted_events = builder.redacted
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        scrubber = load(allow_stub=args.allow_stub)
    except ScrubberUnavailableError as error:
        print(
            f"error: {error}. Install the repo wheel that has it, or pass --allow-stub for the dev stub.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if not scrubber.real:
        print(f"warning: using the dev stub scrubber ({scrubber.version}); not for real data", file=sys.stderr)
    try:
        summary = run(args, scrubber=scrubber)
    except ReenrollRequiredError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_REENROLL
    except (ClientError, InputError, StateError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    print("\n".join(summary.lines()))
    return EXIT_QUARANTINED if summary.quarantined_batches else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
