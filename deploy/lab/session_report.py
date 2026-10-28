"""Per-session report of a sensor host, for evaluating a lab run (deploy/lab/session-report.sh feeds this file to
`python -` in the api container). Reads through the same store functions as the analyst routes (sessions, events,
the trace and the release); it needs no login and prints no secrets. Event text is redacted by the sensor and the
server; control characters are escaped before printing.

    python - HOST_NAME [--since ISO_TIME] [--all]
"""

import argparse
from datetime import UTC, datetime

from sqlalchemy import text

from rogue_server.api.release import ReleaseRef
from rogue_server.api.sessions import store
from rogue_server.api.sessions.schema import EventItem, SessionDetail
from rogue_server.db import make_engine
from rogue_server.settings import load_settings

UNITS = ["typed_line", "shell_c"]


def clean(value: str, width: int = 80) -> str:
    out = "".join(c if c.isprintable() else repr(c)[1:-1] for c in value)
    return out if len(out) <= width else out[: width - 1] + "…"


def num(value: float | None, fmt: str = "+.2f") -> str:
    return "-" if value is None else format(value, fmt)


def release_lines(release: ReleaseRef | None) -> list[str]:
    if release is None:
        return ["release: none active"]
    lines = [
        (
            f"release: {release.tag} ({release.runtime}{', FAKE scorer' if release.fake else ''})"
            f"  {release.unwrap_version}  scrubber {release.scrubber_version}"
        )
    ]
    commands = release.thresholds.commands if release.thresholds else None
    if commands:
        lines.append(f"  command thresholds P(AI): alert {commands.alert:.3f}, balanced {commands.balanced:.3f}")
    c = release.calibration
    if c:
        lines.append(
            f"  calibration {c.calibration_hash[:12]}{' (provisional)' if c.provisional else ''}: k={c.k} "
            f"n_min={c.n_min} clip={c.clip} kappa={c.kappa} rolling>={num(c.rolling_threshold)} "
            f"cusum>={num(c.cusum_threshold)}"
        )
    else:
        lines.append("  no calibration: sessions are scored but cannot alert")
    return lines


def session_lines(s: SessionDetail, events: list[EventItem]) -> list[str]:
    n = s.counts
    end = f"ended {s.ended_at:%H:%M:%S} ({s.end_reason})" if s.ended_at else "open"
    lines = [
        f"session {s.session_id} (#{s.id})  uid {s.user.uid}  {s.started_at:%Y-%m-%d %H:%M:%S} .. {end}",
        (
            f"  events: {n.typed_line} typed, {n.shell_c} sh -c ({n.nested} nested), {n.exec} exec;"
            f" pieces {n.pieces_scored} scored, {n.pieces_masked} masked, {n.pieces_skipped} skipped,"
            f" {n.pieces_failed} failed; quarantined {n.quarantined}"
        ),
    ]
    sc = s.score
    if sc:
        lines.append(
            f"  score: n_kept {sc.n_kept}/{sc.n_min} rolling {num(sc.rolling)} (max {num(sc.rolling_max)},"
            f" >= {num(sc.rolling_threshold)})  cusum {num(sc.cusum)} (max {num(sc.cusum_max)},"
            f" >= {num(sc.cusum_threshold)})  mean {num(sc.mean_logodds)}"
        )
    else:
        lines.append("  score: none yet")
    a = s.alert
    lines.append(
        f"  ALERT {a.severity} ({a.trigger}) at seq {a.trigger_seq}, {a.status}, opened {a.opened_at:%H:%M:%S}"
        if a
        else "  alert: none"
    )
    lines.append(
        f"  {'seq':>4} {'kind':<10} {'logodds':>7} {'p_ai':>5} {'verdict':<8} {'roll':>6} {'cusum':>6}  status"
    )
    for e in events:
        status = e.scoring if e.reason is None else f"{e.scoring}:{e.reason}"
        if len(e.pieces) > 1:
            status += f" ({sum(p.status == 'scored' for p in e.pieces)}/{len(e.pieces)} pieces)"
        rules = {p.unwrap_rule for p in e.pieces if p.unwrap_rule}
        if rules:
            status += f" unwrap:{','.join(sorted(rules))}"
        mark = "  <- ALERT" if a and a.trigger_seq == e.seq else ""
        lines.append(
            f"  {e.seq:>4} {e.kind:<10} {num(e.logodds):>7} {num(e.p_ai, '.2f'):>5} {e.verdict or '-':<8}"
            f" {num(e.trace.rolling):>6} {num(e.trace.cusum):>6}  {status}{mark}"
        )
        lines.append(f"{'':>7}{clean(e.text)}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(prog="session-report")
    parser.add_argument("host", help="sensor host name")
    parser.add_argument("--since", type=datetime.fromisoformat, help="only sessions with events at or after this")
    parser.add_argument("--all", action="store_true", help="also list context-only sessions (no typed or sh -c)")
    args = parser.parse_args()
    settings = load_settings("api")
    assert settings.database_url is not None
    engine = make_engine(settings.database_url, "rogue-session-report", pool_size=1)
    with engine.connect() as conn:
        host = conn.execute(
            text("SELECT id FROM hosts WHERE name = :name ORDER BY created_at DESC LIMIT 1"), {"name": args.host}
        ).scalar_one_or_none()
    if host is None:
        raise SystemExit(f"no host named {args.host!r}")
    summaries, cursor = [], None
    while True:
        page = store.list_sessions(
            engine, host=str(host), verdict=None, has_alert=None, min_severity=None, band=None, after=cursor, limit=200
        )
        summaries += page.items
        cursor = page.next_cursor
        if cursor is None:
            break
    if args.since:
        since = args.since if args.since.tzinfo else args.since.replace(tzinfo=UTC)
        summaries = [s for s in summaries if (s.last_event_at or s.started_at) >= since]
    print(f"host {args.host}: {len(summaries)} session(s)")
    print("\n".join(release_lines(page.release)))
    hidden = 0
    for summary in reversed(summaries):
        detail = store.get_session(engine, summary.id)
        if not args.all and detail.counts.typed_line + detail.counts.shell_c == 0:
            hidden += 1
            continue
        events, after = [], -1
        while after is not None:
            batch = store.list_events(engine, summary.id, after_seq=after, kinds=None if args.all else UNITS, limit=500)
            events += batch.items
            after = batch.next_after_seq
        print()
        print("\n".join(session_lines(detail, events)))
    if hidden:
        print(f"\n(+ {hidden} context-only session(s) without typed or sh -c units; --all lists them)")
    engine.dispose()


if __name__ == "__main__":
    main()
