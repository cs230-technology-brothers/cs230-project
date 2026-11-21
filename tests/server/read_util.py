"""Seeding for the read and triage API tests: hosts, sessions, events, scores, a release and alerts, written through the
owner engine the way ingest and the worker would leave them."""

import json
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from rogue_server import scrub

from .auth_util import AuthApp

NOW = datetime.now(UTC).replace(microsecond=0)
SESSIONS, ALERTS, MODEL, HOSTS = "/api/v1/sessions", "/api/v1/alerts", "/api/v1/model", "/api/v1/hosts"
THRESHOLDS = {"commands": {"alert": 0.9964, "balanced": 0.0454}, "windows": {"alert": 0.9, "balanced": 0.1}}
CALIBRATION = {
    "k": 3,
    "n_min": 2,
    "L": 10,
    "kappa": 0.5,
    "T_R": 2.0,
    "h": 6.0,
    "A_ref": 4.0,
    "alpha": 0.01,
    "fa_count": 1,
    "fa_n": 200,
    "fa_upper95": 0.02,
    "provisional": True,
}
RULE = "claude-code-eval-v1"
WRAPPED = "eval '<script>alert(1)</script>' < /dev/null && pwd -P >| /tmp/claude-1-cwd"
UNTRUSTED = '<img src=x onerror=alert(1)> & &amp; "quoted" \\u202e <REDACTED:token> \u202e'


@dataclass
class Release:
    tag: str
    calibration_hash: str


class Seed:
    def __init__(self, app: AuthApp) -> None:
        self.app = app
        self.q = app.q

    def activate(self, *, calibration: dict[str, Any] | None = CALIBRATION, runtime: str = "cpu-fp32") -> Release:
        """Register a release (and a calibration) and make it the active one."""
        tag, calib = f"read-{secrets.token_hex(4)}", f"calib-{secrets.token_hex(4)}"
        self.q(
            "INSERT INTO model_releases (tag, sha256, scrubber_version, unwrap_version, thresholds)"
            " VALUES (:t, :s, :v, 'unwrap-abc', CAST(:th AS jsonb))",
            t=tag,
            s="0" * 64,
            v=scrub.SCRUBBER_VERSION,
            th=json.dumps(THRESHOLDS),
        )
        if calibration is not None:
            self.q(
                "INSERT INTO calibrations (calibration_hash, tag, calibration) VALUES (:c, :t, CAST(:j AS jsonb))",
                c=calib,
                t=tag,
                j=json.dumps(calibration),
            )
        self.q("DELETE FROM active_release")
        self.q(
            "INSERT INTO active_release (tag, runtime, calibration_hash) VALUES (:t, :r, :c)",
            t=tag,
            r=runtime,
            c=calib if calibration is not None else None,
        )
        return Release(tag, calib)

    def host(
        self,
        *,
        status: str = "active",
        seen: datetime | None | Literal["now"] = "now",
        name: str | None = None,
        **cols: Any,
    ) -> str:
        """`seen` defaults to the moment of the call, not to `NOW` (fixed at import): a suite that runs for minutes
        would otherwise age every default host past the 3 minute silent threshold."""
        if seen == "now":
            seen = datetime.now(UTC)
        host_id = self.q(
            "INSERT INTO hosts (name, kind, status, last_seen_at, scrubber_version, capture_stats)"
            " VALUES (:n, 'sensor', :s, :seen, :v, CAST(:stats AS jsonb)) RETURNING id",
            n=name or f"read-{secrets.token_hex(5)}",
            s=status,
            seen=seen,
            v=scrub.SCRUBBER_VERSION,
            stats=json.dumps(cols.pop("capture_stats", {})),
        )[0].id
        for column, value in cols.items():
            self.q(f"UPDATE hosts SET {column} = :v WHERE id = :h", v=value, h=host_id)
        return str(host_id)

    def session(
        self,
        host_id: str,
        *,
        last: datetime | None,
        started: datetime | None = None,
        verdict: str | None = None,
        quarantined: int = 0,
        context: dict[str, Any] | None = None,
    ) -> int:
        sid = uuid.uuid4()
        pk = self.q(
            "INSERT INTO sessions (host_id, session_id, root_session_id, started_at, last_event_at, uid, name_hmac,"
            " n_events, verdict, scrub_quarantined) VALUES (:h, :s, :s, :st, :l, 1000, :hm, 0, :v, :q) RETURNING id",
            h=host_id,
            s=sid,
            st=started or (last - timedelta(minutes=5) if last else NOW),
            l=last,
            hm="a" * 32,
            v=verdict,
            q=quarantined,
        )[0].id
        if context is not None:
            self.q(
                "INSERT INTO session_context (session_pk, context) VALUES (:p, CAST(:c AS jsonb))",
                p=pk,
                c=json.dumps(context),
            )
        return int(pk)

    def event(
        self,
        pk: int,
        seq: int,
        kind: str,
        text: str,
        *,
        nested_in: int | None = None,
        status: str = "ok",
        context: dict[str, Any] | None = None,
    ) -> int:
        event_id = self.q(
            "INSERT INTO events (session_pk, seq, ts, kind, text, redactions, nested_in, status)"
            " VALUES (:p, :s, :ts, :k, :t, CAST(:r AS jsonb), :n, :st) RETURNING id",
            p=pk,
            s=seq,
            ts=NOW + timedelta(seconds=seq),
            k=kind,
            t=text,
            r=json.dumps({"token": 1} if "<REDACTED:token>" in text else {}),
            n=nested_in,
            st=status,
        )[0].id
        if context is not None:
            self.q(
                "INSERT INTO event_context (event_id, context, is_shell) VALUES (:e, CAST(:c AS jsonb), true)",
                e=event_id,
                c=json.dumps(context),
            )
        self.q("UPDATE sessions SET n_events = n_events + 1 WHERE id = :p", p=pk)
        return int(event_id)

    def score(
        self,
        event_id: int,
        part: int,
        kind: str,
        logodds: float | None,
        release: Release | str,
        *,
        status: str = "scored",
        reason: str | None = None,
        rule: str | None = None,
    ) -> None:
        self.q(
            "INSERT INTO scores (event_id, part, kind, model_tag, runtime, status, reason, unwrap_version, unwrap_rule,"
            " logodds) VALUES (:e, :p, :k, :t, 'cpu-fp32', :s, :r, :u, :rule, :l)",
            e=event_id,
            p=part,
            k=kind,
            t=release if isinstance(release, str) else release.tag,
            s=status,
            r=reason,
            u="unwrap-abc" if rule else None,
            rule=rule,
            l=logodds,
        )

    def session_score(self, pk: int, tag: str, calibration_hash: str | None, **values: Any) -> None:
        columns = {"n_kept": 0, "rolling": None, "rolling_max": None, "cusum": None, "cusum_max": None}
        columns |= {"mean_logodds": None, "trigger_seq": None} | values
        self.q(
            "INSERT INTO session_scores (session_pk, model_tag, runtime, calibration_hash, n_kept, rolling,"
            " rolling_max, cusum, cusum_max, mean_logodds, trigger_seq)"
            " VALUES (:p, :t, 'cpu-fp32', :c, :n_kept, :rolling, :rolling_max, :cusum, :cusum_max, :mean_logodds,"
            " :trigger_seq)",
            p=pk,
            t=tag,
            c=calibration_hash,
            **columns,
        )

    def alert(
        self,
        pk: int,
        severity: str,
        status: str = "new",
        *,
        opened: datetime = NOW,
        snapshot: dict[str, Any] | None = None,
        calibration_hash: str | None = None,
    ) -> str:
        return str(
            self.q(
                "INSERT INTO alerts (session_pk, calibration_hash, status, severity, trigger, trigger_seq, snapshot,"
                " opened_at, updated_at) VALUES (:p, :c, :s, :v, 'rolling', 4, CAST(:j AS jsonb), :o, :o) RETURNING id",
                p=pk,
                c=calibration_hash,
                s=status,
                v=severity,
                j=json.dumps(snapshot or {}),
                o=opened,
            )[0].id
        )


@dataclass
class World:
    """One host with the sessions the read tests look at, scored under an active release."""

    release: Release
    host: str
    other_host: str
    agent: int  # high alert, new; the scored scenario
    older: int  # high alert, new, opened earlier
    human: int  # low alert, triaged, verdict human
    quiet: int  # no alert, verdict agent, scrub_quarantined 3 (ties on last_event_at with `human`)
    empty: int  # no events, last_event_at null
    remote: int  # on `other_host`, medium alert
    alerts: dict[str, str]  # name -> alert id
    events: dict[str, int]


def build(seed: Seed) -> World:
    release = seed.activate()
    host = seed.host(name=f"<b>lab</b>-{secrets.token_hex(3)}")
    other = seed.host(seen=NOW - timedelta(minutes=10))
    leaky = {"comm": "bash", "parent_comm": "parentcanary", "pid": 4242, "cwd": "/ctxcanary/cwd", "argv": ["ctxcanary"]}

    agent = seed.session(
        host,
        last=NOW + timedelta(minutes=50),
        context={"has_tty": False, "anchor_comm": "node"},
    )
    e0 = seed.event(agent, 0, "typed_line", "ls -la", context=leaky)
    e1 = seed.event(agent, 1, "shell_c", WRAPPED)
    e2 = seed.event(agent, 2, "exec", "claude --dangerously-skip-permissions")
    e3 = seed.event(agent, 3, "shell_c", "echo nested", nested_in=e1)
    e4 = seed.event(agent, 4, "typed_line", UNTRUSTED)
    e5 = seed.event(agent, 5, "typed_line", "[scrub timeout]", status="quarantined")
    e6 = seed.event(agent, 6, "typed_line", "whoami")
    seed.score(e0, 0, "typed_line", -5.0, release)
    seed.score(e0, 0, "typed_line", 9.0, "an-older-release")
    seed.score(e1, 0, "shell_c", 8.0, release, rule=RULE)
    seed.score(e3, 0, "shell_c", None, release, status="skipped", reason="nested_unit")
    seed.score(e4, 0, "typed_line", 2.0, release)
    seed.score(e4, 1, "typed_line", 6.0, release)
    seed.session_score(
        agent,
        release.tag,
        release.calibration_hash,
        n_kept=4,
        rolling=5.3333,
        rolling_max=5.3333,
        cusum=14.5,
        cusum_max=14.5,
        mean_logodds=2.75,
        trigger_seq=4,
    )
    seed.session_score(agent, release.tag, None, n_kept=4, rolling=1.0)  # an uncalibrated row must lose
    seed.session_score(agent, "an-older-release", None, n_kept=1, rolling=9.0)
    snapshot = {
        "release_tag": release.tag,
        "R": 5.3333,
        "R_max": 5.3333,
        "S": 14.5,
        "T_R": 2.0,
        "h": 6.0,
        "margin": 1.2,
    }
    snapshot |= {"provisional": True, "calibration_hash": release.calibration_hash, "runtime": "cpu-fp32"}
    a_agent = seed.alert(
        agent, "high", opened=NOW - timedelta(hours=1), snapshot=snapshot, calibration_hash=release.calibration_hash
    )

    older = seed.session(host, last=NOW + timedelta(minutes=40))
    a_older = seed.alert(older, "high", opened=NOW - timedelta(hours=2))

    human = seed.session(host, last=NOW + timedelta(minutes=30), verdict="human", context={"has_tty": True})
    a_human = seed.alert(human, "low", "triaged", opened=NOW - timedelta(minutes=30))

    quiet = seed.session(host, last=NOW + timedelta(minutes=30), verdict="agent", quarantined=3)
    empty = seed.session(host, last=None, started=NOW - timedelta(hours=10))

    remote = seed.session(other, last=NOW + timedelta(minutes=20))
    a_remote = seed.alert(remote, "medium", opened=NOW - timedelta(hours=3))
    return World(
        release,
        host,
        other,
        agent,
        older,
        human,
        quiet,
        empty,
        remote,
        {"agent": a_agent, "older": a_older, "human": a_human, "remote": a_remote},
        {"e0": e0, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6},
    )


def pages(
    client: Any, path: str, params: dict[str, Any], *, key: str = "next_cursor", param: str = "cursor"
) -> list[Any]:
    """Every item of a paginated list, following the cursor."""
    items: list[Any] = []
    cursor = None
    while True:
        response = client.get(path, params={**params, **({param: cursor} if cursor is not None else {})})
        assert response.status_code == 200, response.text
        body = response.json()
        items += body["items"]
        cursor = body[key]
        if cursor is None:
            return items


def without(value: Any, key: str) -> Any:
    """`value` with every `key` entry removed, at any depth."""
    if isinstance(value, dict):
        return {k: without(v, key) for k, v in value.items() if k != key}
    if isinstance(value, list):
        return [without(v, key) for v in value]
    return value
