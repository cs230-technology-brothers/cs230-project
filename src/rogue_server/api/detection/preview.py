"""The impact preview of a candidate detection policy over recent sessions (architecture.md, "Detection policies").

It replays each session the way the worker would: the worker's own `KEPT_SCORES` query over the whole session, then
`apply_policy` once with the policy in force and once with the candidate. The replay is stateless, so sessions whose
production state it cannot reproduce are counted apart and left out of the alert counts (`Excluded`). It is
synchronous and bounded: a session cap, a time budget, a statement timeout and at most two previews at once. It reads
ids, verdicts and log-odds only, never command text.
"""

import statistics
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from psycopg.errors import QueryCanceled
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.sql.elements import TextClause

from rogue_server import policy
from rogue_server.aggregate import SEVERITIES, Decision, apply_policy
from rogue_server.api.detection import store
from rogue_server.api.detection.schema import (
    AlertCounts,
    Changed,
    Choice,
    Delay,
    Excluded,
    Impact,
    Issue,
    PolicyValues,
    PreviewResult,
    SeverityMix,
    VerdictCounts,
)
from rogue_server.api.ingest.errors import IngestError
from rogue_server.worker.alerts import KEPT_SCORES

SESSION_CAP = 5000
TIME_BUDGET_S = 10.0
STATEMENT_TIMEOUT_MS = 8000
EXAMPLES = 20
MANY_ADDED_SHARE = 0.05
CONCURRENT = 2

_slots = threading.BoundedSemaphore(CONCURRENT)

WINDOW_SQL = "s.purged_at IS NULL AND coalesce(s.last_event_at, s.started_at) >= :since"
# A group's preview covers the group's hosts; the global one leaves out hosts whose group has its own policy, which a
# global change does not reach.
GROUP_SCOPE_SQL = "s.host_id IN (SELECT m.host_id FROM host_group_members m WHERE m.group_id = CAST(:group AS uuid))"
GLOBAL_SCOPE_SQL = (
    "NOT EXISTS (SELECT 1 FROM host_group_members m JOIN active_policy ap ON ap.group_id = m.group_id"
    " WHERE m.host_id = s.host_id)"
)


def sessions_sql(scope_sql: str) -> TextClause:
    return text(
        f"""
    SELECT s.id, s.verdict, s.scrub_quarantined AS quarantined, a.status AS alert_status, a.severity AS alert_severity,
           EXISTS (
               SELECT 1 FROM events e
               WHERE e.session_pk = s.id AND e.kind <> 'exec' AND e.status = 'ok' AND e.nested_in IS NULL
                 AND NOT EXISTS (
                     SELECT 1 FROM scores x WHERE x.event_id = e.id AND x.model_tag = :tag AND x.runtime = :runtime)
           ) AS scoring
    FROM sessions s LEFT JOIN alerts a ON a.session_pk = s.id
    WHERE {WINDOW_SQL} AND {scope_sql}
    ORDER BY coalesce(s.last_event_at, s.started_at) DESC, s.id DESC LIMIT :limit
    """
    )


def busy() -> IngestError:
    return IngestError(429, "preview_busy", {"Retry-After": "5"})


def timed_out() -> IngestError:
    return IngestError(503, "preview_timeout", {"Retry-After": "30"})


@dataclass
class Tally:
    """What one candidate policy did over the compared sessions."""

    severities: Counter[str] = field(default_factory=Counter)
    delays: list[int] = field(default_factory=list)

    def add(self, decision: Decision) -> None:
        if decision.severity is None:
            return
        self.severities[decision.severity] += 1
        if decision.trigger_index is not None:
            self.delays.append(decision.trigger_index + 1)

    def counts(self) -> AlertCounts:
        mix = SeverityMix(**{name: self.severities[name] for name in SEVERITIES})
        return AlertCounts(total=sum(self.severities.values()), by_severity=mix)

    def median_delay(self) -> float | None:
        return float(statistics.median(self.delays)) if self.delays else None


def _verdicts(counted: Counter[str]) -> VerdictCounts:
    return VerdictCounts(
        agent=counted["agent"], human=counted["human"], mixed=counted["mixed"], unmarked=counted["none"]
    )


def _replay(
    conn: Connection,
    ctx: store.Context,
    now_values: dict,
    values: dict,
    days: int,
    cap: int,
    budget: float,
    group_id: str | None,
) -> Impact:
    started = time.monotonic()
    conn.execute(text("SET LOCAL transaction_read_only = on"))
    conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
    since = conn.execute(text("SELECT now() - make_interval(days => :days)"), {"days": days}).scalar_one()
    scope_sql = GLOBAL_SCOPE_SQL if group_id is None else GROUP_SCOPE_SQL
    window = {
        "since": since,
        "tag": ctx.tag,
        "runtime": ctx.runtime,
        **({} if group_id is None else {"group": group_id}),
    }
    in_window = conn.execute(
        text(f"SELECT count(*) FROM sessions s WHERE {WINDOW_SQL} AND {scope_sql}"),
        {k: v for k, v in window.items() if k not in ("tag", "runtime")},
    ).scalar_one()
    sessions = conn.execute(sessions_sql(scope_sql), {**window, "limit": cap + 1}).all()
    reason: Literal["session_cap", "time_budget"] | None = "session_cap" if len(sessions) > cap else None
    rule_now, rule_new = policy.policy_of(now_values, ctx.calibration), policy.policy_of(values, ctx.calibration)
    now, new = Tally(), Tally()
    excluded: Counter[str] = Counter()
    added: list[int] = []
    removed: list[int] = []
    added_verdicts: Counter[str] = Counter()
    removed_verdicts: Counter[str] = Counter()
    evaluated = compared = 0
    for row in sessions[:cap]:
        if time.monotonic() - started > budget:
            reason = "time_budget"
            break
        kept = conn.execute(KEPT_SCORES, {"session_pk": row.id, "tag": ctx.tag, "runtime": ctx.runtime}).all()
        if not kept and not row.quarantined:
            continue  # nothing was scored or quarantined: nothing to judge
        evaluated += 1
        logodds = [k.logodds for k in kept]
        before = apply_policy(logodds, rule_now, row.quarantined)
        if row.alert_status == "closed":
            excluded["closed"] += 1
        elif row.scoring:
            excluded["scoring"] += 1
        elif row.alert_severity != before.severity:
            excluded["held"] += 1
        else:
            after = apply_policy(logodds, rule_new, row.quarantined)
            compared += 1
            now.add(before)
            new.add(after)
            if before.severity is None and after.severity is not None:
                added.append(row.id)
                added_verdicts[row.verdict or "none"] += 1
            elif before.severity is not None and after.severity is None:
                removed.append(row.id)
                removed_verdicts[row.verdict or "none"] += 1
    return Impact(
        days=days,
        since=since,
        sessions_in_window=in_window,
        sessions_evaluated=evaluated,
        compared=compared,
        excluded=Excluded(closed=excluded["closed"], held=excluded["held"], scoring=excluded["scoring"]),
        now=now.counts(),
        candidate=new.counts(),
        added=Changed(count=len(added), example_session_ids=added[:EXAMPLES]),
        removed=Changed(count=len(removed), example_session_ids=removed[:EXAMPLES]),
        changed_verdicts={"added": _verdicts(added_verdicts), "removed": _verdicts(removed_verdicts)},
        median_delay_commands=Delay(now=now.median_delay(), candidate=new.median_delay()),
        truncated=reason is not None,
        truncated_reason=reason,
        session_cap=cap,
        elapsed_ms=round((time.monotonic() - started) * 1000),
    )


def preview(
    engine: Engine,
    choice: Choice,
    days: int,
    *,
    group_id: str | None = None,
    cap: int = SESSION_CAP,
    budget: float = TIME_BUDGET_S,
) -> PreviewResult:
    with engine.connect() as conn:
        ctx = store.context(conn)
        store.group_ref(conn, group_id)
        try:
            kind, _, values = store.candidate(ctx, choice)
        except store.RejectedError as rejected:
            return PreviewResult(
                valid=False,
                errors=rejected.errors,
                warnings=[],
                impact_warnings=[],
                acknowledgements_required=[],
                candidate=None,
                candidate_kind=None,
                impact=None,
            )
        found = policy.validate(values, ctx.calibration)
        base = {
            "valid": not found.errors,
            "errors": store.issues(found.errors),
            "warnings": store.issues(found.warnings),
            "acknowledgements_required": store.acknowledgements_required(kind, found.warnings),
            "candidate": PolicyValues.model_validate(values) if not found.errors else None,
            "candidate_kind": kind,
        }
        if found.errors:
            return PreviewResult(**base, impact_warnings=[], impact=None)  # ty: ignore[invalid-argument-type]
        if not _slots.acquire(blocking=False):
            raise busy()
        try:
            impact = _replay(conn, ctx, store.in_force(conn, ctx, group_id), values, days, cap, budget, group_id)
        except OperationalError as error:
            if not isinstance(error.orig, QueryCanceled):
                raise
            raise timed_out() from None
        finally:
            _slots.release()
    warnings = []
    if impact.compared and impact.added.count / impact.compared > MANY_ADDED_SHARE:
        warnings.append(
            Issue(
                field="impact",
                code="many_added_alerts",
                message="The candidate would alert on more than 5% of the compared sessions.",
            )
        )
    return PreviewResult(**base, impact_warnings=warnings, impact=impact)  # ty: ignore[invalid-argument-type]
