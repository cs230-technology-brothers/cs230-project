"""Session statistics and the alert lifecycle of the worker (architecture.md section 5, ADR 0006).

After a scoring pass, `update_session` recomputes the session's statistic from its stored (clipped) scores and
opens, refreshes or reopens its single alert. Without a calibration it only stores `n_kept` and the mean.

Suppression rules act after the policy: the statistic is always stored; a matching `suppress` rule keeps the alert
from opening or rising, a `lower` rule caps it one level down. An open alert is never closed by a rule. A session with
quarantined events (scrub evasion) is never suppressed.
"""

import json
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import Connection, text

from rogue_server import suppression
from rogue_server.aggregate import RANK, Decision, Policy, apply_policy, max_severity
from rogue_server.policy_store import PolicyCache
from rogue_server.suppression import Rule
from rogue_server.unwrap import FAILED, MARKED
from rogue_server.worker import suppress
from rogue_server.worker.scorer import Scorer

KEPT_SCORES = text(
    """
    SELECT e.seq, s.logodds FROM scores s JOIN events e ON e.id = s.event_id
    WHERE e.session_pk = :session_pk AND s.model_tag = :tag AND s.runtime = :runtime AND s.status = 'scored'
    ORDER BY e.seq, s.part
    """
)
UNSCORABLE = text(
    """
    SELECT count(*) AS n, min(e.seq) AS first_seq FROM scores s JOIN events e ON e.id = s.event_id
    WHERE e.session_pk = :session_pk AND s.model_tag = :tag AND s.runtime = :runtime
      AND (s.status IN ('masked', 'failed') OR (s.status = 'skipped' AND s.reason IN (:unwrap_failed, :unwrap_marker)))
    """
)
# Pieces the model never saw: masked away by `clean`, a wrapper whose inner command could not be read, a unit the
# scorer failed on. A few are normal; a session where they are at least UNSCORABLE_SHARE of its pieces (and at least
# UNSCORABLE_MIN of them) is hiding its commands from the model, which the scrub-evasion switch of the policy covers.
UNSCORABLE_MIN = 3
UNSCORABLE_SHARE = 0.5
UPSERT_SESSION_SCORE = text(
    """
    INSERT INTO session_scores (session_pk, model_tag, runtime, calibration_hash, policy_id, policy_version,
                                policy_hash, policy_scope, policy_group_id, n_kept, rolling, rolling_max, cusum,
                                cusum_max, mean_logodds, trigger_seq, suppressed_by, updated_at)
    VALUES (:session_pk, :tag, :runtime, :calibration_hash, :policy_id, :policy_version, :policy_hash, :policy_scope,
            :policy_group_id, :n_kept, :rolling, :rolling_max, :cusum, :cusum_max, :mean_logodds, :trigger_seq,
            :suppressed_by, now())
    ON CONFLICT (session_pk, model_tag, runtime, calibration_hash, policy_hash) DO UPDATE SET
        policy_id = EXCLUDED.policy_id, policy_version = EXCLUDED.policy_version,
        policy_scope = EXCLUDED.policy_scope, policy_group_id = EXCLUDED.policy_group_id,
        suppressed_by = EXCLUDED.suppressed_by,
        n_kept = EXCLUDED.n_kept, rolling = EXCLUDED.rolling, rolling_max = EXCLUDED.rolling_max,
        cusum = EXCLUDED.cusum, cusum_max = EXCLUDED.cusum_max, mean_logodds = EXCLUDED.mean_logodds,
        trigger_seq = EXCLUDED.trigger_seq, updated_at = now()
    """
)


@dataclass(frozen=True)
class Evidence:
    """What an alert would say now."""

    severity: str
    trigger: str
    trigger_seq: int
    snapshot: dict[str, Any]


def unscorable_share(unscorable: int, kept: int) -> float:
    total = unscorable + kept
    return unscorable / total if total else 0.0


def evidence(
    decision: Decision,
    params: Policy,
    *,
    seqs: list[int],
    scrub_quarantined: int,
    first_quarantined_seq: int | None,
    snapshot_base: dict[str, Any],
    unscorable: int = 0,
) -> Evidence | None:
    """The alert a policy decision calls for, with the snapshot that explains it, or None."""
    if decision.severity is None or decision.trigger is None:
        return None
    stat = decision.stat
    trigger_seq = seqs[decision.trigger_index] if decision.trigger_index is not None else first_quarantined_seq or 0
    snapshot = {
        **snapshot_base,
        "rolling": stat.R,
        "rolling_max": stat.R_max,
        "cusum": stat.S,
        "cusum_max": stat.S_max,
        "k": params.k,
        "n_kept": stat.n,
        "rolling_threshold": params.T_R,
        "cusum_threshold": params.h,
        "kappa": params.kappa,
        "a_ref": params.A_ref,
        "margin": decision.margin,
        "scrub_quarantined": scrub_quarantined,
        "unscorable": unscorable,
        "unscorable_share": round(unscorable_share(unscorable, stat.n), 3),
    }
    return Evidence(decision.severity, decision.trigger, trigger_seq, snapshot)


NO_POLICY = {
    "policy_id": None,
    "policy_version": None,
    "policy_hash": None,
    "policy_scope": None,
    "policy_group_id": None,
}


def host_group(conn: Connection, session_pk: int) -> str | None:
    """The group of the session's host, if it has one. Reads membership only, never capture context."""
    found = conn.execute(
        text("SELECT m.group_id FROM sessions s JOIN host_group_members m ON m.host_id = s.host_id WHERE s.id = :pk"),
        {"pk": session_pk},
    ).scalar()
    return str(found) if found is not None else None


def update_session(conn: Connection, session_pk: int, scorer: Scorer, policies: PolicyCache | None = None) -> None:
    key = {"session_pk": session_pk, "tag": scorer.tag, "runtime": scorer.runtime}
    rows = conn.execute(KEPT_SCORES, key).all()
    calibration = scorer.calibration
    quarantined = conn.execute(text("SELECT scrub_quarantined FROM sessions WHERE id = :session_pk"), key).scalar_one()
    if (
        not rows
        and not quarantined
        and conn.execute(
            text(
                "SELECT 1 FROM scores s JOIN events e ON e.id = s.event_id"
                " WHERE e.session_pk = :session_pk AND s.model_tag = :tag AND s.runtime = :runtime LIMIT 1"
            ),
            key,
        ).first()
        is None
    ):
        return  # nothing was ever scored under this release
    seqs, logodds = [r.seq for r in rows], [r.logodds for r in rows]
    if calibration is None:
        mean = sum(logodds) / len(logodds) if logodds else None
        conn.execute(
            UPSERT_SESSION_SCORE,
            {**key, "calibration_hash": None, **NO_POLICY, "n_kept": len(logodds), "rolling": None,
             "rolling_max": None, "cusum": None, "cusum_max": None, "mean_logodds": mean, "trigger_seq": None,
             "suppressed_by": None},
        )  # fmt: skip
        return
    chosen = (policies or PolicyCache()).resolve(conn, calibration, host_group(conn, session_pk))
    params = chosen.rule
    hidden = conn.execute(UNSCORABLE, {**key, "unwrap_failed": FAILED, "unwrap_marker": MARKED}).one()
    unscorable = int(hidden.n)
    hiding = unscorable >= UNSCORABLE_MIN and unscorable_share(unscorable, len(logodds)) >= UNSCORABLE_SHARE
    decision = apply_policy(logodds, params, quarantined + (unscorable if hiding else 0))
    stat = decision.stat
    first = (
        conn.execute(
            text("SELECT min(seq) FROM events WHERE session_pk = :session_pk AND status = 'quarantined'"), key
        ).scalar()
        if quarantined
        else None
    )
    if hiding and hidden.first_seq is not None:
        first = hidden.first_seq if first is None else min(first, hidden.first_seq)
    found = evidence(
        decision,
        params,
        seqs=seqs,
        scrub_quarantined=quarantined,
        first_quarantined_seq=first,
        unscorable=unscorable,
        snapshot_base={
            "release_tag": scorer.tag,
            "runtime": scorer.runtime,
            "calibration_hash": calibration["calibration_hash"],
            "provisional": calibration.get("provisional"),
            "alpha": calibration.get("alpha"),
            **chosen.snapshot(),
        },
    )
    rule: Rule | None = None
    if found is not None and not quarantined:
        matched = suppress.matching(conn, session_pk)
        rule = suppression.decide(matched)
        suppress.record_hits(conn, session_pk, matched)
    conn.execute(
        UPSERT_SESSION_SCORE,
        {
            **key,
            "calibration_hash": calibration["calibration_hash"],
            "policy_id": chosen.id,
            "policy_version": chosen.version,
            "policy_hash": chosen.hash,
            "policy_scope": chosen.scope,
            "policy_group_id": chosen.group_id,
            "n_kept": stat.n,
            "rolling": stat.R,
            "rolling_max": stat.R_max,
            "cusum": stat.S,
            "cusum_max": stat.S_max,
            "mean_logodds": stat.mean_logodds,
            "trigger_seq": seqs[stat.trigger] if stat.trigger is not None else None,
            "suppressed_by": rule.id if rule else None,
        },
    )
    if found is None:
        return
    if rule is None:
        apply(conn, session_pk, found, calibration["calibration_hash"])
    elif rule.effect == "lower":
        mark = {"id": rule.id, "name": rule.name, "effect": rule.effect, "original_severity": found.severity}
        capped = replace(
            found, severity=suppression.LOWERED[found.severity], snapshot={**found.snapshot, "suppressed_by": mark}
        )
        apply(conn, session_pk, capped, calibration["calibration_hash"])


def _event(conn: Connection, alert_id: Any, kind: str, data: dict[str, Any]) -> None:
    conn.execute(
        text(
            "INSERT INTO alert_events (alert_id, kind, actor_user_id, data)"
            " VALUES (:alert, :kind, NULL, CAST(:data AS jsonb))"
        ),
        {"alert": alert_id, "kind": kind, "data": json.dumps(data)},
    )


CURRENT_KEYS = ("rolling", "rolling_max", "cusum", "cusum_max", "margin", "calibration_hash", "policy_hash")


def held_snapshot(held: Any, found: Evidence) -> dict[str, Any]:
    """The snapshot of an alert whose severity stays above what the evidence now calls for.

    The evidence that set the severity (margin, peaks, thresholds, calibration) stays, so the snapshot never
    contradicts it; what the latest pass saw is under `current`, and the session counts are the latest.
    """
    old = held if isinstance(held, dict) else {}
    current = {"severity": found.severity, **{k: found.snapshot[k] for k in CURRENT_KEYS}}
    kept = {k: v for k, v in old.items() if k != "suppressed_by"}
    if "suppressed_by" in found.snapshot:
        kept["suppressed_by"] = found.snapshot["suppressed_by"]
    return {
        **kept,
        "n_kept": found.snapshot["n_kept"],
        "scrub_quarantined": found.snapshot["scrub_quarantined"],
        "unscorable": found.snapshot["unscorable"],
        "unscorable_share": found.snapshot["unscorable_share"],
        "current": current,
    }


def apply(conn: Connection, session_pk: int, found: Evidence, calibration_hash: str) -> None:
    """One alert per session: severity only rises while open; a closed alert reopens only above its closing level."""
    snapshot_data = found.snapshot
    snapshot = json.dumps(snapshot_data)
    row = conn.execute(
        text(
            "SELECT id, status, severity, closed_severity, trigger, snapshot FROM alerts"
            " WHERE session_pk = :pk FOR UPDATE"
        ),
        {"pk": session_pk},
    ).one_or_none()
    if row is None:
        alert_id = conn.execute(
            text(
                "INSERT INTO alerts (session_pk, calibration_hash, severity, trigger, trigger_seq, snapshot)"
                " VALUES (:pk, :hash, :severity, :trigger, :seq, CAST(:snapshot AS jsonb)) RETURNING id"
            ),
            {
                "pk": session_pk,
                "hash": calibration_hash,
                "severity": found.severity,
                "trigger": found.trigger,
                "seq": found.trigger_seq,
                "snapshot": snapshot,
            },
        ).scalar_one()
        _event(conn, alert_id, "opened", {"severity": found.severity, "trigger": found.trigger})
        return
    if row.status == "closed":
        if RANK[found.severity] <= RANK[row.closed_severity or row.severity]:
            return
        new_severity, kind, data = found.severity, "reopened", {"from": row.closed_severity, "to": found.severity}
        status = "new"
    else:
        new_severity, kind, status = max_severity(row.severity, found.severity), "severity", row.status
        data = {"from": row.severity, "to": new_severity}
    # a scrub-evasion alert takes over the model's trigger once the model alerts too
    model_trigger = row.trigger == "scrub_evasion" and found.trigger != "scrub_evasion"
    trigger, seq = (found.trigger, found.trigger_seq) if model_trigger else (None, None)
    if kind == "severity" and RANK[found.severity] < RANK[row.severity] and not model_trigger:
        snapshot_data = held_snapshot(row.snapshot, found)
        calibration_hash = snapshot_data.get("calibration_hash") or calibration_hash
    if kind == "severity" and new_severity == row.severity and not model_trigger and row.snapshot == snapshot_data:
        return
    conn.execute(
        text(
            "UPDATE alerts SET severity = :severity, status = :status, calibration_hash = :hash,"
            " snapshot = CAST(:snapshot AS jsonb), trigger = coalesce(:trigger, trigger),"
            " trigger_seq = coalesce(:seq, trigger_seq),"
            " closed_at = CASE WHEN :status = 'new' THEN NULL ELSE closed_at END, updated_at = now() WHERE id = :id"
        ),
        {
            "severity": new_severity,
            "status": status,
            "hash": calibration_hash,
            "snapshot": json.dumps(snapshot_data),
            "trigger": trigger,
            "seq": seq,
            "id": row.id,
        },
    )
    if kind == "reopened" or new_severity != row.severity:
        _event(conn, row.id, kind, data)
