"""Session statistics and the alert lifecycle of the worker (architecture.md section 5, ADR 0006).

After a scoring pass, `update_session` recomputes the session's statistic from its stored (clipped) scores and
opens, refreshes or reopens its single alert. Without a calibration it only stores `n_kept` and the mean.
"""

import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, text

from rogue_server.aggregate import SEVERITIES, Params, SessionStat, clipped, rolling_mean, session_stat, severity
from rogue_server.worker.scorer import Scorer

SCRUB_EVASION_FLOOR = "medium"
RANK = {name: i for i, name in enumerate(SEVERITIES)}

KEPT_SCORES = text(
    """
    SELECT e.seq, s.logodds FROM scores s JOIN events e ON e.id = s.event_id
    WHERE e.session_pk = :session_pk AND s.model_tag = :tag AND s.runtime = :runtime AND s.status = 'scored'
    ORDER BY e.seq, s.part
    """
)
UPSERT_SESSION_SCORE = text(
    """
    INSERT INTO session_scores (session_pk, model_tag, runtime, calibration_hash, n_kept, rolling, rolling_max,
                                cusum, cusum_max, mean_logodds, trigger_seq, updated_at)
    VALUES (:session_pk, :tag, :runtime, :calibration_hash, :n_kept, :rolling, :rolling_max, :cusum, :cusum_max,
            :mean_logodds, :trigger_seq, now())
    ON CONFLICT (session_pk, model_tag, runtime, calibration_hash) DO UPDATE SET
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


def max_severity(a: str, b: str) -> str:
    return a if RANK[a] >= RANK[b] else b


def evidence(
    stat: SessionStat,
    params: Params,
    *,
    logodds: list[float],
    seqs: list[int],
    scrub_quarantined: int,
    first_quarantined_seq: int | None,
    snapshot_base: dict[str, Any],
) -> Evidence | None:
    """The alert the statistic and the session's scrub-evasion count call for, or None."""
    level = severity(stat, params)
    trigger, trigger_seq = None, 0
    if level is not None and stat.trigger is not None:
        rolling = rolling_mean(clipped(logodds, params.clip), params.k)[stat.trigger]
        trigger, trigger_seq = ("rolling" if rolling >= params.T_R else "cusum"), seqs[stat.trigger]
    name = level[1] if level else None
    if scrub_quarantined > 0:
        name = max_severity(name, SCRUB_EVASION_FLOOR) if name else SCRUB_EVASION_FLOOR
        if trigger is None:
            trigger, trigger_seq = "scrub_evasion", first_quarantined_seq or 0
    if name is None or trigger is None:
        return None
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
        "margin": level[0] if level else None,
        "scrub_quarantined": scrub_quarantined,
    }
    return Evidence(name, trigger, trigger_seq, snapshot)


def update_session(conn: Connection, session_pk: int, scorer: Scorer) -> None:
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
            {**key, "calibration_hash": None, "n_kept": len(logodds), "rolling": None, "rolling_max": None,
             "cusum": None, "cusum_max": None, "mean_logodds": mean, "trigger_seq": None},
        )  # fmt: skip
        return
    params = Params.from_calibration(calibration)
    stat = session_stat(logodds, params)
    conn.execute(
        UPSERT_SESSION_SCORE,
        {
            **key,
            "calibration_hash": calibration["calibration_hash"],
            "n_kept": stat.n,
            "rolling": stat.R,
            "rolling_max": stat.R_max,
            "cusum": stat.S,
            "cusum_max": stat.S_max,
            "mean_logodds": stat.mean_logodds,
            "trigger_seq": seqs[stat.trigger] if stat.trigger is not None else None,
        },
    )
    first = (
        conn.execute(
            text("SELECT min(seq) FROM events WHERE session_pk = :session_pk AND status = 'quarantined'"), key
        ).scalar()
        if quarantined
        else None
    )
    found = evidence(
        stat,
        params,
        logodds=logodds,
        seqs=seqs,
        scrub_quarantined=quarantined,
        first_quarantined_seq=first,
        snapshot_base={
            "release_tag": scorer.tag,
            "runtime": scorer.runtime,
            "calibration_hash": calibration["calibration_hash"],
            "provisional": calibration.get("provisional"),
            "alpha": calibration.get("alpha"),
        },
    )
    if found is not None:
        apply(conn, session_pk, found, calibration["calibration_hash"])


def _event(conn: Connection, alert_id: Any, kind: str, data: dict[str, Any]) -> None:
    conn.execute(
        text(
            "INSERT INTO alert_events (alert_id, kind, actor_user_id, data)"
            " VALUES (:alert, :kind, NULL, CAST(:data AS jsonb))"
        ),
        {"alert": alert_id, "kind": kind, "data": json.dumps(data)},
    )


CURRENT_KEYS = ("rolling", "rolling_max", "cusum", "cusum_max", "margin", "calibration_hash")


def held_snapshot(held: Any, found: Evidence) -> dict[str, Any]:
    """The snapshot of an alert whose severity stays above what the evidence now calls for.

    The evidence that set the severity (margin, peaks, thresholds, calibration) stays, so the snapshot never
    contradicts it; what the latest pass saw is under `current`, and the session counts are the latest.
    """
    old = held if isinstance(held, dict) else {}
    current = {"severity": found.severity, **{k: found.snapshot[k] for k in CURRENT_KEYS}}
    return {
        **old,
        "n_kept": found.snapshot["n_kept"],
        "scrub_quarantined": found.snapshot["scrub_quarantined"],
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
