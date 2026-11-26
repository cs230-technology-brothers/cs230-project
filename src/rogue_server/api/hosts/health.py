"""Host health derived from the host row and its latest `capture_stats` (architecture.md section 11).

The sensor's counters are cumulative since its start and the server keeps only the latest, so "capture loss" and "gaps"
mean "non-zero", not "increased since the last batch".
"""

from datetime import datetime
from typing import Any

from rogue_server.api.hosts.schema import HealthCondition, HostHealth, HostState

SILENT_AFTER_S = 180.0  # three missed 60 s heartbeats
SKEW_LIMIT_S = 120.0


def _count(stats: dict[str, Any], name: str) -> int:
    value = stats.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def derive(host: dict[str, Any], *, expected_scrubber: str, now: datetime) -> HostHealth:
    status = host["status"]
    if status in ("pending", "disabled"):
        return HostHealth(status=status, conditions=[])
    stats = host["capture_stats"] if isinstance(host["capture_stats"], dict) else {}
    conditions: list[HealthCondition] = []
    seen = host["last_seen_at"]
    if host["kind"] == "sensor" and (seen is None or (now - seen).total_seconds() > SILENT_AFTER_S):
        minutes = None if seen is None else int((now - seen).total_seconds() // 60)
        message = "Nothing received yet" if minutes is None else f"Nothing received for {minutes} min"
        conditions.append(HealthCondition(code="silent", message=message))
    lost, dropped = _count(stats, "lost"), _count(stats, "dropped")
    if lost or dropped:
        conditions.append(HealthCondition(code="capture_loss", message=f"Capture lost {lost}, dropped {dropped}"))
    gaps = {
        "commands without text": _count(stats, "commands_without_text"),
        "truncated": _count(stats, "truncated"),
        "unresolved causes": host["unresolved_causes"],
    }
    if any(gaps.values()):
        conditions.append(HealthCondition(code="gaps", message=", ".join(f"{n} {k}" for k, n in gaps.items() if n)))
    if host["scrubber_version"] is not None and host["scrubber_version"] != expected_scrubber:
        conditions.append(
            HealthCondition(code="scrubber_mismatch", message="The host redacts with another scrubber than the release")
        )
    late = host["late_redactions"] + host["scrub_timeouts"] + host["scrub_budget_refusals"]
    if late:
        conditions.append(HealthCondition(code="late_redaction", message=f"{late} late redactions or scrub timeouts"))
    skew = host["clock_skew_s"]
    if skew is not None and abs(skew) > SKEW_LIMIT_S:
        conditions.append(HealthCondition(code="clock_skew", message=f"Clock differs by {abs(skew):.0f} s"))
    if any(c.code == "silent" for c in conditions):
        return HostHealth(status="silent", conditions=conditions)
    return HostHealth(status="warning" if conditions else "healthy", conditions=conditions)


CAUSES: dict[str, str] = {
    "not_enrolled": "No sensor has enrolled yet. Add a token and enroll the sensor on the host.",
    "revoked": "Its token was revoked, so it can't report. Issue a new token to re-enroll it.",
    "test": "Replayed demo data. No sensor is expected.",
    "disabled": "Reports are not accepted from this host.",
    "healthy": "Reporting normally.",
}


def state_of(host: dict[str, Any], health: HostHealth, *, now: datetime) -> tuple[HostState, str]:
    """What the UI shows for a host, with a plain cause. `pending` in the health covers a host that never enrolled
    and one whose token was revoked; `ever_enrolled` tells them apart. Replay hosts are tests."""
    if health.status == "disabled":
        return "disabled", CAUSES["disabled"]
    if host["kind"] == "replay":
        return "test", CAUSES["test"]
    if health.status == "pending":
        state: HostState = "revoked" if host["ever_enrolled"] else "not_enrolled"
        return state, CAUSES[state]
    if health.status == "silent":
        seen = host["last_seen_at"]
        if seen is None:
            return "silent", "Nothing received yet. Check that the sensor is running and can reach the server."
        minutes = int((now - seen).total_seconds() // 60)
        return "silent", f"No report for {minutes} min. Check that the sensor is running and can reach the server."
    if health.status == "warning":
        return "warning", "Reporting, with a problem: " + "; ".join(c.message for c in health.conditions)
    return "healthy", CAUSES["healthy"]
