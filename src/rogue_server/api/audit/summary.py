"""One-line summaries of audit rows, rendered from the action and an allowlist of detail keys.

Nothing else of the detail is shown: no recipients, no ids, no free text beyond short names, and never a password, token
or command. A name is cut to one printable line.
"""

from typing import Any

from rogue_server.notify import clean_text

LABELS = {
    "login.success": "Signed in",
    "login.failure": "Sign-in failed",
    "login.denied": "Sign-in refused",
    "login.device_locked": "Remembered browser locked after wrong passwords",
    "login.account_backstop": "Account hit the hourly sign-in failure limit",
    "logout": "Signed out",
    "password.changed": "Changed own password",
    "password.change_failed": "Password change refused",
    "password.session_revoked": "Session ended after wrong current passwords",
    "authz.denied": "Request denied",
    "user.bootstrap": "First admin created at setup",
    "user.created": "Created user",
    "user.role_changed": "Changed role",
    "user.disabled": "Disabled user",
    "user.enabled": "Enabled user",
    "user.password_reset": "Reset password",
    "user.unlocked": "Unlocked user",
    "alert.status": "Changed alert status",
    "alert.reopen": "Reopened alert",
    "alert.verdict": "Set verdict",
    "alert.note": "Added a note",
    "alert.assigned": "Changed assignee",
    "alert.bulk": "Bulk triage",
    "host.created": "Created host",
    "host.updated": "Updated host",
    "host.revoked": "Revoked host credentials",
    "host.enrolled": "Sensor enrolled",
    "host.ip_changed": "Host address changed",
    "host.group_changed": "Moved host between groups",
    "enrollment.issued": "Issued enrollment token",
    "token.rotated": "Rotated host token",
    "token.theft_suspected": "Host token reuse suspected",
    "ingest.quarantined": "Quarantined events at ingest",
    "ingest.host_mismatch": "Ingest rejected: host mismatch",
    "policy.create": "Saved detection policy",
    "policy.restore": "Restored detection policy",
    "policy.override.create": "Saved group policy override",
    "policy.override.restore": "Restored group policy override",
    "policy.override.remove": "Removed group policy override",
    "suppression.created": "Created suppression rule",
    "suppression.updated": "Updated suppression rule",
    "suppression.deleted": "Deleted suppression rule",
    "notification_rule.created": "Created notification rule",
    "notification_rule.updated": "Updated notification rule",
    "notification_rule.deleted": "Deleted notification rule",
    "notification.test_requested": "Sent a test email",
    "host_group.created": "Created host group",
    "host_group.updated": "Updated host group",
    "host_group.deleted": "Deleted host group",
    "calibration.registered": "Registered calibration",
    "release.activated": "Activated model release",
}

# Detail keys that may be shown, in display order, with the words used for them.
SHOWN = {
    "from": "from",
    "to": "to",
    "reason": "reason",
    "check": "check",
    "role": "role",
    "action": "action",
    "verdict": "verdict",
    "effect": "effect",
    "kind": "kind",
    "preset": "preset",
    "version": "version",
    "name": "name",
    "old_name": "was",
    "new_name": "now",
    "fields": "fields",
    "length": "length",
    "total": "alerts",
    "events": "events",
    "counters_cleared": "counters cleared",
    "host_tokens": "host tokens",
    "enrollment_tokens": "enrollment tokens",
    "trusted_device": "remembered browser",
    "sensor_version": "sensor",
    "tag": "release",
    "runtime": "runtime",
    "hit_count": "hits",
}
MAX_VALUE = 60
MAX_LIST = 8


def _value(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, str):
        return clean_text(value, MAX_VALUE) or None
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return ", ".join(clean_text(v, MAX_VALUE) for v in value[:MAX_LIST])
    return None


def summarize(action: str, detail: Any) -> str:
    label = LABELS.get(action) or clean_text(action.replace(".", " ").replace("_", " ").capitalize(), MAX_VALUE)
    if not isinstance(detail, dict):
        return label
    parts = []
    for key, words in SHOWN.items():
        shown = _value(detail[key]) if key in detail else None
        if shown:
            parts.append(f"{words} {shown}")
    return f"{label} ({'; '.join(parts)})" if parts else label
