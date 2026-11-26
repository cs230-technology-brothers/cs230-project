"""One-line summaries of audit rows in plain words, rendered from the action and an allowlist of detail keys.

Nothing else of the detail is shown: no recipients, no ids, no free text beyond short names, and never a password, token
or command. A name is cut to one printable line. The raw codes are in `action` and, for the allowlisted keys, `codes()`.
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

STATUS = {"new": "New", "triaged": "In review", "closed": "Closed"}
VERDICT = {"agent": "AI agent", "human": "human", "mixed": "mixed"}
REASONS = {
    "bad_password": "wrong password",
    "wrong_current_password": "wrong current password",
    "disabled": "account disabled",
    "locked": "account locked",
    "origin": "request from another site",
}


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


def codes(detail: Any) -> dict[str, str | int | float | bool | list[str]]:
    """The allowlisted detail keys with their raw (cleaned) values, for an analyst who wants the codes."""
    if not isinstance(detail, dict):
        return {}
    shown: dict[str, str | int | float | bool | list[str]] = {}
    for key in SHOWN:
        raw = detail.get(key)
        if isinstance(raw, bool | int | float):
            shown[key] = raw
        elif isinstance(raw, str) and (text := clean_text(raw, MAX_VALUE)):
            shown[key] = text
        elif isinstance(raw, list) and raw and all(isinstance(v, str) for v in raw):
            shown[key] = [clean_text(v, MAX_VALUE) for v in raw[:MAX_LIST]]
    return shown


def _words(code: str, table: dict[str, str]) -> str:
    return table.get(code, code.replace("_", " "))


def _get(detail: dict[str, Any], key: str) -> str | None:
    value = detail.get(key)
    return _value(value) if isinstance(value, str) else None


def _alerts(n: Any) -> str:
    return f"{n} alert{'' if n == 1 else 's'}" if isinstance(n, int) and not isinstance(n, bool) else "alerts"


def _status(d: dict[str, Any]) -> str | None:
    old, new = _get(d, "from"), _get(d, "to")
    return f"Moved alert from {_words(old, STATUS)} to {_words(new, STATUS)}" if old and new else None


def _reopen(d: dict[str, Any]) -> str | None:
    old, new = _get(d, "from"), _get(d, "to")
    return f"Reopened alert from {_words(old, STATUS)} to {_words(new, STATUS)}" if old and new else None


def _verdict(d: dict[str, Any]) -> str | None:
    verdict, before = _get(d, "verdict"), _get(d, "previous")
    if not verdict:
        return None
    return f"Marked as {_words(verdict, VERDICT)}" + (f" (was {_words(before, VERDICT)})" if before else "")


def _assigned(d: dict[str, Any]) -> str | None:
    new, old = _get(d, "to"), _get(d, "from")
    was = f" (was {old})" if old else ""
    return f"Assigned alert to {new}{was}" if new else f"Removed the assignee{was}"


def _bulk(d: dict[str, Any]) -> str | None:
    n, action = _alerts(d.get("total")), _get(d, "action")
    if action == "start_review":
        return f"Bulk: moved {n} to In review"
    if action == "close":
        verdict = _get(d, "verdict")
        return f"Bulk: closed {n}" + (f" as {_words(verdict, VERDICT)}" if verdict else "")
    if action == "assign":
        to = _get(d, "to")
        return f"Bulk: assigned {n} to {to}" if to else f"Bulk: removed the assignee from {n}"
    return None


def _login_failed(d: dict[str, Any]) -> str | None:
    reason = _get(d, "reason")
    return f"Sign-in failed: {_words(reason, REASONS)}" if reason else None


def _role_changed(d: dict[str, Any]) -> str | None:
    old, new = _get(d, "from"), _get(d, "to")
    return f"Changed role from {old} to {new}" if old and new else None


def _user_created(d: dict[str, Any]) -> str | None:
    role = _get(d, "role")
    return f"Created user with the {role} role" if role else None


def _host_renamed(d: dict[str, Any]) -> str | None:
    old, new = _get(d, "old_name"), _get(d, "new_name")
    return f"Renamed host from {old} to {new}" if old and new else None


SENTENCES = {
    "alert.status": _status,
    "alert.reopen": _reopen,
    "alert.verdict": _verdict,
    "alert.assigned": _assigned,
    "alert.bulk": _bulk,
    "login.failure": _login_failed,
    "user.role_changed": _role_changed,
    "user.created": _user_created,
    "host.updated": _host_renamed,
}


def summarize(action: str, detail: Any) -> str:
    label = LABELS.get(action) or clean_text(action.replace(".", " ").replace("_", " ").capitalize(), MAX_VALUE)
    if not isinstance(detail, dict):
        return label
    sentence = SENTENCES.get(action)
    if sentence and (said := sentence(detail)):
        return said
    parts = []
    for key, words in SHOWN.items():
        shown = _value(detail[key]) if key in detail else None
        if shown:
            parts.append(f"{words} {shown.replace('_', ' ') if isinstance(detail[key], str) else shown}")
    return f"{label} ({'; '.join(parts)})" if parts else label
