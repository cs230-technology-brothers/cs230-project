"""Plain-words versions of the delivery status and error codes. The codes stay in their own fields; an unlisted code is
never echoed."""

import re

STATUS = {"queued": "Waiting to be sent", "sent": "Sent", "failed": "Failed", "skipped": "Skipped"}

ERRORS = {
    "not_configured": "Skipped because the mail server is not set up",
    "rule_deleted": "Skipped because the rule was deleted",
    "rule_disabled": "Skipped because the rule was turned off",
    "lease_expired": "The mail sender stopped before it finished",
    "no_recipients": "The rule has no recipients",
    "bad_message": "The email could not be built",
    "credentials_missing": "The mail server login is not set up",
    "tls_unsupported": "The mail server does not support encryption",
    "tls_failed": "Couldn't set up an encrypted connection to the mail server",
    "auth_failed": "The mail server refused the login",
    "recipients_refused": "The mail server refused the recipients",
    "sender_refused": "The mail server refused the sender address",
    "disconnected": "The mail server closed the connection",
    "smtp_error": "The mail server reported an error",
    "timeout": "The mail server took too long to answer",
    "connect_failed": "Couldn't connect to the mail server",
    "error": "Sending failed for an unknown reason",
}
REJECTED = re.compile(r"rejected_([1-5]\d\d)")
PARTIAL = re.compile(r"partial_refused_(\d{1,4})")
UNLISTED = "Sending failed for a reason this version does not list"


def status_text(status: str) -> str:
    return STATUS.get(status, "Unknown")


def error_text(code: str | None) -> str | None:
    if code is None:
        return None
    if code in ERRORS:
        return ERRORS[code]
    if found := REJECTED.fullmatch(code):
        return f"The mail server rejected the email (answer {found.group(1)})"
    if found := PARTIAL.fullmatch(code):
        n = int(found.group(1))
        return f"Sent, but the mail server refused {n} recipient{'' if n == 1 else 's'}"
    return UNLISTED
