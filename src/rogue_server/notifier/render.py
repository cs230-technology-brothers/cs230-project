"""The emails of the notifier, as pure functions: alert, digest and test.

Content rules (architecture.md, "Notifications"): the host name is the only free text from the lab, so it goes through
`notify.clean_text` before it reaches a header or a line; the HTML escapes everything and has no images or scripts; the
links are `ROGUE_PUBLIC_URL/alerts/<uuid>`. A command appears only for a rule that opted in, redacted text only, at
most three, each cut short.
"""

import html
from dataclasses import dataclass
from datetime import UTC, datetime
from email import policy
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from typing import Literal

from rogue_server import notify

Event = Literal["opened", "severity_raised", "reopened"]

HOST_FALLBACK = "unknown host"


@dataclass(frozen=True)
class Item:
    """One alert event, from the facts stored in the outbox row."""

    alert_id: str
    host: str
    uid: int | None
    severity: str
    event: str
    opened_at: datetime | None
    policy: str | None
    commands: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mail:
    subject: str
    text: str
    html: str


def host_name(item: Item) -> str:
    return notify.clean_text(item.host, notify.MAX_HOST_IN_SUBJECT) or HOST_FALLBACK


def _when(value: datetime | None) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if value else "unknown"


def _user(uid: int | None) -> str:
    return f"uid {uid}" if uid is not None else "unknown"


def alert_url(public_url: str, alert_id: str) -> str:
    return f"{public_url.rstrip('/')}/alerts/{alert_id}"


def verdict(item: Item) -> str:
    host, severity = host_name(item), item.severity
    if item.event == "severity_raised":
        return f"An alert on {host} was raised to {severity}: the session now looks even more like an AI agent."
    if item.event == "reopened":
        return f"A closed alert on {host} was reopened at {severity}: new activity looks like an AI agent."
    return f"Rogue scored a session on {host} as likely AI-agent activity."


def _commands(item: Item) -> list[str]:
    return [notify.clean_text(c, notify.MAX_COMMAND_CHARS) for c in item.commands[: notify.MAX_COMMANDS]]


COMMANDS_NOTE = "Redacted commands from the session (redaction can miss things; treat them as sensitive):"


def alert_mail(item: Item, public_url: str, rule_name: str) -> Mail:
    host, severity = host_name(item), item.severity.capitalize()
    url = alert_url(public_url, item.alert_id)
    rule = notify.clean_text(rule_name, notify.MAX_NAME)
    facts = [
        ("Host", host),
        ("User", _user(item.uid)),
        ("Severity", severity),
        ("Opened", _when(item.opened_at)),
        ("Policy", notify.clean_text(item.policy, notify.MAX_NAME) if item.policy else "unknown"),
    ]
    commands = _commands(item)
    text = [verdict(item), "", *(f"{name}: {value}" for name, value in facts), "", f"Review the alert: {url}"]
    if commands:
        text += ["", COMMANDS_NOTE, *(f"  $ {c}" for c in commands)]
    text += ["", f'You get this email because of the notification rule "{rule}".']
    rows = "".join(f'<tr><th align="left">{html.escape(n)}</th><td>{html.escape(v)}</td></tr>' for n, v in facts)
    block = (
        f"<p>{html.escape(COMMANDS_NOTE)}</p><pre>{html.escape(chr(10).join('$ ' + c for c in commands))}</pre>"
        if commands
        else ""
    )
    page = (
        f"<p>{html.escape(verdict(item))}</p><table>{rows}</table>"
        f'<p><a href="{html.escape(url)}">Review the alert</a></p>{block}'
        f"<p><small>You get this email because of the notification rule \u201c{html.escape(rule)}\u201d.</small></p>"
    )
    return Mail(f"[Rogue] {severity}: possible AI agent on {host}", "\n".join(text) + "\n", _html(page))


def digest_mail(items: list[Item], public_url: str, rule_name: str) -> Mail:
    """One line per alert (its highest severity and the events that were reported), highest severity first."""
    rank = {s: i for i, s in enumerate(("info", "low", "medium", "high"))}
    by_alert: dict[str, list[Item]] = {}
    for item in items:
        by_alert.setdefault(item.alert_id, []).append(item)
    lines = [
        (max(group, key=lambda i: rank.get(i.severity, 0)), sorted({i.event for i in group}))
        for group in by_alert.values()
    ]
    lines.sort(key=lambda pair: (-rank.get(pair[0].severity, 0), host_name(pair[0])))
    shown, hidden = lines[: notify.MAX_DIGEST_ITEMS], max(0, len(lines) - notify.MAX_DIGEST_ITEMS)
    rule = notify.clean_text(rule_name, notify.MAX_NAME)
    what = {"opened": "opened", "severity_raised": "raised", "reopened": "reopened"}
    entries = [
        (
            f"{top.severity.capitalize()}: {host_name(top)} ({_user(top.uid)}), "
            + ", ".join(what.get(e, e) for e in events),
            alert_url(public_url, top.alert_id),
        )
        for top, events in shown
    ]
    count = len(lines)
    title = f"{count} alert{'s' if count != 1 else ''} to review"
    text = [title, "", *(f"- {label}\n  {url}" for label, url in entries)]
    if hidden:
        text.append(f"... and {hidden} more in the alert queue: {public_url.rstrip('/')}/alerts")
    text += ["", f'This digest comes from the notification rule "{rule}".']
    items_html = "".join(
        f'<li>{html.escape(label)}<br><a href="{html.escape(url)}">{html.escape(url)}</a></li>'
        for label, url in entries
    )
    more = f"<p>and {hidden} more in the alert queue.</p>" if hidden else ""
    page = (
        f"<p>{html.escape(title)}</p><ul>{items_html}</ul>{more}"
        f"<p><small>This digest comes from the notification rule \u201c{html.escape(rule)}\u201d.</small></p>"
    )
    return Mail(f"[Rogue] Alert digest: {title}", "\n".join(text) + "\n", _html(page))


def sample_mail() -> Mail:
    body = "This is a test email from Rogue. If you can read it, alert notifications can reach this address."
    return Mail("[Rogue] Test email", body + "\n", _html(f"<p>{html.escape(body)}</p>"))


def _html(body: str) -> str:
    return f'<!doctype html><html><body style="font-family: sans-serif">{body}</body></html>'


def build_message(mail: Mail, sender: str) -> EmailMessage:
    """The message. `To:` is the sender: the recipients are in the SMTP envelope only, so a reader never sees who else
    got it. The subject is one cleaned line and the SMTP policy refuses a header value with a line break, so no field
    can add a header."""
    message = EmailMessage(policy=policy.SMTP)
    message["Subject"] = notify.clean_text(mail.subject, 200)
    message["From"] = sender
    message["To"] = sender
    message["Date"] = formatdate(usegmt=True)
    message["Message-ID"] = make_msgid(domain=sender.rpartition("@")[2])
    message["Auto-Submitted"] = "auto-generated"
    message.set_content(mail.text)
    message.add_alternative(mail.html, subtype="html")
    return message
