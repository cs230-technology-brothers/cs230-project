"""Notification text rules and the emails, with no database: what may reach a header, what a mail says and does not."""

import uuid
from datetime import UTC, datetime
from email import policy
from email.parser import BytesParser

import pytest

from rogue_server import notify
from rogue_server.notifier import render

PUBLIC = "https://rogue.lab.test"
ALERT = str(uuid.uuid4())


def item(**fields: object) -> render.Item:
    values: dict[str, object] = {
        "alert_id": ALERT,
        "host": "web-1",
        "uid": 1000,
        "severity": "high",
        "event": "opened",
        "opened_at": datetime(2026, 10, 28, 9, 30, tzinfo=UTC),
        "policy": "Balanced",
    }
    return render.Item(**{**values, **fields})  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", ["soc@example.org", "a.b+tag@sub.example.org", "x@e-x.co"])
def test_plain_addresses_are_accepted(value: str) -> None:
    assert notify.check_address(value) == value


def test_the_domain_is_lower_cased_and_the_local_part_kept() -> None:
    assert notify.check_address("Soc@EXAMPLE.Org") == "Soc@example.org"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "no-at-sign",
        "a@b",  # no dot in the domain
        "a@@b.org",
        "a b@example.org",
        "a@example.org\nBcc: x@example.org",
        "a@example.org\r\n",
        "a@example.org,b@example.org",
        '"quoted"@example.org',
        "Name <a@example.org>",
        "a@[127.0.0.1]",
        "a@-bad.org",
        "a@exämple.org",
        "a..b@example.org",
        "a@example.org\x00",
        "x" * 65 + "@example.org",
        "a@" + "x" * 250 + ".org",
    ],
)
def test_anything_but_a_plain_ascii_address_is_refused(value: str) -> None:
    with pytest.raises(notify.AddressError):
        notify.check_address(value)


def test_clean_text_makes_one_printable_line_within_the_limit() -> None:
    assert notify.clean_text("a\r\nb\tc\x00d\u2028e  f", 80) == "a b c d e f"
    assert notify.clean_text("x" * 100, 10) == "x" * 9 + "\u2026"


def test_a_subject_has_no_line_break_whatever_the_host_name_holds() -> None:
    mail = render.alert_mail(item(host="web-1\r\nBcc: evil@example.org"), PUBLIC, "rule\nX-Evil: 1")
    assert "\r" not in mail.subject and "\n" not in mail.subject
    assert mail.subject == "[Rogue] High: possible AI agent on web-1 Bcc: evil@example.org"
    message = render.build_message(mail, "rogue@lab.test", ["soc@example.org"])
    parsed = BytesParser(policy=policy.default).parsebytes(message.as_bytes())
    assert parsed["Bcc"] is None and parsed["X-Evil"] is None
    assert parsed["To"] == "soc@example.org" and parsed["Auto-Submitted"] == "auto-generated"


def test_a_header_the_policy_would_split_is_refused_not_sent() -> None:
    mail = render.Mail("subject", "text", "<p>html</p>")
    with pytest.raises(ValueError):
        render.build_message(mail, "rogue@lab.test\nBcc: x@example.org", ["soc@example.org"])


def test_a_long_host_name_is_cut_in_the_subject_and_an_empty_one_has_a_fallback() -> None:
    assert len(render.alert_mail(item(host="h" * 500), PUBLIC, "r").subject) < 140
    assert "unknown host" in render.alert_mail(item(host=" \n "), PUBLIC, "r").subject


def test_an_alert_mail_links_to_the_alert_and_says_no_command() -> None:
    mail = render.alert_mail(item(), PUBLIC + "/", "On-call")
    link = f"{PUBLIC}/alerts/{ALERT}"
    assert link in mail.text and f'href="{link}"' in mail.html
    assert "Host: web-1" in mail.text and "uid 1000" in mail.text and "2026-10-28 09:30 UTC" in mail.text
    assert '"On-call"' in mail.text
    assert "$ " not in mail.text and "<pre>" not in mail.html and "Redacted commands" not in mail.text


def test_the_html_escapes_everything_and_has_no_scripts_or_images() -> None:
    mail = render.alert_mail(item(host="<script>alert(1)</script>", policy="<b>x</b>"), PUBLIC, "<i>r</i>")
    for bad in ("<script", "<b>x", "<i>r", "<img", "javascript:"):
        assert bad not in mail.html
    assert "&lt;script&gt;" in mail.html


def test_commands_appear_only_when_given_at_most_three_each_cut_short() -> None:
    commands = ("ls", "cat <REDACTED:token>", "x" * 500, "fourth", "fifth")
    mail = render.alert_mail(item(commands=commands), PUBLIC, "r")
    lines = [line for line in mail.text.splitlines() if line.startswith("  $ ")]
    assert len(lines) == 3 and lines[1] == "  $ cat <REDACTED:token>"
    assert len(lines[2]) <= len("  $ ") + notify.MAX_COMMAND_CHARS
    assert "fourth" not in mail.text and "&lt;REDACTED:token&gt;" in mail.html
    assert "<REDACTED" not in mail.html


def test_the_commands_are_one_line_each() -> None:
    mail = render.alert_mail(item(commands=("echo a\nBcc: x@example.org",)), PUBLIC, "r")
    assert "  $ echo a Bcc: x@example.org" in mail.text


@pytest.mark.parametrize(
    ("event", "words"),
    [("opened", "scored a session"), ("severity_raised", "raised to high"), ("reopened", "reopened at high")],
)
def test_the_verdict_names_the_event(event: str, words: str) -> None:
    assert words in render.alert_mail(item(event=event), PUBLIC, "r").text


def test_a_digest_lists_one_line_per_alert_highest_severity_first() -> None:
    other = str(uuid.uuid4())
    items = [
        item(severity="medium", event="opened"),
        item(severity="high", event="severity_raised"),
        item(alert_id=other, host="db-1", severity="low", event="opened"),
    ]
    mail = render.digest_mail(items, PUBLIC, "Daily")
    assert mail.subject == "[Rogue] Alert digest: 2 alerts to review"
    body = mail.text
    assert body.index("High: web-1") < body.index("Low: db-1")
    assert "opened, raised" in body and f"{PUBLIC}/alerts/{ALERT}" in body and f"{PUBLIC}/alerts/{other}" in body
    assert "$ " not in body


def test_a_long_digest_is_capped_and_says_how_many_are_left() -> None:
    items = [item(alert_id=str(uuid.uuid4())) for _ in range(notify.MAX_DIGEST_ITEMS + 7)]
    mail = render.digest_mail(items, PUBLIC, "Daily")
    assert mail.text.count("/alerts/") == notify.MAX_DIGEST_ITEMS
    assert f"{PUBLIC}/alerts\n" in mail.text  # the pointer to the queue
    assert "and 7 more" in mail.text
    assert "1 alert to review" in render.digest_mail(items[:1], PUBLIC, "Daily").subject


def test_the_sample_mail_says_what_it_is() -> None:
    mail = render.sample_mail()
    assert mail.subject == "[Rogue] Test email" and "test email" in mail.text
