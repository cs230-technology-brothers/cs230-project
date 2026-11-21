"""The plain-words delivery status and error text: every code the notifier writes has words, and an unknown code is
never echoed."""

import pytest

from rogue_server.api.notifications import words


@pytest.mark.parametrize(
    ("code", "text"),
    [
        ("auth_failed", "The mail server refused the login"),
        ("connect_failed", "Couldn't connect to the mail server"),
        ("rejected_554", "The mail server rejected the email (answer 554)"),
        ("partial_refused_1", "Sent, but the mail server refused 1 recipient"),
        ("partial_refused_3", "Sent, but the mail server refused 3 recipients"),
        ("not_configured", "Skipped because the mail server is not set up"),
        ("x@evil.test", words.UNLISTED),
        ("rejected_99999", words.UNLISTED),
    ],
)
def test_an_error_code_has_words(code: str, text: str) -> None:
    assert words.error_text(code) == text
    assert "evil" not in (words.error_text(code) or "")


def test_no_error_is_no_text_and_every_status_has_words() -> None:
    assert words.error_text(None) is None
    assert [words.status_text(s) for s in ("queued", "sent", "failed", "skipped")] == [
        "Waiting to be sent",
        "Sent",
        "Failed",
        "Skipped",
    ]
    assert words.status_text("bogus") == "Unknown"
