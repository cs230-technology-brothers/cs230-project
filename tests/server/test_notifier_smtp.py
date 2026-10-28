"""The SMTP client against the in-process server: what is sent, and that a failure becomes a short code with no
address, banner or credential in it."""

import smtplib
import socket
import ssl

import pytest
from pydantic import SecretStr

from rogue_server.notifier import render, smtp
from rogue_server.settings import Settings

from .fake_smtp import FakeSmtp

RECIPIENTS = ["soc@example.org", "ops@example.org"]


def settings(port: int, **fields: object) -> Settings:
    values: dict[str, object] = {
        "rogue_env": "development",
        "rogue_smtp_host": "127.0.0.1",
        "rogue_smtp_port": port,
        "rogue_smtp_security": "none",
        "rogue_smtp_from": "rogue@lab.test",
        **fields,
    }
    return Settings(**values)  # ty: ignore[invalid-argument-type]


def message() -> object:
    return render.build_message(render.sample_mail(), "rogue@lab.test", RECIPIENTS)


def test_a_message_is_delivered_to_every_recipient() -> None:
    with FakeSmtp() as server:
        outcome = smtp.send(settings(server.port), message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert (outcome.accepted, outcome.refused) == (2, 0)
    got = server.state.messages[0]
    assert (got.sender, got.recipients) == ("rogue@lab.test", RECIPIENTS)
    assert got.message["Subject"] == "[Rogue] Test email" and "test email" in got.body("plain")


def test_starttls_is_never_optional_and_the_password_is_not_sent_without_it() -> None:
    with FakeSmtp() as server:
        cfg = settings(
            server.port, rogue_smtp_security="starttls", rogue_smtp_username="u", rogue_smtp_password=SecretStr("pw")
        )
        with pytest.raises(smtp.SendError) as raised:
            smtp.send(cfg, message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert raised.value.code == "tls_unsupported" and not raised.value.permanent
    assert not any(c.upper().startswith(("AUTH", "MAIL")) for c in server.state.commands)
    assert server.state.messages == []


def test_a_login_without_a_password_fails_before_connecting_further() -> None:
    with FakeSmtp() as server, pytest.raises(smtp.SendError) as raised:
        smtp.send(settings(server.port, rogue_smtp_username="u"), message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert raised.value.code == "credentials_missing"


def test_all_recipients_refused_is_a_permanent_code_without_the_server_text() -> None:
    with FakeSmtp() as server:
        server.state.mode = "reject_rcpt"
        with pytest.raises(smtp.SendError) as raised:
            smtp.send(settings(server.port), message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert (raised.value.code, raised.value.permanent) == ("recipients_refused", True)
    assert "secret-mailbox" not in str(raised.value) and "secret-mailbox" not in repr(raised.value.__cause__)


@pytest.mark.parametrize(
    ("mode", "code", "permanent"), [("data_451", "rejected_451", False), ("data_554", "rejected_554", True)]
)
def test_a_refused_message_is_a_code_that_says_whether_to_retry(mode: str, code: str, permanent: bool) -> None:
    with FakeSmtp() as server:
        server.state.mode = mode
        with pytest.raises(smtp.SendError) as raised:
            smtp.send(settings(server.port), message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert (raised.value.code, raised.value.permanent) == (code, permanent)
    assert "secret-mailbox" not in str(raised.value)


def test_a_closed_port_is_a_connect_failure() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(smtp.SendError) as raised:
        smtp.send(settings(port), message(), RECIPIENTS)  # ty: ignore[invalid-argument-type]
    assert (raised.value.code, raised.value.permanent) == ("connect_failed", False)


@pytest.mark.parametrize(
    ("exc", "code", "permanent"),
    [
        (smtplib.SMTPNotSupportedError("x"), "tls_unsupported", False),
        (smtplib.SMTPAuthenticationError(535, b"bad credentials for user@example.org"), "auth_failed", False),
        (smtplib.SMTPSenderRefused(553, b"no", "a@b.c"), "sender_refused", True),
        (smtplib.SMTPSenderRefused(451, b"no", "a@b.c"), "sender_refused", False),
        (smtplib.SMTPRecipientsRefused({"a@b.c": (450, b"later")}), "recipients_refused", False),
        (smtplib.SMTPServerDisconnected("x"), "disconnected", False),
        (smtplib.SMTPException("x"), "smtp_error", False),
        (ssl.SSLError("x"), "tls_failed", False),
        (TimeoutError(), "timeout", False),
        (ConnectionRefusedError("host.internal:25"), "connect_failed", False),
        (RuntimeError("boom"), "error", False),
    ],
)
def test_classify_maps_each_failure_to_a_fixed_code(exc: BaseException, code: str, permanent: bool) -> None:
    got = smtp.classify(exc)
    assert (got.code, got.permanent) == (code, permanent)
    assert str(got) == code
