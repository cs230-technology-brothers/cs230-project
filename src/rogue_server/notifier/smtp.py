"""Sending one message over SMTP, and turning every failure into a short code.

The host, port, security mode and credentials come from `Settings` (the environment); nothing here takes them from the
database or the API. STARTTLS is never optional: if the server does not offer it the send fails before the credentials
are used. An error is reported as a code from a fixed list, never as the library's message, which can echo addresses
or server banners.
"""

import smtplib
import socket
import ssl
from dataclasses import dataclass
from email.message import EmailMessage

from rogue_server.settings import Settings

TIMEOUT_SECONDS = 15.0


class SendError(Exception):
    """`code` is stored and shown; `permanent` means retrying cannot help."""

    def __init__(self, code: str, permanent: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.permanent = permanent


@dataclass(frozen=True)
class Outcome:
    accepted: int
    refused: int


def classify(exc: BaseException) -> SendError:
    if isinstance(exc, SendError):
        return exc
    if isinstance(exc, smtplib.SMTPNotSupportedError):
        return SendError("tls_unsupported")
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        return SendError("auth_failed")
    if isinstance(exc, smtplib.SMTPRecipientsRefused):
        codes = [code for code, _ in exc.recipients.values()]
        return SendError("recipients_refused", permanent=all(code >= 500 for code in codes))
    if isinstance(exc, smtplib.SMTPSenderRefused):
        return SendError("sender_refused", permanent=exc.smtp_code >= 500)
    if isinstance(exc, smtplib.SMTPResponseException):
        return SendError(f"rejected_{exc.smtp_code}", permanent=exc.smtp_code >= 500)
    if isinstance(exc, smtplib.SMTPServerDisconnected):
        return SendError("disconnected")
    if isinstance(exc, smtplib.SMTPException):
        return SendError("smtp_error")
    if isinstance(exc, ssl.SSLError):
        return SendError("tls_failed")
    if isinstance(exc, TimeoutError | socket.timeout):
        return SendError("timeout")
    if isinstance(exc, OSError):
        return SendError("connect_failed")
    return SendError("error")


def send(settings: Settings, message: EmailMessage, recipients: list[str]) -> Outcome:
    """Deliver to the recipients. Some refused is still a send (`Outcome.refused`); all refused raises `SendError`."""
    try:
        return _send(settings, message, recipients)
    except Exception as exc:
        raise classify(exc) from None  # from None: the original may carry addresses or credentials in its text


def _send(settings: Settings, message: EmailMessage, recipients: list[str]) -> Outcome:
    host, security = settings.rogue_smtp_host, settings.rogue_smtp_security
    context = ssl.create_default_context()
    if security == "tls":
        client: smtplib.SMTP = smtplib.SMTP_SSL(host, settings.smtp_port, timeout=TIMEOUT_SECONDS, context=context)
    else:
        client = smtplib.SMTP(host, settings.smtp_port, timeout=TIMEOUT_SECONDS)
    with client:
        client.ehlo()
        if security == "starttls":
            client.starttls(context=context)
            client.ehlo()
        if settings.rogue_smtp_username:
            password = settings.smtp_password()
            if password is None:
                raise SendError("credentials_missing")
            client.login(settings.rogue_smtp_username, password)
        refused = client.send_message(message, from_addr=settings.rogue_smtp_from, to_addrs=recipients)
    return Outcome(accepted=len(recipients) - len(refused), refused=len(refused))
