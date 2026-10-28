"""Email notifications: the vocabulary and text rules shared by the api (rules) and the notifier (delivery).

Pure Python. Everything that ends up in a header (subject, addresses) goes through here first, so a host name with a
newline in it cannot add a header, and a recipient is accepted only as a plain ASCII address.
"""

import re
from typing import Literal

RuleEvent = Literal["opened", "severity_raised", "reopened"]
Mode = Literal["immediate", "daily_digest"]
RULE_EVENTS: tuple[RuleEvent, ...] = ("opened", "severity_raised", "reopened")
MODES: tuple[Mode, ...] = ("immediate", "daily_digest")

MAX_RECIPIENTS = 20
MAX_RULES = 100
MAX_NAME = 80
MAX_ADDRESS = 254
MAX_ERROR = 200
MAX_HOST_IN_SUBJECT = 80
DEFAULT_DIGEST_HOUR = 8
MAX_COMMANDS = 3  # the opt-in per-email cap
MAX_COMMAND_CHARS = 200
MAX_DIGEST_ITEMS = 50

# Plain ASCII addresses only: no quoted local parts, comments, display names or IP literals. That also rules out
# whitespace and control characters, so an address can never carry a line break into a header or the SMTP envelope.
_LOCAL = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_ADDRESS = re.compile(rf"(?P<local>{_LOCAL})@(?P<domain>{_LABEL}(?:\.{_LABEL})+)")


class AddressError(ValueError):
    pass


def check_address(value: str) -> str:
    """The address with its domain in lower case, or `AddressError`."""
    if len(value) > MAX_ADDRESS:
        raise AddressError("too long")
    match = _ADDRESS.fullmatch(value)
    if match is None or len(match["local"]) > 64:
        raise AddressError("not an email address")
    return f"{match['local']}@{match['domain'].lower()}"


def clean_text(value: str, limit: int) -> str:
    """One printable line: control, format and line-separator characters (anything `str.isprintable` refuses) become
    spaces; runs of white space collapse; longer text is cut with an ellipsis. For header values and one-line fields."""
    flat = "".join(c if c.isprintable() else " " for c in value)
    flat = " ".join(flat.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "\u2026"
