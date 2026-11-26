"""Password hashing (argon2id) and the password policy of ADR 0005.

Hashing uses the argon2-cffi defaults (RFC 9106 low-memory profile). Verification of an unknown or unusable account
runs against a dummy hash so its timing matches a wrong password. No password is ever logged or stored in the clear.
"""

import string
from functools import lru_cache
from importlib import resources

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

MIN_LEN = 12
MAX_LEN = 128
MIN_DISTINCT = 4
HASHER = PasswordHasher()
DUMMY_HASH = HASHER.hash("rogue-dummy-password")
_STRIP = string.digits + string.punctuation + " "


@lru_cache(maxsize=1)
def blocklist() -> frozenset[str]:
    text = resources.files(__package__).joinpath("common_passwords.txt").read_text(encoding="utf-8")
    return frozenset(line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#"))


def hash_password(password: str) -> str:
    return HASHER.hash(password)


def verify_password(stored: str | None, password: str) -> bool:
    """True only for a real hash that matches. With no usable hash it still does the work of a verification."""
    try:
        matched = HASHER.verify(stored if stored is not None else DUMMY_HASH, password)
    except (VerificationError, InvalidHashError):
        matched = False
    return matched and stored is not None


def needs_rehash(stored: str) -> bool:
    try:
        return HASHER.check_needs_rehash(stored)
    except InvalidHashError:
        return False


def check_policy(password: str, *, email: str = "", current: str | None = None) -> str | None:
    """A reason code when the new password is refused, else None. No composition rules (NIST SP 800-63B)."""
    if len(password) < MIN_LEN:
        return "too_short"
    if len(password) > MAX_LEN:
        return "too_long"
    folded = password.casefold()
    if len(set(folded)) < MIN_DISTINCT:
        return "too_repetitive"
    if folded in blocklist() or folded.rstrip(_STRIP) in blocklist():
        return "common_password"
    local = email.partition("@")[0].casefold()
    if len(local) >= 4 and local in folded:
        return "contains_email"
    if current is not None and password == current:
        return "unchanged"
    return None
