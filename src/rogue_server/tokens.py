"""Host and enrollment tokens (ADR 0005): `rgh_<id>.<secret>` and `rge_<id>.<secret>`.

The secret is 32 random bytes, so a fast hash is right: only sha256(secret) is stored, and it is compared in constant
time. A token is shown once and never logged.
"""

import hashlib
import hmac
import re
import secrets
import string
from dataclasses import dataclass
from typing import Literal

TokenKind = Literal["rge", "rgh"]
ID_ALPHABET = string.ascii_letters + string.digits
ID_LEN = 12
TOKEN_RE = re.compile(r"(rg[eh])_([A-Za-z0-9]{12})\.([A-Za-z0-9_-]{43})")
# Compared against when the id is unknown, so unknown and wrong tokens do the same work.
DUMMY_DIGEST = hashlib.sha256(b"rogue-dummy-secret").digest()


@dataclass(frozen=True)
class ParsedToken:
    kind: TokenKind
    id: str
    digest: bytes


def new_token(kind: TokenKind) -> tuple[str, str, bytes]:
    """(token, id, sha256 of the secret). The token is the only copy of the secret."""
    token_id = "".join(secrets.choice(ID_ALPHABET) for _ in range(ID_LEN))
    secret = secrets.token_urlsafe(32)
    return f"{kind}_{token_id}.{secret}", token_id, hashlib.sha256(secret.encode()).digest()


def parse_token(value: str) -> ParsedToken | None:
    match = TOKEN_RE.fullmatch(value)
    if match is None:
        return None
    kind, token_id, secret = match.groups()
    return ParsedToken(kind=kind, id=token_id, digest=hashlib.sha256(secret.encode()).digest())  # ty: ignore[invalid-argument-type]


def bearer(header: str | None) -> str | None:
    """The token of an `Authorization: Bearer <token>` header, else None."""
    if header is None:
        return None
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


def digests_equal(stored: bytes | None, presented: bytes) -> bool:
    """Constant time; an unknown id compares against the dummy digest and is always False."""
    known = stored is not None
    equal = hmac.compare_digest(stored if stored is not None else DUMMY_DIGEST, presented)
    return known and equal
