"""The dev stand-in for `rogue_data.scrub` until the real scrubber is on this branch (ADR 0003).

The server re-scrub adapter and the sensor side (replay client, agent) both import it, so their patterns and
version string cannot drift. No dependencies beyond the standard library.
"""

import re
from collections import Counter

STUB_VERSION = "dev-stub-0"

# Same kind names as the real scrubber, for the few patterns the stub covers.
STUB_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\n.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "bearer_token": re.compile(r"(\bBearer\s+)(?!<)[A-Za-z0-9._~+/=-]{16,}", re.I),
    "credential_assignment": re.compile(
        r"(\b(?:passw(?:or)?d|secret|token)[\"']?\s*[:=]\s*[\"']?)(?!<)[^\s'\"]{4,}", re.I
    ),
}


def stub_scrub(text: str) -> tuple[str, Counter[str]]:
    found: Counter[str] = Counter()
    for kind, pattern in STUB_PATTERNS.items():
        replacement = rf"\1<REDACTED:{kind}>" if pattern.groups else f"<REDACTED:{kind}>"
        text, count = pattern.subn(replacement, text)
        if count:
            found[kind] += count
    return text, found
