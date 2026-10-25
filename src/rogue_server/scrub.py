"""The scrubber the server re-runs over ingested text (ADR 0003): `rogue_data.scrub` if installed, else a dev stub.

The real API is `PATTERNS` (kind -> regex) and `scrub(text) -> (text, Counter)`. It has no version yet; until the
follow-up `SCRUBBER_VERSION` lands in it (architecture.md section 13), the version is derived from the module source.
"""

import hashlib
import importlib
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

STUB_VERSION = "dev-stub-0"

# Same kind names as the real scrubber, for the few patterns the stub covers.
_STUB_PATTERNS: dict[str, re.Pattern[str]] = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\n.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "bearer_token": re.compile(r"(\bBearer\s+)(?!<)[A-Za-z0-9._~+/=-]{16,}", re.I),
    "credential_assignment": re.compile(
        r"(\b(?:passw(?:or)?d|secret|token)[\"']?\s*[:=]\s*[\"']?)(?!<)[^\s'\"]{4,}", re.I
    ),
}


def _stub_scrub(text: str) -> tuple[str, Counter[str]]:
    found: Counter[str] = Counter()
    for kind, pattern in _STUB_PATTERNS.items():
        replacement = rf"\1<REDACTED:{kind}>" if pattern.groups else f"<REDACTED:{kind}>"
        text, count = pattern.subn(replacement, text)
        if count:
            found[kind] += count
    return text, found


def _load() -> tuple[Callable[[str], tuple[str, Counter[str]]], list[str], str, bool]:
    try:
        module = importlib.import_module("rogue_data.scrub")
    except ImportError:
        return _stub_scrub, list(_STUB_PATTERNS), STUB_VERSION, False
    version = getattr(module, "SCRUBBER_VERSION", None)
    if not isinstance(version, str) or not version:
        source = Path(module.__file__ or "").read_bytes()
        version = "scrub-" + hashlib.sha256(source).hexdigest()[:12]
    return module.scrub, list(module.PATTERNS), version, True


scrub, KINDS, SCRUBBER_VERSION, REAL = _load()


def is_stub() -> bool:
    return not REAL
