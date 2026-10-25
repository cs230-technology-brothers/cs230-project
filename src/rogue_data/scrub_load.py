"""Load the scrubber the same way on the server and on the sensor side: `rogue_data.scrub` if installed, else the
dev stub (only when the caller allows it).

The real API is `PATTERNS` (kind -> regex) and `scrub(text) -> (text, Counter)`. It has no version yet; until the
follow-up `SCRUBBER_VERSION` lands in it (architecture.md section 13), the version is derived from the module source.
"""

import hashlib
import importlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rogue_data.scrub_stub import STUB_PATTERNS, STUB_VERSION, stub_scrub


class ScrubberUnavailableError(ImportError):
    """`rogue_data.scrub` is not importable and the stub was not allowed."""


@dataclass(frozen=True)
class Scrubber:
    scrub: Callable[[str], tuple[str, Counter[str]]]
    kinds: list[str]
    version: str
    real: bool


def load(*, allow_stub: bool) -> Scrubber:
    try:
        module = importlib.import_module("rogue_data.scrub")
    except ModuleNotFoundError as error:
        if error.name != "rogue_data.scrub":  # an import inside the real scrubber failed: never fall back
            raise
        if not allow_stub:
            raise ScrubberUnavailableError(
                "rogue_data.scrub is not importable, so text cannot be redacted with the real scrubber"
            ) from None
        return Scrubber(stub_scrub, list(STUB_PATTERNS), STUB_VERSION, real=False)
    version = getattr(module, "SCRUBBER_VERSION", None)
    if not isinstance(version, str) or not version:
        source = Path(module.__file__ or "").read_bytes()
        version = "scrub-" + hashlib.sha256(source).hexdigest()[:12]
    return Scrubber(module.scrub, list(module.PATTERNS), version, real=True)
