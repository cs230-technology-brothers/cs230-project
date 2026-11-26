"""The scrubber the server re-runs over ingested text (ADR 0003): the training scrubber, `rogue_data.scrub`.

The sensor reports the `scrubber_version` it redacted with; the server compares it with `SCRUBBER_VERSION` here and
re-scrubs every event as a second check.
"""

from rogue_data.scrub import PATTERNS, SCRUBBER_VERSION, scrub

KINDS = list(PATTERNS)

__all__ = ["KINDS", "SCRUBBER_VERSION", "scrub"]
