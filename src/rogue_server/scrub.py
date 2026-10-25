"""The scrubber the server re-runs over ingested text (ADR 0003): `rogue_data.scrub` if installed, else the shared dev
stub (`rogue_data.scrub_stub`, also used by the replay client, so both sides report the same version)."""

from rogue_data.scrub_load import load
from rogue_data.scrub_stub import STUB_VERSION

_loaded = load(allow_stub=True)
scrub = _loaded.scrub
KINDS = _loaded.kinds
SCRUBBER_VERSION = _loaded.version
REAL = _loaded.real

__all__ = ["KINDS", "REAL", "SCRUBBER_VERSION", "STUB_VERSION", "is_stub", "scrub"]


def is_stub() -> bool:
    return not REAL
