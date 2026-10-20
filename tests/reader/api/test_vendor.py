"""The vendored browser libraries: every file VENDOR.md records is present, matches its hash and fits under the
repository's file cap, and the Vega-Lite build is the schema version Altair emits."""

import hashlib
import re
from pathlib import Path

import altair

from rogue_reader import api

VENDOR = Path(api.__file__).parent / "static" / "vendor"
FILE_CAP = 5_000_000


def recorded() -> dict[str, str]:
    """File name to sha256 for every row of VENDOR.md's table."""
    rows = [row for row in (VENDOR / "VENDOR.md").read_text().splitlines() if row.startswith("| `")]
    assert rows, "VENDOR.md lists no files"
    digests = {}
    for row in rows:
        found = re.fullmatch(r"\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|", row)
        assert found, row
        digests[found.group(1)] = found.group(2)
    return digests


def test_every_vendored_file_matches_its_recorded_hash_and_fits_the_repository():
    for name, digest in recorded().items():
        path = VENDOR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        assert path.stat().st_size < FILE_CAP, name
    for path in VENDOR.iterdir():
        assert path.stat().st_size < FILE_CAP, path.name


def test_vega_lite_is_the_schema_altair_emits():
    assert f"vega-lite-{altair.SCHEMA_VERSION.lstrip('v')}.min.js" in recorded()
