from importlib.util import find_spec

import pytest

from rogue_data.source import Source

# rogue_authorship needs the authorship dependency group (torch, transformers, pandas, ...). Without it its tests are
# not collected, so a plain `uv run pytest` runs the rogue_data tests; `just test` installs the group
MISSING = [m for m in ("pandas", "torch", "transformers") if find_spec(m) is None]
collect_ignore_glob = ["authorship/*"] if MISSING else []


def pytest_report_header() -> str | None:
    if MISSING:
        return f"tests/authorship not collected: {', '.join(MISSING)} missing (`uv run --group authorship pytest`)"
    return None


@pytest.fixture(scope="session")
def fake_source() -> Source:
    return Source(
        id="fake",
        name="Fake",
        url="https://example.com",
        roles=("honest",),
        license="MIT",
        use_restriction=None,
        attribution="nobody",
        redistribute=True,
        provenance="logged",
        download=(),
        label_kind=None,
        split_key=None,
        notes="",
    )
