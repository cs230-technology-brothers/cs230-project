import pytest

from rogue_data.source import Source


@pytest.fixture(scope="session")
def fake_source() -> Source:
    return Source(
        id="fake",
        url="https://example.com",
        roles=("honest",),
        license="MIT",
        attribution="nobody",
        redistribute=True,
        provenance="logged",
        download=(),
        notes="",
    )
