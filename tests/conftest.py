import pytest

from rogue_data.source import Source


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
