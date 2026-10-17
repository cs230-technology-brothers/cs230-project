import pytest

from rogue_data.source import Source


@pytest.fixture(scope="session")
def fake_source() -> Source:
    return Source(
        id="fake",
        name="Fake",
        url="https://example.com",
        roles=("R2",),
        license="MIT",
        attribution="nobody",
        redistribute=True,
        use="train",
        provenance="logged",
        download=(),
        label_kind=None,
        split_key=None,
        notes="",
    )
