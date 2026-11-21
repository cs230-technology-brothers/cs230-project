import pytest

from rogue_authorship import config as cfg

# the sources of the synthetic raw tables (test_views.data_dir, test_audit.SOURCES); they declare no use_restriction
SYNTHETIC = {"hum", "ops", "bot", "held", "base"}


@pytest.fixture(scope="session", autouse=True)
def synthetic_sources():
    """config.source_ids() with the synthetic sources, so configs and raw_files() accept them."""
    real = cfg.source_ids
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cfg, "source_ids", lambda: real() | SYNTHETIC)
        yield
