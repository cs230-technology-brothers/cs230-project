"""A client over the API, on the tables the parent conftest builds."""

import pytest
from fastapi.testclient import TestClient

from rogue_data import index
from rogue_reader import api
from rogue_reader.data import ANNOTATIONS_ENV, ENV


@pytest.fixture
def client(data_dir, twin_dir, tmp_path, monkeypatch) -> TestClient:
    """The two-source tables plus gamma, marks under a fresh directory, and an empty data/index."""
    monkeypatch.setenv(ENV, f"{data_dir}:{twin_dir}")
    monkeypatch.setenv(ANNOTATIONS_ENV, str(tmp_path / "annotations"))
    monkeypatch.setattr(index, "INDEX_DIR", tmp_path / "index")
    api.store.cache_clear()
    return TestClient(api.app)
