import hashlib
import io
from dataclasses import replace

import pytest

from rogue_data import fetch, index
from rogue_data.source import UrlFile

PAYLOAD = b"label\ttext\nhuman\tls\n"
GOOD = UrlFile("https://example.com/f.tsv", "f.tsv", hashlib.sha256(PAYLOAD).hexdigest())


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Serve PAYLOAD for every URL and record the index in a temporary data directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(PAYLOAD))
    return tmp_path


def test_fetch_writes_the_file_and_records_its_size(served, fake_source):
    fetch.fetch(replace(fake_source, download=(GOOD,)))
    assert (served / "data" / "raw" / "fake" / "f.tsv").read_bytes() == PAYLOAD
    assert index.read("fake")["raw_bytes"] == len(PAYLOAD)


def test_fetch_rejects_a_wrong_checksum_and_leaves_no_file(served, fake_source):
    with pytest.raises(ValueError, match="expected sha256"):
        fetch.fetch(replace(fake_source, download=(replace(GOOD, sha256="0" * 64),)))
    assert not (served / "data" / "raw" / "fake" / "f.tsv").exists()
