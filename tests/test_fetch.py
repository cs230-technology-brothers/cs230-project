import hashlib
import io
from dataclasses import replace

import pytest

from rogue_data import fetch, index
from rogue_data.source import HfFiles, UrlFile

PAYLOAD = b"label\ttext\nhuman\tls\n"
GOOD = UrlFile("https://example.com/f.tsv", "f.tsv", hashlib.sha256(PAYLOAD).hexdigest())


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Serve PAYLOAD for every URL and record the index in a temporary data directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(PAYLOAD))
    return tmp_path


def test_url_download_checks_the_checksum_and_records_it(served, fake_source):
    fetch.fetch(replace(fake_source, download=(GOOD,)))
    assert (served / "data" / "raw" / "fake" / "f.tsv").read_bytes() == PAYLOAD
    assert index.read("fake")["raw_bytes"] == len(PAYLOAD)


def test_url_download_rejects_a_wrong_checksum_and_leaves_no_file(served, fake_source):
    with pytest.raises(ValueError, match="expected sha256"):
        fetch.fetch(replace(fake_source, download=(replace(GOOD, sha256="0" * 64),)))
    assert not list((served / "data" / "raw").rglob("f.tsv*"))


def test_hf_files_are_downloaded_at_the_pinned_revision(monkeypatch, tmp_path, fake_source):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_download(repo_id, path, repo_type, revision, local_dir):
        calls.append((repo_id, path, repo_type, revision))
        target = local_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(PAYLOAD)
        return str(target)

    monkeypatch.setattr(fetch, "hf_hub_download", fake_download)
    fetch.fetch(replace(fake_source, download=(HfFiles("org/repo", "a" * 40, ("data/x.parquet",), subdir="one"),)))
    assert calls == [("org/repo", "data/x.parquet", "dataset", "a" * 40)]
    assert (tmp_path / "data" / "raw" / "fake" / "one" / "data" / "x.parquet").read_bytes() == PAYLOAD
    assert index.read("fake")["raw_bytes"] == len(PAYLOAD)


def test_hf_files_need_a_commit_sha():
    with pytest.raises(ValueError, match="commit sha"):
        HfFiles("org/repo", "main", ("x",))
