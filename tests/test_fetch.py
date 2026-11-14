import hashlib
import io
from dataclasses import replace

import pytest

from rogue_data import fetch, index
from rogue_data.source import HfFiles, RepoFile, UrlFile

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


def _committed(tmp_path, monkeypatch) -> RepoFile:
    """A snapshot file committed in a temporary repository, and its pin."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data" / "snapshots" / "fake" / "answers.json.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    return RepoFile("data/snapshots/fake/answers.json.gz", hashlib.sha256(PAYLOAD).hexdigest())


def test_a_repo_file_is_copied_into_raw_once_its_checksum_matches(tmp_path, monkeypatch, fake_source):
    item = _committed(tmp_path, monkeypatch)
    fetch.fetch(replace(fake_source, download=(item,)))
    assert (tmp_path / "data" / "raw" / "fake" / "answers.json.gz").read_bytes() == PAYLOAD
    assert index.read("fake")["raw_bytes"] == len(PAYLOAD)


def test_a_repo_file_that_changed_since_it_was_pinned_fails_and_is_not_copied(tmp_path, monkeypatch, fake_source):
    item = replace(_committed(tmp_path, monkeypatch), sha256="0" * 64)
    with pytest.raises(ValueError, match="answers.json.gz: expected sha256"):
        fetch.fetch(replace(fake_source, download=(item,)))
    assert not (tmp_path / "data" / "raw" / "fake").exists()


def test_snapshot_runs_the_source_snapshot_into_its_own_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    seen = []

    def take(out):
        seen.append(out)
        (out / "a.json.gz").write_bytes(PAYLOAD)
        return [out / "a.json.gz"]

    monkeypatch.setattr(fetch, "snapshotter", lambda source_id: take)
    fetch.snapshot("fake")
    assert seen == [fetch.SNAPSHOT_DIR / "fake"]
    assert hashlib.sha256(PAYLOAD).hexdigest() in capsys.readouterr().out


def test_a_source_without_a_snapshot_cannot_take_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="nl2bash takes no snapshot"):
        fetch.snapshot("nl2bash")
    assert not (tmp_path / "data").exists()
