"""The `models` service on a tiny fake release: the serving dir is checked against the pinned tarball."""

import json
from pathlib import Path

import pytest

from rogue_authorship import MODEL, UNITS, release
from rogue_server import models

RUN = "20991231-000001"
TAG = f"authorship-{RUN}"
FILES = ["config.json", "results.csv", *(f"{u}__{MODEL}/{n}" for u in UNITS for n in release.MODEL_FILES)]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run = tmp_path / "src" / RUN
    for name in [*FILES, "tfidf_commands.joblib", "tfidf_windows.joblib"]:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(name.encode())
    (run / "config.json").write_text(json.dumps({"git": "abc", "SEED": 0}))
    (run / "predictions").mkdir()
    (run / "predictions" / "commands__tfidf.parquet").write_bytes(b"p")
    monkeypatch.setattr(
        release,
        "bundle",
        lambda run_dir: sorted([*FILES, "tfidf_commands.joblib", "predictions/commands__tfidf.parquet"]),
    )
    monkeypatch.setattr(release, "_notes", lambda *args: "notes")
    monkeypatch.setattr(release, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "runs" / "releases")
    out = release.pack(run, release.CACHE_DIR)
    monkeypatch.setitem(release.RELEASES, TAG, {"sha256": release.sha256(out), "scrubber_version": "t"})
    monkeypatch.setattr(release, "download", lambda *args: pytest.fail("downloaded"))
    return tmp_path / "runs"


def test_prepare_unpacks_without_the_pickles_and_is_idempotent(root: Path) -> None:
    dest = models.prepare(TAG)
    assert dest == root / "serving" / RUN
    assert not list(dest.glob("tfidf_*")) and (dest / release.MANIFEST).is_file()
    assert models.prepare(TAG) == dest


def test_prepare_downloads_when_the_cache_lacks_the_tarball(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models.prepare(TAG)
    tarball = release.CACHE_DIR / f"{TAG}.tar.gz"
    kept = tarball.read_bytes()
    tarball.unlink()
    monkeypatch.setattr(release, "download", lambda tag: tarball.write_bytes(kept) and tarball)
    assert models.prepare(TAG) == root / "serving" / RUN


def test_a_tampered_file_with_a_regenerated_manifest_is_refused(root: Path) -> None:
    dest = models.prepare(TAG)
    (dest / f"commands__{MODEL}" / "model.safetensors").write_bytes(b"evil")
    manifest = release.read_manifest(dest)
    release._write_manifest(dest, {name: release.sha256(dest / name) for name in manifest})
    release.verify_run(dest)
    with pytest.raises(release.IntegrityError, match="SHA256 mismatch"):
        models.prepare(TAG)


@pytest.mark.parametrize("change", ["extra", "missing", "symlink"])
def test_extra_missing_and_symlinked_files_are_refused(root: Path, change: str) -> None:
    dest = models.prepare(TAG)
    if change == "extra":
        (dest / "pickle.joblib").write_bytes(b"x")
    elif change == "missing":
        (dest / "results.csv").unlink()
    else:
        (dest / "results.csv").unlink()
        (dest / "results.csv").symlink_to(dest / "config.json")
    with pytest.raises(release.IntegrityError):
        models.prepare(TAG)


def test_a_swapped_cached_tarball_is_refused(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models.prepare(TAG)
    (release.CACHE_DIR / f"{TAG}.tar.gz").write_bytes(b"not the release")
    monkeypatch.setattr(release, "download", lambda tag: release.CACHE_DIR / f"{tag}.tar.gz")
    with pytest.raises(ValueError, match="not the pinned"):
        models.prepare(TAG)
