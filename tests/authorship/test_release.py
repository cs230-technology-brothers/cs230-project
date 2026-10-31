import io
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from rogue_authorship import MODEL, release

RUN = "20991231-000000"
TAG = f"authorship-{RUN}"
SHIPPED = [
    "config.json",
    "results.csv",
    "tfidf_commands.joblib",
    "tfidf_windows.joblib",
    "predictions/commands__tfidf.parquet",
    "predictions/windows__tfidf.parquet",
    *(f"{unit}__{MODEL}/{name}" for unit in ["commands", "windows"] for name in release.MODEL_FILES),
]
NOT_SHIPPED = [
    "commands.parquet",
    "windows.parquet",
    "pretrain_corpus.parquet",
    f"notebook_{RUN}.ipynb",
    f"commands__{MODEL}_log.csv",
    f"commands__{MODEL}/training_args.bin",
    f"windows__{MODEL}/training_args.bin",
    f"commands__{MODEL}_checkpoints/checkpoint-1/model.safetensors",
]


@pytest.fixture
def run_dir(tmp_path):
    run = tmp_path / "runs" / RUN
    for name in SHIPPED + NOT_SHIPPED:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(name.encode())
    (run / "config.json").write_text(json.dumps({"git": "abc1234", "SEED": 0}))
    rows = [
        dict(
            unit=unit,
            model=model,
            subset=subset,
            n=10,
            n_human=4,
            n_ai=6,
            auroc=0.9,
            ap=0.9,
            macro_f1=0.8,
            t_f1=0.5,
            t_fpr=0.9,
        )
        | {"tpr@fpr": 0.7, "fpr@fpr": 0.01}
        for unit in ["commands", "windows"]
        for model in [MODEL, "tfidf", "length"]
        for subset in ["dev", "test", "test_matched", "eval_only"]
    ]
    pd.DataFrame(rows).to_csv(run / "results.csv", index=False)
    return run


@pytest.fixture
def no_gh(monkeypatch):
    """Record gh and git commands instead of running them."""
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        stdout = "0123456789abcdef\n" if cmd[0] == "git" and cmd[1] != "status" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(release.subprocess, "run", run)
    monkeypatch.setattr(release.shutil, "which", lambda name: f"/usr/bin/{name}")
    return calls


def members(path):
    with tarfile.open(path) as tar:
        return tar.getmembers()


def test_pack(run_dir, tmp_path):
    out = release.pack(run_dir, tmp_path / "a")
    assert out == tmp_path / "a" / f"{TAG}.tar.gz"
    files = [m.name for m in members(out) if m.isfile()]
    assert files == sorted(f"{RUN}/{name}" for name in SHIPPED)
    assert {m.name for m in members(out) if m.isdir()} == {RUN, f"{RUN}/predictions"} | {
        f"{RUN}/{unit}__{MODEL}" for unit in ["commands", "windows"]
    }
    assert all(m.mtime == 0 and m.uid == m.gid == 0 and m.uname == m.gname == "" for m in members(out))
    digest = release.sha256(out)
    assert (tmp_path / "a" / f"{TAG}.sha256").read_text() == f"{digest}  {TAG}.tar.gz\n"
    notes = (tmp_path / "a" / f"{TAG}.notes.md").read_text()
    assert digest in notes and "abc1234" in notes and "| windows | tfidf | eval_only | 4 | 6 | 0.9000 |" in notes
    assert "| unit | model | subset | n_human | n_ai | auroc |" in notes
    assert "length" not in notes and "training_args" not in notes

    for path in run_dir.rglob("*"):
        os.utime(path, (1, 1))
    assert release.sha256(release.pack(run_dir, tmp_path / "b")) == digest


def test_pack_requires_models(run_dir, tmp_path):
    (run_dir / f"windows__{MODEL}" / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        release.pack(run_dir, tmp_path)


def test_verify(run_dir, tmp_path):
    out = release.pack(run_dir, tmp_path)
    release.verify(out, release.sha256(out))
    with pytest.raises(ValueError, match="SHA256"):
        release.verify(out, "0" * 64)


def test_extract(run_dir, tmp_path):
    run = release.extract(release.pack(run_dir, tmp_path), tmp_path / "unpacked")
    assert run == tmp_path / "unpacked" / RUN
    assert sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()) == sorted(SHIPPED)
    assert release.complete(run)
    assert [p.name for p in (tmp_path / "unpacked").iterdir()] == [RUN]  # no temporary dir left
    with pytest.raises(FileExistsError):
        release.extract(tmp_path / f"{TAG}.tar.gz", tmp_path / "unpacked")


def tarball(path, names):
    with tarfile.open(path, "w:gz") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    return path


@pytest.mark.parametrize("names", [["../evil"], ["/tmp/evil"], [f"{RUN}/../../evil"], [f"{RUN}/a", "other/b"]], ids=str)
def test_extract_rejects_escapes(tmp_path, names):
    path = tarball(tmp_path / "bad.tar.gz", names)
    with pytest.raises((ValueError, tarfile.FilterError)):
        release.extract(path, tmp_path / "dest" / "runs")
    assert not (tmp_path / "evil").exists() and not (tmp_path / "dest" / "evil").exists()


def test_download(no_gh, tmp_path):
    assert release.download(TAG, tmp_path) == tmp_path / f"{TAG}.tar.gz"
    assert no_gh == [
        ["gh", "release", "download", TAG, "-R", release.REPO, "-p", f"{TAG}.tar.gz", "-D", str(tmp_path), "--clobber"]
    ]


def test_gh_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(release.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="gh auth login"):
        release.download(TAG, tmp_path)
    monkeypatch.setattr(release.shutil, "which", lambda name: "/usr/bin/gh")
    failed = subprocess.CompletedProcess([], 1, stderr="To get started with GitHub CLI, please run:  gh auth login")
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: failed)
    with pytest.raises(RuntimeError, match=f"access to the private repo {release.REPO}"):
        release.download(TAG, tmp_path)


def test_publish(no_gh, run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path)
    with pytest.raises(ValueError, match="pin"):
        release.publish(TAG)
    out = release.pack(run_dir, tmp_path)
    monkeypatch.setitem(release.RELEASES, TAG, release.sha256(out))
    no_gh.clear()
    release.publish(TAG)
    assert no_gh[-1] == [
        "gh",
        "release",
        "create",
        TAG,
        str(out),
        "--repo",
        release.REPO,
        "--title",
        f"Authorship models {RUN}",
        "--notes-file",
        str(tmp_path / f"{TAG}.notes.md"),
        "--target",
        "0123456789abcdef",
    ]


def test_publish_needs_committed_pin(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(release.RELEASES, TAG, release.sha256(release.pack(run_dir, tmp_path)))
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=" M src/rogue_authorship/release.py\n", stderr="")

    monkeypatch.setattr(release.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="commit and push the pin"):
        release.publish(TAG)
    assert calls == [["git", "status", "--porcelain", "--", "src/rogue_authorship/release.py"]]


def test_ensure_run_existing(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "download", lambda *args: pytest.fail("downloaded"))
    assert release.ensure_run(run_dir) == run_dir
    assert release.ensure_run(str(run_dir)) == run_dir
    monkeypatch.setattr(release, "RUNS_DIR", run_dir.parent)
    monkeypatch.setitem(release.RELEASES, TAG, "0" * 64)
    assert release.ensure_run(TAG) == run_dir  # already extracted and complete
    with pytest.raises(ValueError, match="pinned release"):
        release.ensure_run("authorship-19700101-000000")
    (run_dir / "results.csv").unlink()
    with pytest.raises(FileNotFoundError, match="not a complete run dir, missing: results.csv"):
        release.ensure_run(run_dir)


def test_ensure_run_downloads(run_dir, tmp_path, monkeypatch):
    out = release.pack(run_dir, tmp_path / "published")
    monkeypatch.setattr(release, "RUNS_DIR", tmp_path / "runs" / "authorship")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "runs" / "releases")
    monkeypatch.setitem(release.RELEASES, TAG, release.sha256(out))
    downloads = []

    def download(tag):
        downloads.append(tag)
        release.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return out.rename(release.CACHE_DIR / out.name)

    monkeypatch.setattr(release, "download", download)
    run = release.ensure_run(TAG)
    assert run == tmp_path / "runs" / "authorship" / RUN and release.complete(run)
    assert downloads == [TAG]
    assert release.ensure_run(TAG) == run and downloads == [TAG]


def test_ensure_run_concurrent(run_dir, tmp_path, monkeypatch):
    out = release.pack(run_dir, tmp_path / "published")
    monkeypatch.setattr(release, "RUNS_DIR", tmp_path / "runs" / "authorship")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "runs" / "releases")
    monkeypatch.setitem(release.RELEASES, TAG, release.sha256(out))
    downloads = []
    start = threading.Barrier(4)

    def download(tag):
        downloads.append(tag)
        time.sleep(0.2)  # widen the window in which an unlocked second pull would start its own
        return Path(shutil.copy(out, release.CACHE_DIR / out.name))

    def pull():
        start.wait()
        return release.ensure_run(TAG)

    monkeypatch.setattr(release, "download", download)
    with ThreadPoolExecutor(4) as pool:
        runs = [f.result() for f in [pool.submit(pull) for _ in range(4)]]
    assert runs == [tmp_path / "runs" / "authorship" / RUN] * 4 and release.complete(runs[0])
    assert downloads == [TAG]
    assert [p.name for p in release.RUNS_DIR.iterdir()] == [RUN]  # no temporary dir left


def test_ensure_run_bad_download(run_dir, tmp_path, monkeypatch):
    out = release.pack(run_dir, tmp_path / "published")
    monkeypatch.setattr(release, "RUNS_DIR", tmp_path / "runs" / "authorship")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "published")
    monkeypatch.setitem(release.RELEASES, TAG, "0" * 64)
    monkeypatch.setattr(release, "download", lambda tag: out)
    with pytest.raises(ValueError, match="not the pinned 0{64}: the asset was corrupted or tampered with"):
        release.ensure_run(TAG)
    assert not (tmp_path / "runs" / "authorship" / RUN).exists()
