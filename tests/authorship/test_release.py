import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from rogue_authorship import MODEL, release
from rogue_data.scrub import SCRUBBER_VERSION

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


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    monkeypatch.delenv("GH_TOKEN", raising=False)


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


def pin(digest):
    return {"sha256": digest, "scrubber_version": "test-scrubber"}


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


def test_pack_takes_a_run_name_or_dot(run_dir, tmp_path, monkeypatch):
    digest = release.sha256(release.pack(run_dir, tmp_path / "path"))
    monkeypatch.setattr(release, "RUNS_DIR", run_dir.parent)
    monkeypatch.chdir(tmp_path)
    assert release.sha256(release.pack(RUN, tmp_path / "name")) == digest
    monkeypatch.chdir(run_dir)
    assert release.sha256(release.pack(".", tmp_path / "dot")) == digest
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bigdisk").mkdir()
    run_dir.rename(tmp_path / "bigdisk" / "run_abc")  # a run dir linked to another disk keeps its own name
    run_dir.symlink_to(tmp_path / "bigdisk" / "run_abc")
    assert release.sha256(release.pack(RUN, tmp_path / "link")) == digest
    assert (tmp_path / "link" / f"{TAG}.tar.gz").exists()


def test_a_failed_pack_leaves_no_partial_file(run_dir, tmp_path, monkeypatch):
    def fail(name):
        raise OSError("disk full")

    monkeypatch.setattr(release.tarfile, "TarInfo", fail)
    with pytest.raises(OSError, match="disk full"):
        release.pack(run_dir, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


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
    files = sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file())
    assert files == sorted([*SHIPPED, release.MANIFEST])
    assert release.complete(run)
    release.verify_run(run)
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
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(out)))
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
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(release.pack(run_dir, tmp_path))))
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=" M src/rogue_authorship/release.py\n", stderr="")

    monkeypatch.setattr(release.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="commit and push the pin"):
        release.publish(TAG)
    assert calls == [["git", "status", "--porcelain", "--", "src/rogue_authorship/release.py"]]


def test_publish_needs_pushed_commit(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(release.pack(run_dir, tmp_path))))
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        stdout = "0123456789abcdef\n" if cmd[1] == "rev-parse" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(release.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="push the current commit 0123456"):
        release.publish(TAG)
    assert not any(cmd[0] == "gh" for cmd in calls)


def test_ensure_run_existing(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(release, "download", lambda *args: pytest.fail("downloaded"))
    assert release.ensure_run(run_dir) == run_dir
    assert release.ensure_run(str(run_dir)) == run_dir
    monkeypatch.setattr(release, "RUNS_DIR", run_dir.parent)
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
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
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(out)))
    downloads = []

    def download(tag):
        downloads.append(tag)
        release.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return out.rename(release.CACHE_DIR / out.name)

    monkeypatch.setattr(release, "download", download)
    run = release.ensure_run(TAG, verify=True)
    assert run == tmp_path / "runs" / "authorship" / RUN and release.complete(run)
    assert downloads == [TAG]
    assert release.ensure_run(TAG, verify=True) == run and downloads == [TAG]


def test_ensure_run_concurrent(run_dir, tmp_path, monkeypatch):
    out = release.pack(run_dir, tmp_path / "published")
    monkeypatch.setattr(release, "RUNS_DIR", tmp_path / "runs" / "authorship")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "runs" / "releases")
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(out)))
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
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    monkeypatch.setattr(release, "download", lambda tag: out)
    with pytest.raises(ValueError, match="not the pinned 0{64}: the asset was corrupted or tampered with"):
        release.ensure_run(TAG)
    assert not (tmp_path / "runs" / "authorship" / RUN).exists()


def test_releases_are_records():
    for tag, record in release.RELEASES.items():
        assert tag.startswith("authorship-") and set(record) == {"sha256", "scrubber_version"}
        assert len(record["sha256"]) == 64 and int(record["sha256"], 16) >= 0
    assert release.DEFAULT_RELEASE in release.RELEASES
    with pytest.raises(ValueError, match="not a pinned release"):
        release.pinned("authorship-19700101-000000")


@pytest.mark.parametrize("tag", list(release.RELEASES))
def test_releases_were_scrubbed_by_this_scrubber(tag):
    """A pinned release's scrubber is the one in this tree: its training text is what serving's scrub produces."""
    assert release.RELEASES[tag]["scrubber_version"] == SCRUBBER_VERSION
    packed = Path(__file__).parent / "data" / f"{tag}.config.json"  # the release's config.json as packed, if kept here
    if packed.exists():  # the record must be what the run wrote, not only what was typed into RELEASES
        assert json.loads(packed.read_text())["SCRUBBER_VERSION"] == release.RELEASES[tag]["scrubber_version"]


def test_runs_dir_from_env(tmp_path):
    """ROGUE_RUNS_DIR moves the runs root of releases, training and the replication alike."""
    code = "from rogue_authorship import release; print(release.RUNS_DIR); print(release.CACHE_DIR)"
    code += "; from rogue_authorship import pipeline; print(pipeline.RUNS)"
    code += "; from rogue_authorship.replication import liu_buford; print(liu_buford.RUNS)"
    env = {**os.environ, "ROGUE_RUNS_DIR": str(tmp_path / "r")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.splitlines() == [
        str(tmp_path / "r" / name) for name in ["authorship", "releases", "authorship", "replication"]
    ]
    env.pop("ROGUE_RUNS_DIR")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.splitlines()[0] == str(release.ROOT / "runs" / "authorship")


@pytest.fixture
def released(run_dir, tmp_path, monkeypatch):
    """A release of run_dir, pinned, cached in CACHE_DIR and pulled into RUNS_DIR (with its manifest)."""
    monkeypatch.setattr(release, "RUNS_DIR", tmp_path / "pulled" / "authorship")
    monkeypatch.setattr(release, "CACHE_DIR", tmp_path / "pulled" / "releases")
    monkeypatch.setattr(release, "download", lambda *args: pytest.fail("downloaded"))
    out = release.pack(run_dir, release.CACHE_DIR)
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.sha256(out)))
    return release.ensure_run(TAG, verify=True)


def test_manifest_lists_every_file(released):
    manifest = release.read_manifest(released)
    assert sorted(manifest) == sorted(SHIPPED)
    assert all(release.sha256(released / name) == digest for name, digest in manifest.items())
    lines = (released / release.MANIFEST).read_text().splitlines()
    names = [line.split("  ", 1)[1] for line in lines]
    assert names == sorted(names) and f"{manifest['config.json']}  config.json" in lines


def _write(path, data=b"x"):
    path.write_bytes(data)


TAMPER = {
    "changed": (lambda run: _write(run / f"commands__{MODEL}" / "model.safetensors"), "SHA256 mismatch"),
    "missing": (lambda run: (run / "predictions" / "commands__tfidf.parquet").unlink(), "missing predictions/"),
    "extra": (lambda run: _write(run / f"commands__{MODEL}" / "pytorch_model.bin"), "extra file"),
    "symlink": (
        lambda run: (run / "results.csv").unlink() or (run / "results.csv").symlink_to(run / "config.json"),
        "symlink results.csv",
    ),
    "symlinked dir": (lambda run: (run / "more").symlink_to(run / "predictions"), "symlink more"),
    "fifo": (lambda run: os.mkfifo(run / "pipe"), "not a regular file: pipe"),
    "no manifest": (lambda run: (run / release.MANIFEST).unlink(), "no MANIFEST.sha256"),
    "bad manifest": (
        lambda run: (run / release.MANIFEST).write_text(f"{'0' * 64}  ../config.json\n"),
        "not a valid manifest line",
    ),
    "manifest without models": (
        lambda run: (run / release.MANIFEST).write_text(
            "".join(f"{release.sha256(p)}  {p.name}\n" for p in [run / "config.json", run / "results.csv"])
        ),
        "not in the manifest",
    ),
}


@pytest.mark.parametrize("change", TAMPER, ids=str)
def test_verify_rejects_tampering(released, change):
    tamper, message = TAMPER[change]
    tamper(released)
    with pytest.raises(release.IntegrityError, match=message):
        release.ensure_run(TAG, verify=True)
    with pytest.raises(release.IntegrityError, match=message):
        release.verify_run(released)


def test_ensure_run_without_verify_keeps_old_behavior(released):
    (released / release.MANIFEST).unlink()
    _write(released / "notes.txt")
    assert release.ensure_run(TAG) == released  # CLI and notebooks: no manifest needed
    with pytest.raises(release.IntegrityError, match="models-manifest"):
        release.ensure_run(TAG, verify=True)


def test_write_manifest_for_an_unpacked_release(released):
    written = (released / release.MANIFEST).read_text()
    (released / release.MANIFEST).unlink()
    assert release.write_manifest(TAG) == released
    assert (released / release.MANIFEST).read_text() == written
    release.verify_run(released)


@pytest.mark.parametrize("change", ["changed", "missing", "extra", "symlink"])
def test_write_manifest_refuses_a_different_dir(released, change):
    (released / release.MANIFEST).unlink()
    TAMPER[change][0](released)
    with pytest.raises(release.IntegrityError, match=TAMPER[change][1]):
        release.write_manifest(TAG)
    assert not (released / release.MANIFEST).exists()


def test_write_manifest_checks_the_pin(released, monkeypatch):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    with pytest.raises(ValueError, match="not the pinned"):
        release.write_manifest(TAG)


def test_tar_digests_rejects_links(tmp_path):
    path = tmp_path / "links.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(f"{RUN}/config.json")
        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(release.IntegrityError, match="not a plain file"):
        release.tar_digests(path)


def test_serving_extract_skips_the_pickles(run_dir, tmp_path):
    out = release.pack(run_dir, tmp_path)
    run = release.extract(out, tmp_path / "serving", serving=True)
    files = sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file())
    served = [name for name in SHIPPED if not name.startswith("tfidf_")]
    assert files == sorted([*served, release.MANIFEST]) and release.complete(run)
    release.verify_run(run)
    assert sorted(release.tar_digests(out, serving=True)) == sorted(served)
    assert "tfidf_commands.joblib" in release.tar_digests(out)


@pytest.fixture
def serving(released, tmp_path):
    """A serving dir of the pinned release, unpacked beside the pulled one."""
    return release.extract(release.CACHE_DIR / f"{TAG}.tar.gz", tmp_path / "serving", serving=True)


def test_verify_run_against_release(released, serving):
    release.verify_run_against_release(serving, TAG)
    release.verify_run_against_release(released, TAG, serving=False)
    with pytest.raises(release.IntegrityError, match="extra file tfidf_commands.joblib"):
        release.verify_run_against_release(released, TAG)  # a full dir is not a serving dir
    with pytest.raises(release.IntegrityError, match="missing tfidf_commands.joblib"):
        release.verify_run_against_release(serving, TAG, serving=False)


@pytest.mark.parametrize("change", ["changed", "missing", "extra", "symlink", "symlinked dir", "fifo"])
def test_verify_run_against_release_rejects_tampering(serving, change):
    TAMPER[change][0](serving)
    with pytest.raises(release.IntegrityError, match=TAMPER[change][1]):
        release.verify_run_against_release(serving, TAG)


def test_a_regenerated_manifest_does_not_hide_tampering(serving):
    _write(serving / f"commands__{MODEL}" / "model.safetensors", b"evil")
    with pytest.raises(release.IntegrityError, match="SHA256 mismatch"):
        release.verify_run(serving)
    manifest = release.read_manifest(serving)
    release._write_manifest(serving, {name: release.sha256(serving / name) for name in manifest})
    release.verify_run(serving)  # the in-dir manifest now agrees with the tampered file ...
    with pytest.raises(release.IntegrityError, match="SHA256 mismatch commands__.*/model.safetensors"):
        release.verify_run_against_release(serving, TAG)  # ... the pinned tarball does not


def test_verify_run_against_release_checks_the_tarball_pin(serving, monkeypatch):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    with pytest.raises(ValueError, match="not the pinned"):
        release.verify_run_against_release(serving, TAG)
    monkeypatch.setattr(release, "CACHE_DIR", serving.parent / "empty")
    with pytest.raises(FileNotFoundError):
        release.verify_run_against_release(serving, TAG)


def test_a_swapped_tarball_fails_the_pin_even_with_a_matching_dir(serving, run_dir, tmp_path):
    _write(run_dir / f"commands__{MODEL}" / "model.safetensors", b"evil")
    evil = release.pack(run_dir, tmp_path / "evil")
    evil.replace(release.CACHE_DIR / evil.name)
    with pytest.raises(ValueError, match="not the pinned"):
        release.verify_run_against_release(serving, TAG)


class Response(io.BytesIO):
    def __init__(self, body, **headers):
        super().__init__(body)
        self.headers = headers


class FakeGitHub:
    """An opener (like urlopen) for the release API, the asset and its storage host; records every request."""

    ASSET_URL = f"{release.API}/repos/{release.REPO}/releases/assets/7"
    STORAGE = "https://objects.example.com/signed?sig=abc"

    def __init__(self, body, assets=None, redirect=True, content_length=None):
        self.body, self.redirect, self.content_length = body, redirect, content_length
        self.assets = assets if assets is not None else [{"name": f"{TAG}.tar.gz", "url": self.ASSET_URL}]
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, dict(request.header_items())))
        if request.full_url == f"{release.API}/repos/{release.REPO}/releases/tags/{TAG}":
            return Response(json.dumps({"assets": self.assets}).encode())
        if request.full_url == self.ASSET_URL and self.redirect:
            raise urllib.error.HTTPError(request.full_url, 302, "Found", {"Location": self.STORAGE}, None)  # ty: ignore[invalid-argument-type]
        if request.full_url in (self.ASSET_URL, self.STORAGE):
            length = {} if self.content_length is None else {"Content-Length": str(self.content_length)}
            return Response(self.body, **length)
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)  # ty: ignore[invalid-argument-type]


def test_download_https(tmp_path, monkeypatch, capsys):
    body = b"tarball" * 100_000
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.hashlib.sha256(body).hexdigest()))
    opener = FakeGitHub(body)
    out = release.download_https(TAG, "s3cret", tmp_path, opener)
    assert out == tmp_path / f"{TAG}.tar.gz" and out.read_bytes() == body
    assert not list(tmp_path.glob("*.partial"))
    urls = [url for url, _ in opener.requests]
    assert urls == [f"{release.API}/repos/{release.REPO}/releases/tags/{TAG}", opener.ASSET_URL, opener.STORAGE]
    headers = [{k.lower(): v for k, v in h.items()} for _, h in opener.requests]
    assert [h.get("authorization") for h in headers] == ["Bearer s3cret", "Bearer s3cret", None]  # not sent to storage
    assert headers[1]["accept"] == "application/octet-stream"
    assert "s3cret" not in capsys.readouterr().out


def test_download_https_without_a_redirect(tmp_path, monkeypatch):
    monkeypatch.setitem(release.RELEASES, TAG, pin(release.hashlib.sha256(b"abc").hexdigest()))
    out = release.download_https(TAG, "t", tmp_path, FakeGitHub(b"abc", redirect=False))
    assert out.read_bytes() == b"abc"


def test_download_https_checks_the_pin_before_keeping_the_file(tmp_path, monkeypatch):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    with pytest.raises(ValueError, match="not the pinned 0{64}"):
        release.download_https(TAG, "t", tmp_path, FakeGitHub(b"abc"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content_length", [None, 1000])
def test_download_https_caps_the_size(tmp_path, monkeypatch, content_length):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    with pytest.raises(RuntimeError, match="larger than the 10 byte cap"):
        release.download_https(TAG, "t", tmp_path, FakeGitHub(b"x" * 1000, content_length=content_length), max_bytes=10)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "assets",
    [
        [],
        [{"name": "other.tar.gz", "url": FakeGitHub.ASSET_URL}],
        [{"name": f"{TAG}.tar.gz", "url": "https://evil.example/a"}],
    ],
    ids=["none", "other name", "foreign url"],
)
def test_download_https_needs_the_asset_of_the_repo(tmp_path, monkeypatch, assets):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))
    with pytest.raises(RuntimeError, match="no single asset"):
        release.download_https(TAG, "t", tmp_path, FakeGitHub(b"abc", assets=assets))


def test_download_https_errors_do_not_leak_the_token(tmp_path, monkeypatch):
    monkeypatch.setitem(release.RELEASES, TAG, pin("0" * 64))

    def denied(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)  # ty: ignore[invalid-argument-type]

    with pytest.raises(RuntimeError, match="answered 401 Unauthorized") as info:
        release.download_https(TAG, "s3cret", tmp_path, denied)
    assert "s3cret" not in str(info.value) and info.value.__cause__ is None

    def offline(request, timeout=None):
        raise urllib.error.URLError("name resolution failed")

    with pytest.raises(RuntimeError, match="cannot reach GitHub: name resolution failed"):
        release.download_https(TAG, "s3cret", tmp_path, offline)


def test_download_uses_https_with_a_token_and_gh_without(no_gh, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(release, "download_https", lambda tag, token, dest: calls.append((tag, token, dest)) or dest)
    monkeypatch.setenv("GH_TOKEN", "t")
    release.download(TAG, tmp_path)
    assert calls == [(TAG, "t", tmp_path)] and no_gh == []
    monkeypatch.setenv("GH_TOKEN", "")
    release.download(TAG, tmp_path)
    assert len(calls) == 1 and no_gh and no_gh[0][0] == "gh"


def test_download_without_gh_or_token(monkeypatch, tmp_path):
    monkeypatch.setattr(release.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="set GH_TOKEN"):
        release.download(TAG, tmp_path)
