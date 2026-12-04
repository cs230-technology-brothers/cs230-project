"""Share trained runs as GitHub release assets: one deterministic tarball per run, pinned by its SHA256.

A release `authorship-<run>` has the asset `authorship-<run>.tar.gz`, which unpacks to `runs/authorship/<run>/`
with only the files needed to use and evaluate the models (see bundle()). Downloads are cached in `runs/releases/`.
The runs root (`runs/`, config.RUNS_ROOT, shared with training) can be moved with the environment variable
`ROGUE_RUNS_DIR`.

Unpacking writes `MANIFEST.sha256` (the SHA256 of every file, read from the verified tarball) into the run dir, and
`ensure_run(tag, verify=True)` / verify_run() check the run dir against it before anything is loaded. A manifest
inside the dir proves nothing against someone who can write the dir, so a server uses
verify_run_against_release(): the tarball against its pin, then the dir against the tarball's own digests.
"""

import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

import pandas as pd

from rogue_authorship import MODEL, UNITS, read_thresholds
from rogue_authorship.config import RUNS_ROOT
from rogue_authorship.models.base import HF_FILES


class Release(TypedDict):
    sha256: str
    scrubber_version: str | None


REPO = "cs230-technology-brothers/cs230-project"
RELEASES: dict[str, Release] = {
    "authorship-20261024-131347": {
        "sha256": "a8f317a01dc2ea0b40603e6b0c72e13063a3caffdc944afcabe0b4280a1df292",
        # rogue_data.scrub.SCRUBBER_VERSION (a constant; tests/test_scrub.py pins the rules it stands for). This
        # release's config.json predates the key, and its tables were scrubbed at its tag (3ce165e, scrub.py sha256
        # 84d4bd8a), before 9d81edb changed the rules without a difference on the training texts: the record holds by
        # that equivalence, not because this scrubber wrote them
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    # the previous default: main's sources (Kris's data), scrubbed training text, MAX_AI_TRAJECTORIES = 20k
    "authorship-20261114-153013": {
        "sha256": "e2ad8f40a0e955b475d14a2b8c590b6de18d81ee0b5398267caac8bec3124dd7",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    # the default: configs/authorship/distilbert.toml after #68 dropped datasets (trained at 4e80ccf)
    "authorship-20261127-135749": {
        "sha256": "654ad6a4538024e4b3b911d9c879a48ba01d0b08e7b2e6cd51a22bbc0dceced3",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    # char_cnn experiments on the default release's views (docs/model.md, docs/releases.md); research releases, not
    # served by default. The base CNN of configs/authorship/char_cnn.toml, seeds 0 to 2:
    "authorship-char_cnn-20261128-s0": {
        "sha256": "36fe273484dc57783641c3bf086b88ae01ab2384ea7578a774fae2e92d0334ed",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-char_cnn-20261128-s1": {
        "sha256": "81f0578ce7513fa130f7d2fcc5524ac8e9294ef35f7db2022ddf061446f9b132",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-char_cnn-20261128-s2": {
        "sha256": "a407e0fc607af3f4a3e4ed328651bcb36e26af81d23b2c336f2aa1c5b89c8504",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    # its slim and GRU/LSTM variants (configs/authorship/cnn_rnn/<file>.toml, run cnn_rnn-<file>-s<seed>)
    "authorship-cnn_rnn-slim-s0": {
        "sha256": "6f5e98c918c25f87b0b6cc08f406a5e2918298772e16d9cce8dfc5261356f81a",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim-s1": {
        "sha256": "ec300304818c58ef7f79e4b0f227378f89eca45bfdc1acc6a44f4ed91f5c9724",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim-s2": {
        "sha256": "a884a3376ac4a883cffcc65f3039deb6c4d7d2c86429347ad7c3a494374da57e",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim_gru-s0": {
        "sha256": "32c854fdb1948cc599657d3b6fa64176e6386fa2a36beceade4057b5536f98dc",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim_gru-s1": {
        "sha256": "814c7dbdf198ab79a4c07cc2e67042fcea2a01868c3bc4828bdd2dc988b1a08d",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim_gru-s2": {
        "sha256": "18372c2f820ef909700fbdb00113b1661672b899343185c66f277ac810ef031a",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-slim_lstm-s0": {
        "sha256": "3b3751a95892ecf6d7087abcd014f9d083dbc6f85e4f7a6582b8af5b3c58a42c",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-base_gru-s0": {
        "sha256": "3cbf3ae9dad334955098fec1109828adb8a4c61d34ebd59678804777eb519d87",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
    "authorship-cnn_rnn-base_lstm-s0": {
        "sha256": "79976b23600f2431d1bec7479cdfb61715babcbeed31733a79f5b961f20260fc",
        "scrubber_version": "scrub-1d306be4c3ac",
    },
}
DEFAULT_RELEASE = "authorship-char_cnn-20261128-s0"
ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = RUNS_ROOT / "authorship"
CACHE_DIR = RUNS_ROOT / "releases"
MANIFEST = "MANIFEST.sha256"
SERVING_SKIP = re.compile(r"tfidf_[^/]+\.joblib")  # pickles a server never loads (Predictor(serving=True))
MAX_ASSET_BYTES = 2 << 30
API = "https://api.github.com"
TIMEOUT = 60
MODEL_FILES = HF_FILES
REQUIRED = ["config.json", "results.csv", *(f"{unit}__{MODEL}/{name}" for unit in UNITS for name in MODEL_FILES)]
SUBSETS = ["test", "test_matched", "eval_only"]
COUNTS = ["n_human", "n_ai"]
METRICS = ["auroc", "ap", "macro_f1", "tpr@fpr", "fpr@fpr"]


def tag_of(run_dir: Path) -> str:
    return f"authorship-{Path(run_dir).name}"


def run_name(tag: str) -> str:
    return tag.removeprefix("authorship-")


def served(run_dir: Path) -> dict[str, str]:
    """unit -> name of the model Predictor serves: config.json's SERVE_NAMES, MODEL for runs without it."""
    path = Path(run_dir) / "config.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    return config.get("SERVE_NAMES") or dict.fromkeys(UNITS, MODEL)


def required(run_dir: Path) -> list[str]:
    """The files Predictor needs: config, results and the served models' files (config.json's SERVE_FILES, written
    by the pipeline), or REQUIRED (MODEL's files) for runs without it, such as every release so far."""
    path = Path(run_dir) / "config.json"
    files = json.loads(path.read_text()).get("SERVE_FILES") if path.is_file() else None
    return REQUIRED if files is None else ["config.json", "results.csv", *files]


def bundle(run_dir: Path) -> list[str]:
    """The allow-list: paths, relative to run_dir, of the files that go in a release.

    The run config, results.csv, saved predictions, TF-IDF pipelines and the served models' files (required(): both
    fine-tuned models without their training_args.bin). Not the unit tables (they hold text from sources we may not
    redistribute), checkpoints, logs, the pretraining corpus or the notebook copy.
    """
    run_dir = Path(run_dir)
    need = required(run_dir)
    missing = [name for name in need if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir} is not a complete run, missing: {', '.join(missing)}")
    if views := [name for name in need if name.endswith(".parquet") and not name.startswith("predictions/")]:
        raise ValueError(f"{run_dir}: a release never holds training views, but SERVE_FILES lists {views}")
    files = [*need, *(path.name for path in run_dir.glob("tfidf_*.joblib"))]
    files += [f"predictions/{path.name}" for path in (run_dir / "predictions").glob("*.parquet")]
    return sorted(set(files))


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    """Raise ValueError unless the file's SHA256 is `expected`."""
    actual = sha256(path)
    if actual != expected:
        raise ValueError(
            f"{path} has SHA256 {actual}, not the pinned {expected}: the asset was corrupted or tampered with, "
            "or the pin in RELEASES (rogue_authorship/release.py) is wrong"
        )


def pinned(tag: str) -> Release:
    """The RELEASES record of `tag`; ValueError if it is not pinned."""
    if tag not in RELEASES:
        raise ValueError(f"{tag} is not a pinned release ({', '.join(RELEASES)})")
    return RELEASES[tag]


class IntegrityError(ValueError):
    """A run dir does not match its MANIFEST.sha256 (or has none)."""


_MANIFEST_LINE = re.compile(r"([0-9a-f]{64})  (\S.*)")


def _safe_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and path.as_posix() == name and name != MANIFEST


def tar_digests(path: Path, serving: bool = False) -> dict[str, str]:
    """SHA256 of every regular file in a release tarball, keyed by its path below the top-level dir.

    Anything other than regular files and dirs (links, devices) raises IntegrityError. With `serving`, the files a
    server does not load (SERVING_SKIP) are left out.
    """
    digests = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            name = PurePosixPath(*PurePosixPath(member.name).parts[1:]).as_posix()
            if not member.isreg() or not _safe_name(name):
                raise IntegrityError(f"{path} has a member that is not a plain file: {member.name}")
            if serving and SERVING_SKIP.fullmatch(name):
                continue
            f = tar.extractfile(member)
            assert f is not None  # a regular member always has data
            h = hashlib.sha256()
            while chunk := f.read(1 << 20):
                h.update(chunk)
            digests[name] = h.hexdigest()
    return digests


def _write_manifest(run_dir: Path, digests: dict[str, str]) -> None:
    (Path(run_dir) / MANIFEST).write_text("".join(f"{digests[name]}  {name}\n" for name in sorted(digests)))


def read_manifest(run_dir: Path) -> dict[str, str]:
    """The {relative path: SHA256} of run_dir's MANIFEST.sha256; IntegrityError if it is missing or malformed."""
    path = Path(run_dir) / MANIFEST
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        raise IntegrityError(
            f"{run_dir} has no {MANIFEST}: pull the release again, or run `just models-manifest <tag>` to check an "
            "already-unpacked release against its pinned tarball and write one"
        ) from None
    if not stat.S_ISREG(mode):
        raise IntegrityError(f"{path} is not a regular file")
    digests: dict[str, str] = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        match = _MANIFEST_LINE.fullmatch(line)
        if not match or not _safe_name(match[2]) or match[2] in digests:
            raise IntegrityError(f"{path}:{number} is not a valid manifest line")
        digests[match[2]] = match[1]
    return digests


def _check(run_dir: Path, expected: dict[str, str]) -> None:
    """Raise IntegrityError unless run_dir holds exactly the files of `expected`, as regular files with those SHA256."""
    run_dir = Path(run_dir)
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise IntegrityError(f"{run_dir} is not a directory")
    problems, found = [], set()
    for parent, dirs, files in os.walk(run_dir):
        for entry in [*dirs, *files]:
            path = Path(parent, entry)
            name = path.relative_to(run_dir).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                problems.append(f"symlink {name}")
            elif stat.S_ISREG(mode):
                if name != MANIFEST:
                    found.add(name)
            elif not stat.S_ISDIR(mode):
                problems.append(f"not a regular file: {name}")
    problems += [f"missing {name}" for name in sorted(expected.keys() - found)]
    problems += [f"not in the manifest: {name}" for name in required(run_dir) if name not in expected]
    problems += [f"SHA256 mismatch {n}" for n in sorted(expected.keys() & found) if sha256(run_dir / n) != expected[n]]
    problems += [f"extra file {name}" for name in sorted(found - expected.keys())]
    if problems:
        shown = "; ".join(problems[:10]) + (f"; and {len(problems) - 10} more" if len(problems) > 10 else "")
        raise IntegrityError(f"{run_dir} does not match its release: {shown}")


def verify_run(run_dir: Path) -> None:
    """Check every file of run_dir against its MANIFEST.sha256; IntegrityError on a missing manifest, a missing,
    extra, symlinked or non-regular file, or a SHA256 mismatch. Also requires the files Predictor needs."""
    _check(run_dir, read_manifest(run_dir))


def verify_run_against_release(run_dir: Path, tag: str, serving: bool = True) -> None:
    """Check run_dir against the pinned release `tag` itself, not against a manifest stored beside the files.

    The cached tarball must have the pinned SHA256; run_dir must then hold exactly the tarball's files (without the
    ones a server skips when `serving`) as regular files with the tarball's digests. IntegrityError on any
    difference, ValueError if the tarball does not match the pin, FileNotFoundError if it is not cached.
    """
    tarball = CACHE_DIR / f"{tag}.tar.gz"
    verify(tarball, pinned(tag)["sha256"])
    _check(run_dir, tar_digests(tarball, serving))


def write_manifest(tag: str) -> Path:
    """Write MANIFEST.sha256 for an already-unpacked release (RUNS_DIR/<run>/) from its tarball in CACHE_DIR.

    The tarball is verified against its pin first, and the run dir must match it file for file (no extra files), so
    the manifest is as good as one written by a fresh pull. Returns the run dir.
    """
    run_dir, tarball = RUNS_DIR / run_name(tag), CACHE_DIR / f"{tag}.tar.gz"
    verify(tarball, pinned(tag)["sha256"])
    digests = tar_digests(tarball)
    _check(run_dir, digests)
    _write_manifest(run_dir, digests)
    return run_dir


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _notes(run_dir: Path, tag: str, digest: str, files: list[str]) -> str:
    config = json.loads((run_dir / "config.json").read_text())
    results = pd.read_csv(run_dir / "results.csv")
    names = served(run_dir)
    headline = results[results["model"].isin([*names.values(), "tfidf"]) & results["subset"].isin(SUBSETS)]
    metrics = [
        [
            row["unit"],
            row["model"],
            row["subset"],
            *(f"{row[c]:,}" for c in COUNTS),
            *(f"{row[m]:.4f}" for m in METRICS),
        ]
        for _, row in headline.sort_values(["unit", "model", "subset"]).iterrows()
    ]
    thresholds = [
        [unit, model, f"{t['alert']:.6f}", f"{t['balanced']:.6f}"]
        for (unit, model), t in sorted(read_thresholds(run_dir).items())
        if model in [names[unit], "tfidf"]
    ]
    contents = [[f"`{name}`", f"{(run_dir / name).stat().st_size / 1e6:.1f}"] for name in files]
    packed = _git("describe", "--always", "--dirty")
    asset = f"Asset `{tag}.tar.gz`, SHA256 `{digest}`. It unpacks to `runs/authorship/{run_dir.name}/`;"
    commits = f"Trained at commit `{config.get('git', 'unknown')}`" + (f", packed at `{packed}`" if packed else "")
    return "\n".join(
        [
            f"Authorship models (label 0 = human, 1 = AI) of run `{run_dir.name}`, `{names['commands']}` and TF-IDF.",
            "",
            f"{asset} `just models-pull {tag}` downloads, verifies and unpacks it.",
            "",
            f"{commits}. Seed {config.get('SEED')}.",
            "",
            "## Metrics",
            "",
            "Alert threshold: at most 1% of dev's human rows flagged; `tpr@fpr` and `fpr@fpr` are measured at it.",
            "",
            *_table(["unit", "model", "subset", *COUNTS, *METRICS], metrics),
            "",
            "## Thresholds (P(AI) >=)",
            "",
            *_table(["unit", "model", "alert", "balanced"], thresholds),
            "",
            "## Contents",
            "",
            *_table(["file", "MB"], contents),
            "",
        ]
    )


def run_path(run: str | Path) -> Path:
    """A run dir from a path, or from a bare run name under RUNS_DIR (as `--run` accepts), made absolute (symlinks
    are kept)."""
    path = Path(run)
    if path.parent == Path(".") and not path.exists() and (RUNS_DIR / path).is_dir():
        path = RUNS_DIR / path
    return Path(os.path.abspath(path))  # not resolve(): a symlinked run dir keeps its own name


def pack(run_dir: Path | str, out_dir: Path | None = None) -> Path:
    """Pack run_dir's bundle() into `<out_dir>/<tag>.tar.gz`, with `<tag>.sha256` and `<tag>.notes.md` beside it.

    Deterministic: sorted members, fixed modes, mtime 0, uid/gid 0, no owner names, gzip mtime 0 and no name.
    run_dir may be a bare run name (run_path()).
    """
    run_dir = run_path(run_dir)
    out_dir = Path(out_dir or CACHE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag, files = tag_of(run_dir), bundle(run_dir)
    dirs = {PurePosixPath(run_dir.name, name).parent for name in files}
    members = sorted([*(str(d) for d in dirs | {PurePosixPath(run_dir.name)}), *(f"{run_dir.name}/{n}" for n in files)])
    out = out_dir / f"{tag}.tar.gz"
    partial = out.with_name(out.name + ".partial")
    try:
        with (
            open(partial, "wb") as raw,
            gzip.GzipFile("", "wb", compresslevel=6, fileobj=raw, mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            for member in members:
                path = run_dir.parent / member
                info = tarfile.TarInfo(member)
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                if path.is_dir():
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    tar.addfile(info)
                else:
                    info.size, info.mode = path.stat().st_size, 0o644
                    with open(path, "rb") as f:
                        tar.addfile(info, f)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(out)
    digest = sha256(out)
    (out_dir / f"{tag}.sha256").write_text(f"{digest}  {out.name}\n")
    (out_dir / f"{tag}.notes.md").write_text(_notes(run_dir, tag, digest, files))
    return out


def extract(path: Path, dest_root: Path | None = None, serving: bool = False) -> Path:
    """Unpack a release tarball into dest_root (default runs/authorship/) and return the run dir.

    Members must share one top-level dir, which must not exist yet. Extraction uses tarfile's "data" filter (no
    absolute paths, `..` or links leaving the destination) into a temporary dir, then writes MANIFEST.sha256 from the
    tarball and renames the dir into place. Verify the tarball first: the manifest is only as good as the tarball.
    With `serving`, the files a server does not load (SERVING_SKIP) are neither unpacked nor in the manifest.
    """
    dest_root = Path(dest_root or RUNS_DIR)
    digests = tar_digests(path, serving)
    with tarfile.open(path, "r:gz") as tar:
        tops = {PurePosixPath(name).parts[0] for name in tar.getnames()}
        if len(tops) != 1 or tops & {"/", ".", ".."}:
            raise ValueError(f"{path} must hold exactly one top-level dir, not {sorted(tops)}")
        target = dest_root / tops.pop()
        if target.exists():
            raise FileExistsError(f"{target} exists; move it away to unpack {path} there")
        dest_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest_root, prefix=".extract-") as tmp:
            members = [
                m
                for m in tar.getmembers()
                if m.isdir() or PurePosixPath(*PurePosixPath(m.name).parts[1:]).as_posix() in digests
            ]
            tar.extractall(tmp, members=members, filter="data")
            _write_manifest(Path(tmp) / target.name, digests)
            (Path(tmp) / target.name).rename(target)
    return target


def _gh(*args: str) -> None:
    if shutil.which("gh") is None:
        raise RuntimeError("the GitHub CLI `gh` is not installed: see https://cli.github.com, then run `gh auth login`")
    result = subprocess.run(["gh", *args], stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"`gh {' '.join(args)}` failed:\n{result.stderr.strip()}\n"
            f"Is gh logged in with access to the private repo {REPO}? Run `gh auth login`."
        )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect on its own: urllib would resend the Authorization header to the asset's CDN host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_open = urllib.request.build_opener(_NoRedirect).open


def _request(url: str, token: str | None, accept: str) -> urllib.request.Request:
    headers = {"Accept": accept, "User-Agent": "rogue-authorship", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def download_https(
    tag: str, token: str, dest: Path | None = None, opener: Callable[..., Any] = _open, max_bytes: int = MAX_ASSET_BYTES
) -> Path:
    """Download the asset of release `tag` over HTTPS with the GitHub API (for hosts without `gh`) into dest.

    Release by tag, then its asset, fetched with `Authorization: Bearer <token>`; the redirect to the storage host is
    followed by hand without the token. The stream is capped at max_bytes and written to a partial file, which only
    becomes `<tag>.tar.gz` once its SHA256 is the pinned one. The token is never logged or put in an error.
    """
    dest = Path(dest or CACHE_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    asset, pin = f"{tag}.tar.gz", pinned(tag)["sha256"]
    out = dest / asset
    partial = out.with_name(out.name + ".partial")
    print(f"downloading {asset} from {REPO} into {dest}/ ...")
    try:
        with opener(
            _request(f"{API}/repos/{REPO}/releases/tags/{tag}", token, "application/vnd.github+json"), timeout=TIMEOUT
        ) as r:
            info = json.loads(r.read(1 << 20))
        urls = [a.get("url") for a in info.get("assets", []) if a.get("name") == asset]
        prefix = f"{API}/repos/{REPO}/releases/assets/"
        if len(urls) != 1 or not isinstance(urls[0], str) or not urls[0].startswith(prefix):
            raise RuntimeError(f"release {tag} of {REPO} has no single asset {asset}")
        try:
            response = opener(_request(urls[0], token, "application/octet-stream"), timeout=TIMEOUT)
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location") if exc.code in (301, 302, 303, 307, 308) else None
            if not location or not location.startswith("https://"):
                raise
            exc.close()
            response = opener(_request(location, None, "application/octet-stream"), timeout=TIMEOUT)
        digest, size = hashlib.sha256(), 0
        with response, open(partial, "wb") as f:
            if int(response.headers.get("Content-Length") or 0) > max_bytes:
                raise RuntimeError(f"{asset} is larger than the {max_bytes} byte cap")
            while chunk := response.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise RuntimeError(f"{asset} is larger than the {max_bytes} byte cap")
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != pin:
            raise ValueError(f"the downloaded {asset} has SHA256 {digest.hexdigest()}, not the pinned {pin}")
        partial.replace(out)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"GitHub answered {exc.code} {exc.reason} for release {tag} of {REPO}: is GH_TOKEN valid?"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach GitHub: {exc.reason}") from None
    finally:
        partial.unlink(missing_ok=True)
    return out


def download(tag: str, dest: Path | None = None) -> Path:
    """Download the asset of release `tag` into dest (default runs/releases/) and return its path.

    With GH_TOKEN in the environment it fetches over HTTPS (download_https), which needs no `gh`; otherwise it runs
    `gh release download`. The caller verifies the file against its pin (download_https already did).
    """
    dest = Path(dest or CACHE_DIR)
    token = os.environ.get("GH_TOKEN")
    if token:
        return download_https(tag, token, dest)
    if shutil.which("gh") is None:
        raise RuntimeError(
            "the release is not cached: set GH_TOKEN (a token that can read the repo), "
            "or install the GitHub CLI `gh` and run `gh auth login`"
        )
    dest.mkdir(parents=True, exist_ok=True)
    asset = f"{tag}.tar.gz"
    print(f"downloading {asset} from {REPO} into {dest}/ ...")
    _gh("release", "download", tag, "-R", REPO, "-p", asset, "-D", str(dest), "--clobber")
    return dest / asset


def complete(run_dir: Path) -> bool:
    """Whether run_dir has every file Predictor needs."""
    return all((Path(run_dir) / name).is_file() for name in required(run_dir))


_verify_file = verify  # ensure_run's `verify` argument shadows the function


def ensure_run(tag_or_path: str | Path | None = None, verify: bool = False) -> Path:
    """A run dir to load: an existing path as is (it must be complete()), or a release tag (default DEFAULT_RELEASE).

    For a tag, runs/authorship/<run>/ if it is already there and complete; otherwise the release is downloaded
    (unless runs/releases/ has it), verified against its pinned SHA256 in RELEASES and unpacked with a manifest.
    Concurrent pulls of one tag wait on the lock file runs/releases/<tag>.lock, so only the first downloads and
    unpacks. With verify=True the run dir is also checked against its MANIFEST.sha256 (verify_run()) before it is
    returned. The CLI and notebooks do not set it; a server should check with verify_run_against_release() instead,
    since a manifest inside the dir proves nothing against someone who can write the dir.
    """
    spec = tag_or_path or DEFAULT_RELEASE
    if Path(spec).exists():
        run_dir = Path(spec)
        missing = [name for name in required(run_dir) if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{spec} is not a complete run dir, missing: {', '.join(missing)}")
    else:
        tag = str(spec)
        if tag not in RELEASES:
            raise ValueError(f"{tag} is neither an existing path nor a pinned release ({', '.join(RELEASES)})")
        run_dir = RUNS_DIR / run_name(tag)
        if not complete(run_dir):
            run_dir = _pull(tag, run_dir)
    if verify:
        verify_run(run_dir)
    return run_dir


def _pull(tag: str, run_dir: Path) -> Path:
    """Download, verify and unpack release `tag` into run_dir, holding runs/releases/<tag>.lock meanwhile."""
    digest = RELEASES[tag]["sha256"]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / f"{tag}.lock", "w") as lock:
        try:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes, also if the process dies
        except ImportError:
            pass  # native Windows has no fcntl: no lock, so concurrent pulls of one tag may race
        if complete(run_dir):
            return run_dir
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} exists but is incomplete; move it away to unpack release {tag}")
        tarball = CACHE_DIR / f"{tag}.tar.gz"
        if not tarball.exists() or sha256(tarball) != digest:
            tarball = download(tag)
        _verify_file(tarball, digest)
        return extract(tarball, RUNS_DIR)


def publish(tag: str) -> None:
    """Create GitHub release `tag` from runs/releases/<tag>.tar.gz and its notes, at the current commit.

    Pin the asset's SHA256 in RELEASES and push that commit first: the release points at it, and ensure_run()
    verifies downloads against it.
    """
    if tag not in RELEASES:
        raise ValueError(f"pin the SHA256 of {tag} in RELEASES (rogue_authorship/release.py) first")
    pending = _git("status", "--porcelain", "--", "src/rogue_authorship/release.py")
    if pending:
        raise RuntimeError(f"commit and push the pin in src/rogue_authorship/release.py first (git status: {pending})")
    asset, notes = CACHE_DIR / f"{tag}.tar.gz", CACHE_DIR / f"{tag}.notes.md"
    verify(asset, RELEASES[tag]["sha256"])
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        raise RuntimeError("cannot find the current git commit")
    if not _git("branch", "-r", "--contains", commit):
        # GitHub rejects a --target it doesn't have ("Release.target_commitish is invalid")
        raise RuntimeError(f"push the current commit {commit[:7]} first (e.g. git push -u origin HEAD)")
    title = f"Authorship models {run_name(tag)}"
    _gh(
        "release",
        "create",
        tag,
        str(asset),
        "--repo",
        REPO,
        "--title",
        title,
        "--notes-file",
        str(notes),
        "--target",
        commit,
    )
