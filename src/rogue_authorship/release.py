"""Share trained runs as GitHub release assets: one deterministic tarball per run, pinned by its SHA256.

A release `authorship-<run>` has the asset `authorship-<run>.tar.gz`, which unpacks to `runs/authorship/<run>/`
with only the files needed to use and evaluate the models (see bundle()). Downloads are cached in `runs/releases/`.
"""

import gzip
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import pandas as pd

from rogue_authorship import MODEL, UNITS, read_thresholds

REPO = "cs230-technology-brothers/cs230-project"
RELEASES = {"authorship-20261024-131347": "a8f317a01dc2ea0b40603e6b0c72e13063a3caffdc944afcabe0b4280a1df292"}
DEFAULT_RELEASE = "authorship-20261024-131347"
ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs" / "authorship"
CACHE_DIR = ROOT / "runs" / "releases"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
REQUIRED = ["config.json", "results.csv", *(f"{unit}__{MODEL}/{name}" for unit in UNITS for name in MODEL_FILES)]
SUBSETS = ["test", "test_matched", "eval_only"]
COUNTS = ["n_human", "n_ai"]
METRICS = ["auroc", "ap", "macro_f1", "tpr@fpr", "fpr@fpr"]


def tag_of(run_dir: Path) -> str:
    return f"authorship-{Path(run_dir).name}"


def run_name(tag: str) -> str:
    return tag.removeprefix("authorship-")


def bundle(run_dir: Path) -> list[str]:
    """The allow-list: paths, relative to run_dir, of the files that go in a release.

    The run config, results.csv, saved predictions, TF-IDF pipelines and both fine-tuned models without their
    training_args.bin. Not the unit tables (they hold text from sources we may not redistribute), checkpoints,
    logs, the pretraining corpus or the notebook copy.
    """
    run_dir = Path(run_dir)
    files = ["config.json", "results.csv"]
    files += [path.name for path in run_dir.glob("tfidf_*.joblib")]
    files += [f"predictions/{path.name}" for path in (run_dir / "predictions").glob("*.parquet")]
    files += [f"{unit}__{MODEL}/{name}" for unit in UNITS for name in MODEL_FILES]
    missing = [name for name in REQUIRED if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir} is not a complete run, missing: {', '.join(missing)}")
    return sorted(files)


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
    headline = results[results["model"].isin([MODEL, "tfidf"]) & results["subset"].isin(SUBSETS)]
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
        if model in [MODEL, "tfidf"]
    ]
    contents = [[f"`{name}`", f"{(run_dir / name).stat().st_size / 1e6:.1f}"] for name in files]
    packed = _git("describe", "--always", "--dirty")
    asset = f"Asset `{tag}.tar.gz`, SHA256 `{digest}`. It unpacks to `runs/authorship/{run_dir.name}/`;"
    commits = f"Trained at commit `{config.get('git', 'unknown')}`" + (f", packed at `{packed}`" if packed else "")
    return "\n".join(
        [
            f"Authorship models (label 0 = human, 1 = AI) of run `{run_dir.name}`, `{MODEL}` and TF-IDF.",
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


def pack(run_dir: Path, out_dir: Path | None = None) -> Path:
    """Pack run_dir's bundle() into `<out_dir>/<tag>.tar.gz`, with `<tag>.sha256` and `<tag>.notes.md` beside it.

    Deterministic: sorted members, fixed modes, mtime 0, uid/gid 0, no owner names, gzip mtime 0 and no name.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir or CACHE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag, files = tag_of(run_dir), bundle(run_dir)
    dirs = {PurePosixPath(run_dir.name, name).parent for name in files}
    members = sorted([*(str(d) for d in dirs | {PurePosixPath(run_dir.name)}), *(f"{run_dir.name}/{n}" for n in files)])
    out = out_dir / f"{tag}.tar.gz"
    partial = out.with_name(out.name + ".partial")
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
    partial.replace(out)
    digest = sha256(out)
    (out_dir / f"{tag}.sha256").write_text(f"{digest}  {out.name}\n")
    (out_dir / f"{tag}.notes.md").write_text(_notes(run_dir, tag, digest, files))
    return out


def extract(path: Path, dest_root: Path | None = None) -> Path:
    """Unpack a release tarball into dest_root (default runs/authorship/) and return the run dir.

    Members must share one top-level dir, which must not exist yet. Extraction uses tarfile's "data" filter (no
    absolute paths, `..` or links leaving the destination) into a temporary dir, then renames it into place.
    """
    dest_root = Path(dest_root or RUNS_DIR)
    with tarfile.open(path, "r:gz") as tar:
        tops = {PurePosixPath(name).parts[0] for name in tar.getnames()}
        if len(tops) != 1 or tops & {"/", ".", ".."}:
            raise ValueError(f"{path} must hold exactly one top-level dir, not {sorted(tops)}")
        target = dest_root / tops.pop()
        if target.exists():
            raise FileExistsError(f"{target} exists; move it away to unpack {path} there")
        dest_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest_root, prefix=".extract-") as tmp:
            tar.extractall(tmp, filter="data")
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


def download(tag: str, dest: Path | None = None) -> Path:
    """Download the asset of release `tag` with gh into dest (default runs/releases/) and return its path."""
    dest = Path(dest or CACHE_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    asset = f"{tag}.tar.gz"
    print(f"downloading {asset} from {REPO} into {dest}/ ...")
    _gh("release", "download", tag, "-R", REPO, "-p", asset, "-D", str(dest), "--clobber")
    return dest / asset


def complete(run_dir: Path) -> bool:
    """Whether run_dir has every file Predictor needs."""
    return all((Path(run_dir) / name).is_file() for name in REQUIRED)


def ensure_run(tag_or_path: str | Path | None = None) -> Path:
    """A run dir to load: an existing path as is (it must be complete()), or a release tag (default DEFAULT_RELEASE).

    For a tag, runs/authorship/<run>/ if it is already there and complete; otherwise the release is downloaded
    (unless runs/releases/ has it), verified against its pinned SHA256 in RELEASES and unpacked. Concurrent pulls
    of one tag wait on the lock file runs/releases/<tag>.lock, so only the first downloads and unpacks.
    """
    spec = tag_or_path or DEFAULT_RELEASE
    if Path(spec).exists():
        missing = [name for name in REQUIRED if not (Path(spec) / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{spec} is not a complete run dir, missing: {', '.join(missing)}")
        return Path(spec)
    tag = str(spec)
    if not RELEASES.get(tag):
        raise ValueError(f"{tag} is neither an existing path nor a pinned release ({', '.join(RELEASES)})")
    run_dir = RUNS_DIR / run_name(tag)
    if complete(run_dir):
        return run_dir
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
        if not tarball.exists() or sha256(tarball) != RELEASES[tag]:
            tarball = download(tag)
        verify(tarball, RELEASES[tag])
        return extract(tarball, RUNS_DIR)


def publish(tag: str) -> None:
    """Create GitHub release `tag` from runs/releases/<tag>.tar.gz and its notes, at the current commit.

    Pin the asset's SHA256 in RELEASES and push that commit first: the release points at it, and ensure_run()
    verifies downloads against it.
    """
    if not RELEASES.get(tag):
        raise ValueError(f"pin the SHA256 of {tag} in RELEASES (rogue_authorship/release.py) first")
    pending = _git("status", "--porcelain", "--", "src/rogue_authorship/release.py")
    if pending:
        raise RuntimeError(f"commit and push the pin in src/rogue_authorship/release.py first (git status: {pending})")
    asset, notes = CACHE_DIR / f"{tag}.tar.gz", CACHE_DIR / f"{tag}.notes.md"
    verify(asset, RELEASES[tag])
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        raise RuntimeError("cannot find the current git commit")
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
