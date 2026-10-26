"""`python -m rogue_server.models`: the one-shot `models` service.

It puts the pinned release where the worker reads it: `<runs root>/serving/<run>/`, unpacked from the SHA256-pinned
tarball (cached in `<runs root>/releases/`, downloaded with `gh` only when the cache lacks it) with a MANIFEST.sha256,
then verifies the directory against that manifest. A hand-unpacked training run in `authorship/` is never used: it
holds checkpoints and tables that a release does not, so it cannot match a manifest. Any failure exits 78.

With no release pinned in development (the fake scorer) it does nothing.
"""

import sys
from pathlib import Path

from rogue_server.settings import EX_CONFIG, load_settings


def serving_dir(tag: str) -> Path:
    from rogue_authorship import release

    return release.RUNS_ROOT / "serving" / release.run_name(tag)


def prepare(tag: str) -> Path:
    """The verified serving dir of release `tag`; ValueError (IntegrityError included), FileNotFoundError or
    RuntimeError if it cannot be produced."""
    from rogue_authorship import release

    pinned = release.pinned(tag)
    dest = serving_dir(tag)
    if not dest.exists():
        tarball = release.CACHE_DIR / f"{tag}.tar.gz"
        if not tarball.is_file() or release.sha256(tarball) != pinned["sha256"]:
            tarball = release.download(tag)
        release.verify(tarball, pinned["sha256"])
        release.extract(tarball, dest.parent)
        if not dest.is_dir():
            raise FileNotFoundError(f"{tarball} did not unpack to {dest.name}")
    release.verify_run(dest)
    return dest


def main() -> None:
    settings = load_settings("models")
    tag = settings.rogue_model_release
    if not tag:
        if settings.development:
            print("no model release pinned: nothing to fetch (fake scorer)")
            return
        print("refusing to start: ROGUE_MODEL_RELEASE is not set", file=sys.stderr)
        sys.exit(EX_CONFIG)
    try:
        run_dir = prepare(tag)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"refusing to start: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    print(f"release {tag} verified in {run_dir}")


if __name__ == "__main__":
    main()
