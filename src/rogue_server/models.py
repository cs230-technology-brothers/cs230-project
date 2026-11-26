"""`python -m rogue_server.models`: the one-shot `models` service.

It puts the pinned release where the worker reads it: `<runs root>/serving/<run>/`, unpacked from the SHA256-pinned
tarball (cached in `<runs root>/releases/`, downloaded only when the cache lacks it: over HTTPS with GH_TOKEN, or with
`gh`) with a MANIFEST.sha256, without the TF-IDF pickles a server never loads. It then verifies the directory against
the pinned tarball's own digests, not against the manifest stored beside the files. A hand-unpacked training run in
`authorship/` is never used: it holds checkpoints and tables that a release does not. Any failure exits 78.

With no release pinned in development (the fake scorer) it does nothing.
"""

import sys
from pathlib import Path

from rogue_server.settings import EX_CONFIG, load_settings


def serving_dir(tag: str) -> Path:
    from rogue_authorship import release

    return release.RUNS_ROOT / "serving" / release.run_name(tag)


def prepare(tag: str) -> Path:
    """The serving dir of release `tag`, checked against the pinned tarball; ValueError (IntegrityError included),
    FileNotFoundError or RuntimeError if it cannot be produced. An existing dir is never trusted on its own
    MANIFEST.sha256: it must match the digests of the cached tarball, which must have the pinned SHA256."""
    from rogue_authorship import release

    pinned = release.pinned(tag)
    tarball = release.CACHE_DIR / f"{tag}.tar.gz"
    if not tarball.is_file() or release.sha256(tarball) != pinned["sha256"]:
        tarball = release.download(tag)
    release.verify(tarball, pinned["sha256"])
    dest = serving_dir(tag)
    if not dest.exists():
        release.extract(tarball, dest.parent, serving=True)
        if not dest.is_dir():
            raise FileNotFoundError(f"{tarball} did not unpack to {dest.name}")
    release.verify_run_against_release(dest, tag)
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
    except Exception as exc:  # any failure (truncated download, bad tar) is a config error (exit 78)
        print(f"refusing to start: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    print(f"release {tag} verified in {run_dir}")


if __name__ == "__main__":
    main()
