"""Use and share the authorship models: `python -m rogue_authorship {predict,pull,manifest,views,pack,publish}`."""

import argparse
import os
import sys
from pathlib import Path

from rogue_authorship import MODEL, release, views
from rogue_authorship.text import clip


def predict(run: str | None, mode: str, file: str | None) -> None:
    run_dir = release.ensure_run(run)
    if file:
        text = Path(file).read_text()
    else:
        if sys.stdin.isatty():
            print("Paste shell commands, then press Ctrl-D on an empty line:", file=sys.stderr)
        text = sys.stdin.read()
    from rogue_authorship.predict import Predictor  # imports torch, so only on demand

    predictor = Predictor(run_dir, tfidf=True)
    table = predictor.predict(text, mode)
    print(f"\nrun {run_dir} | {MODEL} | {predictor.device} | {'bf16 autocast' if predictor.bf16 else 'fp32'}")
    for unit in ["commands", "windows"]:
        t = predictor.thresholds[unit, MODEL]
        print(f"{unit} thresholds: alert P(AI) >= {t['alert']:.4f}, balanced >= {t['balanced']:.4f}")
    if table.empty:
        print("no commands found")
        return
    for column in ["pasted", "seen"]:
        table[column] = table[column].map(lambda text: clip(text, 40))
    print(table.round(4).to_string(index=False))


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", help="show the traceback on errors (or set ROGUE_DEBUG=1)")
    parser = argparse.ArgumentParser(prog="python -m rogue_authorship", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("predict", parents=[common], help="score shell commands from a file or stdin")
    p.add_argument("--run", help=f"release tag or run dir (default {release.DEFAULT_RELEASE})")
    p.add_argument("--mode", choices=["auto", "one"], default="auto", help="split into commands, or one command")
    p.add_argument("--file", help="read commands from this file instead of stdin")
    p = commands.add_parser(
        "pull", parents=[common], help="download, verify and unpack a release into runs/authorship/"
    )
    p.add_argument("tag", nargs="?", help=f"release tag (default {release.DEFAULT_RELEASE})")
    p = commands.add_parser(
        "manifest",
        parents=[common],
        help="check an unpacked release against its pinned tarball in runs/releases/ and write its manifest",
    )
    p.add_argument("tag", nargs="?", default=release.DEFAULT_RELEASE)
    p = commands.add_parser(
        "views", parents=[common], help="rebuild a run's commands/windows views from the local raw tables"
    )
    p.add_argument("run", nargs="?", help=f"release tag or run dir (default {release.DEFAULT_RELEASE})")
    p = commands.add_parser(
        "pack", parents=[common], help="pack a run dir into a release tarball, with its SHA256 and notes"
    )
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, help=f"output dir (default {release.CACHE_DIR})")
    p = commands.add_parser("publish", parents=[common], help="create the GitHub release of a packed run")
    p.add_argument("tag")
    args = parser.parse_args()
    try:
        run(args)
        sys.stdout.flush()  # a closed pipe raises here, not at interpreter exit
    except BrokenPipeError:
        # e.g. `| head`: silence the final flush at exit and exit like SIGPIPE, as the Python docs recommend
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(141)
    except (OSError, RuntimeError, ValueError) as e:
        if args.debug or os.environ.get("ROGUE_DEBUG") == "1":
            raise
        sys.exit(f"error: {e} (traceback: --debug or ROGUE_DEBUG=1)")


def run(args: argparse.Namespace) -> None:
    if args.command == "predict":
        predict(args.run, args.mode, args.file)
    elif args.command == "pull":
        print(release.ensure_run(args.tag))
    elif args.command == "manifest":
        run_dir = release.write_manifest(args.tag)
        release.verify_run(run_dir)
        print(run_dir / release.MANIFEST)
    elif args.command == "views":
        views.write_views(release.ensure_run(args.run), release.ROOT / "data")
    elif args.command == "pack":
        out = release.pack(args.run_dir, args.out)
        digest = release.sha256(out)
        print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)\nsha256 {digest}")
        tag = release.tag_of(args.run_dir)
        if release.RELEASES.get(tag, {}).get("sha256") != digest:
            print(
                f'pin it in RELEASES in src/rogue_authorship/release.py: "{tag}": '
                f'{{"sha256": "{digest}", "scrubber_version": <SCRUBBER_VERSION of the training scrubber>}}'
            )
    elif args.command == "publish":
        release.publish(args.tag)


if __name__ == "__main__":
    main()
