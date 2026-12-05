"""Train, use and share the authorship models:
`python -m rogue_authorship {train,audit,compare,predict,pull,manifest,views,pack,publish}`."""

import argparse
import os
import sys
from pathlib import Path

from rogue_authorship import release, views
from rogue_authorship.text import MAX_PASTE_CHARS, clip


def predict(run: str | None, mode: str, file: str | None, tfidf: bool = False) -> None:
    # the input first: a missing file or an over-long paste fails before the run is resolved (maybe downloaded)
    if file:
        with open(file) as f:
            text = f.read(MAX_PASTE_CHARS + 1)
    else:
        if sys.stdin.isatty():
            print("Paste shell commands, then press Ctrl-D on an empty line:", file=sys.stderr)
        text = sys.stdin.read(MAX_PASTE_CHARS + 1)
    if len(text) > MAX_PASTE_CHARS:
        raise ValueError(f"the input is over the {MAX_PASTE_CHARS:,} characters one prediction takes: split it")
    run_dir = release.ensure_run(run)
    from rogue_authorship.predict import Predictor  # imports torch, so only on demand

    predictor = Predictor(run_dir, tfidf=tfidf)  # joblib is pickle: only when asked (the run dir is not verified)
    table = predictor.predict(text, mode)
    table = table.loc[table["unit"] == "command"]
    columns = ["pasted", "seen", "P(AI)", "alert"] + (["tfidf"] if "tfidf" in table.columns else [])
    table = table[columns]
    table = table.rename(columns={"alert": "verdict"})
    print(f"\nrun {run_dir} | {predictor.model} | {predictor.device} | {'bf16 autocast' if predictor.bf16 else 'fp32'}")
    if table.empty:
        print("no commands found")
        return
    for column in ["pasted", "seen"]:
        table[column] = table[column].map(lambda text: clip(text, 30))
    print(table.round(4).to_string(index=False))


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", help="show the traceback on errors (or set ROGUE_DEBUG=1)")
    parser = argparse.ArgumentParser(prog="python -m rogue_authorship", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "train", parents=[common], help="train a config's models into a run dir (resumable; see docs/training.md)"
    )
    p.add_argument("config", type=Path, help="TOML config, e.g. configs/authorship/distilbert.toml")
    p.add_argument(
        "--smoke", action="store_true", help="apply the pipeline's smoke settings (configs/authorship/*smoke.toml)"
    )
    p.add_argument("--run", help="resume (or name) this run dir instead of a new timestamped one")
    p.add_argument("--stages", help="comma-separated stages to (re)do, e.g. evaluate,audit (default: all, resuming)")
    p.add_argument(
        "--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="override a config value (repeatable)"
    )
    p = commands.add_parser("audit", parents=[common], help="run (or redo) the shortcut audit of a run")
    p.add_argument("run", help="run dir or its name under runs/authorship/")
    p.add_argument("--sections", help="comma-separated audit sections (default: all)")
    p.add_argument("--force", action="store_true", help="redo sections whose tables exist")
    p = commands.add_parser(
        "compare", parents=[common], help="two runs' metrics side by side (refused if their data or views differ)"
    )
    p.add_argument("run_a")
    p.add_argument("run_b")
    p = commands.add_parser(
        "bench", parents=[common], help="compare runs' models on the same rows: dev selection metrics, size, speed"
    )
    p.add_argument("runs", nargs="+", help="run dirs or names under runs/authorship/ (a pulled release too)")
    p.add_argument("--final", action="store_true", help="add test, matched test and eval-only (finalists only)")
    p.add_argument("--speed", action="store_true", help="time each model scoring the same dev texts")
    p.add_argument("--device", default="cpu", help="device for --speed (cpu, mps, cuda)")
    p.add_argument("--ref", metavar="RUN:MODEL", help="add AUROC differences from this model, with 95%% intervals")
    p.add_argument("--models", help="comma-separated model names to keep")
    p.add_argument("--csv", type=Path, help="also write the table here")
    p = commands.add_parser("predict", parents=[common], help="score shell commands from a file or stdin")
    p.add_argument("--run", help=f"release tag or run dir (default {release.DEFAULT_RELEASE})")
    p.add_argument("--mode", choices=["auto", "one"], default="auto", help="split into commands, or one command")
    p.add_argument("--file", help="read commands from this file instead of stdin")
    p.add_argument(
        "--tfidf",
        action="store_true",
        help="add the TF-IDF baseline's column (unpickles its joblib files: trusted runs only)",
    )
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
    p.add_argument(
        "--out", type=Path, help="write the views here, not into the run dir (a release's manifest does not list them)"
    )
    p = commands.add_parser(
        "pack", parents=[common], help="pack a run dir into a release tarball, with its SHA256 and notes"
    )
    p.add_argument("run_dir", type=release.run_path, help="run dir, or a run name under runs/authorship/")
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


def _list(text: str | None) -> list[str] | None:
    return [part.strip() for part in text.split(",") if part.strip()] if text else None


def run(args: argparse.Namespace) -> None:
    if args.command in ("train", "audit", "compare"):
        from rogue_authorship import pipeline  # imports pandas and sklearn, so only on demand

        if args.command == "train":
            pipeline.train(args.config, args.run, _list(args.stages), args.set, args.smoke)
        elif args.command == "audit":
            pipeline.run_audit(args.run, _list(args.sections), args.force)
        else:
            pipeline.compare(args.run_a, args.run_b)
    elif args.command == "predict":
        predict(args.run, args.mode, args.file, args.tfidf)
    elif args.command == "bench":
        from rogue_authorship import bench, pipeline

        ref = None
        if args.ref:
            run, sep, model = args.ref.rpartition(":")
            if not sep:
                raise ValueError("--ref wants RUN:MODEL")
            ref = (pipeline.resolve_run(run), model)
        table = bench.bench(
            [pipeline.resolve_run(r) for r in args.runs],
            args.final,
            args.speed,
            args.device,
            ref,
            only=_list(args.models),
        )
        bench.print_table(table)
        if args.csv:
            table.to_csv(args.csv, index=False)
    elif args.command == "pull":
        print(release.ensure_run(args.tag))
    elif args.command == "manifest":
        run_dir = release.write_manifest(args.tag)
        release.verify_run(run_dir)
        print(run_dir / release.MANIFEST)
    elif args.command == "views":
        views.write_views(release.ensure_run(args.run), release.ROOT / "data", args.out)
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
