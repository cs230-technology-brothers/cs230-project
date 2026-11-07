"""Fetch and build the datasets: `python -m rogue_data fetch [source ids]`, `build [source ids]`, `table` and
`snapshot <source ids>`."""

import argparse

from rogue_data import DATA_DIR, sources_md
from rogue_data.build import build
from rogue_data.fetch import fetch, snapshot
from rogue_data.source import all_ids, declaration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="download the pinned raw files into data/raw/")
    download.add_argument("ids", nargs="*", help="source ids (default: all)")
    normalize = commands.add_parser("build", help="normalize the raw files to one row per command")
    normalize.add_argument("ids", nargs="*", help="source ids (default: all)")
    commands.add_parser("table", help="regenerate data/SOURCES.md from the source modules and data/index/")
    freeze = commands.add_parser("snapshot", help="freeze a live API into data/snapshots/<id>/, to commit and pin")
    freeze.add_argument("ids", nargs="+", help="source ids")
    args = parser.parse_args()

    if args.command == "table":
        sources = [declaration(source_id) for source_id in all_ids()]
        summaries = {source.id: sources_md.summary(source.id) for source in sources}
        (DATA_DIR / "SOURCES.md").write_text(sources_md.render(sources, summaries), encoding="utf-8")
        return
    for source_id in args.ids or all_ids():
        print(source_id)
        if args.command == "fetch":
            fetch(declaration(source_id))
        elif args.command == "build":
            build(source_id)
        elif args.command == "snapshot":
            snapshot(source_id)


if __name__ == "__main__":
    main()
