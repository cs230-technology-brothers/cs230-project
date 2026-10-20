"""Fetch the datasets: `python -m rogue_data fetch [source ids]`."""

import argparse

from rogue_data.fetch import fetch
from rogue_data.source import all_ids, declaration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="download the pinned raw files into data/raw/")
    download.add_argument("ids", nargs="*", help="source ids (default: all)")
    args = parser.parse_args()

    for source_id in args.ids or all_ids():
        print(source_id)
        fetch(declaration(source_id))


if __name__ == "__main__":
    main()
