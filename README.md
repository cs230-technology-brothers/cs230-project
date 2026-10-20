# CS230 Project

A dataset pipeline that normalizes third-party shell-command datasets into one table, and a reader for the built tables.

## Installation

1. Install [uv](https://docs.astral.sh/uv/)
2. Install [just](https://just.systems/man/en/introduction.html) and [git-lfs](https://git-lfs.com/) (`git lfs install` once)
3. Test your installation by linting and formatting this repo
	```bash
	just format
	just lint
	just test
	```

## Data

Run `just app`, then open http://127.0.0.1:8502. That is the app: the pair reader, which reads an agent run beside
its honest twin step by step and takes marks, and the pages behind it, Sources, Runs, Commands and Provenance, which
list the sources, runs and commands in the tables and chart where they come from, with Help explaining the labels. The
top bar switches pages (or `g` then `s`/`r`/`c`/`p`/`h`), the filters rail applies to the four exploring pages and
travels in their URLs, and every row, hit and chart mark opens the run in the reader.

Third-party datasets are normalized to one row per command typed into the terminal and committed as parquet files under
`data/processed/` (through Git LFS, so run `git lfs pull` after cloning). [data/SCHEMA.md](data/SCHEMA.md) describes
the table: its columns, what the labels mean, and the roles and provenance each source declares.
[data/SOURCES.md](data/SOURCES.md) lists every source with its license, size, labels and caveats.

Each source is a module in `src/rogue_data/sources/` that pins exact files and turns them into rows:

```bash
just data-fetch <source>   # download its pinned raw files into data/raw/ (never committed)
just data-build <source>   # normalize, write data/processed/<source>.parquet
just data-table            # regenerate data/SOURCES.md
just data                  # all three, for every source
just data-snapshot <source>  # freeze the live API a source reads into data/snapshots/<source>/, to commit and pin
just app                   # start the app
```

Sources whose license does not allow redistribution build into `data/local/` instead, which stays on your machine.
The recipes run from the repository root, where `data/` lives. The pipeline adds no redaction: commands and task text
are kept as the source published them.

To try it end to end, `just data-fetch nl2bash && just data-build nl2bash && just data-table` downloads NL2Bash
(about 1.6 MB from GitHub), builds `data/processed/nl2bash.parquet` and regenerates `data/SOURCES.md`.

The app binds to localhost; its JSON API lives under `/api/`. Marks made in the reader are appended, one JSON line
each, to `data/annotations/<annotator>.jsonl`, or to the directory named by `ROGUE_ANNOTATIONS`; the parquet files
are never written to. `ROGUE_DATA` (colon-separated directories) points the app at other parquet files, and
`ROGUE_PORT` picks another port; a shared instance needs an explicit host:
`uv run uvicorn rogue_reader.api:app --host 0.0.0.0 --port 8502`. Three kinds of state live in the URL: the shared
filters (on Sources, Runs, Commands and Provenance), each page's own controls (order, seed, pattern, chart rows), and
the reading state of an open run (twin, step, alignment), so a link reproduces the view.
