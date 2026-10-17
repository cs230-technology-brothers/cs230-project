# CS230 Project

A dataset pipeline that normalizes third-party shell-command datasets into one table, and a browser for the built tables.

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

Run `just app`, then open http://127.0.0.1:8502. That is the pair reader, which reads an agent run beside its honest
twin step by step and takes marks; the data browser beside it, at http://127.0.0.1:8501, lists the sources, runs and
commands behind the tables and charts where they come from, and each app's navigation leads to the other, each app
in a tab of its own (`ROGUE_READER_PORT` and `ROGUE_BROWSER_PORT` pick other ports).

Third-party datasets are normalized to one row per command typed into the terminal and committed as parquet files under
`data/processed/` (through Git LFS, so run `git lfs pull` after cloning). [data/SOURCES.md](data/SOURCES.md)
lists every source with its license, size, labels and caveats; `src/rogue_data/schema.py` documents the columns.

Each source is a module in `src/rogue_data/sources/` that pins exact files and turns them into rows:

```bash
just data-fetch nl2bash   # download the pinned raw files into data/raw/ (never committed)
just data-build nl2bash   # normalize, scrub secrets, write data/processed/nl2bash.parquet
just data-table           # regenerate data/SOURCES.md
just data                 # all three, for every source
just app                  # start the pair reader and the data browser together
just browse               # open the data browser alone, on data/processed and data/local
just read                 # open the pair reader alone, on the same tables, at http://127.0.0.1:8502
```

Sources whose license does not allow redistribution build into `data/local/` instead, which stays on your machine.
The recipes run from the repository root, where `data/` lives. Scrubbing replaces secrets, home-directory
usernames and email addresses with typed `<REDACTED:kind>` placeholders; @handles and author names inside
mirrored issue text are kept as published.

The pair reader (`just read`) opens one run, or a run beside a twin given the same task text, step by step,
over the same tables as the browser; its JSON API lives under `/api/` and it binds to localhost. Marks made in
the reader are appended, one JSON line each, to `data/annotations/<annotator>.jsonl`, or to the directory named
by `ROGUE_ANNOTATIONS`; the parquet files are never written to. The browser's "Open in reader" links point at
`http://localhost:8502` unless `ROGUE_READER` names where the reader is served, as on a shared `--host` instance, and
the reader's links into the browser point at `http://localhost:8501` unless `ROGUE_BROWSER` says otherwise; `just app`
sets both.
