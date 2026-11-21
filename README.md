# CS230 Project

A dataset pipeline that normalizes third-party shell-command datasets into one table,
and a DistilBERT classifier that scores shell commands as human- or AI-written.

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
```

Sources whose license does not allow redistribution build into `data/local/` instead, which stays on your machine.
The recipes run from the repository root, where `data/` lives. The pipeline adds no redaction: commands and task text
are kept as the source published them.

To try it end to end, `just data-fetch nl2bash && just data-build nl2bash && just data-table` downloads NL2Bash
(about 1.6 MB from GitHub), builds `data/processed/nl2bash.parquet` and regenerates `data/SOURCES.md`.

## Pretrained authorship models

Trained models ship as GitHub release assets, never as git commits. You need the [GitHub CLI](https://cli.github.com/)
and access to this repository:

```bash
uv sync --group authorship # once: the classifier's packages, incl. torch (CUDA 13 wheel on Linux)
gh auth login              # once
just models-pull           # download, verify and extract the pinned release into runs/authorship/
just authorship-predict    # paste shell commands, then Ctrl-D
```

See [docs/](docs/README.md) for the model, training, releases and usage.

## Lab server and web app

The lab prototype's server (`src/rogue_server/`, FastAPI) scores sessions with the pinned release and raises alerts;
the analyst UI is in `web/`. The design is in [docs/design/architecture.md](docs/design/architecture.md).

```bash
just stack-env-dev   # once: deploy/.env with random secrets and the dev profile (loopback, http)
just models-pull     # once: the pinned release into runs/ (the stack's `models` service reuses it)
just stack-up        # build and start db, api, worker, notifier and the proxy; UI at http://localhost:8080
just host-create NAME  # a host record and its enrollment token (printed once, stdout only)
just stack-down
```

The first analyst is the bootstrap admin from `deploy/.env`, who must change the password on first login.
`just user-unlock EMAIL` clears the login lockout of a user (for instance the bootstrap admin before the first login).
In compose every client reaches the api from the Docker `front` gateway IP, so the per-IP limit is effectively global;
a signed-in browser keeps working through its `__Host-rogue_device` cookie. `just server-test` runs the server's
database tests against a throwaway Postgres; `just web-test` runs the UI's tests.
