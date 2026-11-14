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
uv sync             # once: installs everything, incl. torch (CUDA 13 wheel on Linux)
gh auth login       # once
just models-pull    # download, verify and extract the pinned release into runs/authorship/
just predict        # paste shell commands, then Ctrl-D
```

See [docs/](docs/README.md) for the model, training, releases and usage. The ROGUE prototype (sensor, server, web app) is
designed in [docs/design/architecture.md](docs/design/architecture.md).

On the lab stack, `just host-create NAME` creates a sensor host and prints its enrollment token once (stdout only). The
first analyst is the bootstrap admin from `deploy/.env`, who must change the password on first login.

- `just user-unlock EMAIL` clears the login lockout of a user. Use it when a user with no trusted device yet (the
  bootstrap admin before the first login) was locked out by bad attempts. In compose every client reaches the api from
  the Docker `front` gateway IP, so the per-IP limit is effectively global; a signed-in browser keeps working through its
  `__Host-rogue_device` cookie.
- An old `replay-state` volume (created before the mode and ownership checks) is refused: run `just stack-down -v` (this
  also deletes the database volume). A stale `~/.local/state/rogue-replay` from an old stack holds a token the new
  server does not know: pass `--re-enroll` to the replay client, or remove the directory.
