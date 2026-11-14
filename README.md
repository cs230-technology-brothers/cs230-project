# CS230 Project

A dataset pipeline that normalizes third-party shell-command datasets into one table,
and a DistilBERT classifier that scores shell commands as human- or AI-written.

## Installation

1. Install [uv](https://docs.astral.sh/uv/)
2. Install [just](https://just.systems/man/en/introduction.html)
3. Test your installation by linting and formatting this repo
	```bash
	just format
	just lint
	just test
	```

## Data

Each source is a module in `src/rogue_data/sources/` that declares where its data comes from, its license, its
roles and its caveats, and pins exact files by URL and sha256. `src/rogue_data/source.py` defines the declaration.
`just data-fetch <source>` downloads the pinned files into `data/raw/<source>/`, which is never committed, and refuses
any file whose sha256 does not match.

To try it, `just data-fetch nl2bash` downloads NL2Bash (about 1.6 MB from GitHub).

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
