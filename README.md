# CS230 Project

A dataset pipeline that normalizes third-party shell-command datasets into one table.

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
