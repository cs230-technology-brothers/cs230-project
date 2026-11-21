default:
    just -l

# Start JupyterLab on the project environment
lab:
    uv run --group authorship --group notebooks jupyter lab

format:
    uv run ruff format

# A notebook with outputs or execution counts fails (`just nb-strip` fixes it): outputs can hold data/local text
# ruff format check, ruff check, ty and the notebook strip check
lint:
    uv run ruff format --check
    uv run ruff check
    uv run --group authorship --group notebooks ty check
    uv run nbstripout --keep-id --extra-keys metadata.language_info --verify notebooks/*.ipynb

# Strip outputs, execution counts and all notebook metadata but kernelspec from notebooks/*.ipynb, in place
nb-strip:
    uv run nbstripout --keep-id --extra-keys metadata.language_info notebooks/*.ipynb

# Run all tests, with the authorship dependency group
test:
    uv run --group authorship pytest

# Download the pinned raw files for the given sources (default: all) into data/raw/
data-fetch *ids:
    uv run python -m rogue_data fetch {{ids}}

# Normalize the given sources (default: all) to one row per command typed into the terminal
data-build *ids:
    uv run python -m rogue_data build {{ids}}

# Freeze the live API a source reads into data/snapshots/<id>/, to commit and pin by sha256 in its module
data-snapshot +ids:
    uv run python -m rogue_data snapshot {{ids}}

# Regenerate data/SOURCES.md from the source modules and data/index/
data-table:
    uv run python -m rogue_data table

# Fetch, build and tabulate every source: the whole data pipeline from scratch
data: data-fetch data-build data-table

# Download, verify and unpack a released model run (default: the pinned default release) into runs/authorship/
models-pull tag="":
    uv run --group authorship python -m rogue_authorship pull {{tag}}

# Check an already-unpacked release against its pinned tarball in runs/releases/ and write its MANIFEST.sha256
models-manifest tag="":
    uv run --group authorship python -m rogue_authorship manifest {{tag}}

# Score shell commands from stdin (paste, then Ctrl-D) with the released models; see --help for --run, --mode, --file
[positional-arguments]
authorship-predict *args:
    uv run --group authorship python -m rogue_authorship predict "$@"

# The config comes first, then `--smoke` (a few minutes), `--run <name>` (resume a run), `--stages evaluate,audit`
# (redo stages), `--set section.key=value`. See docs/training.md
# Train a config into runs/authorship/<timestamp>/, e.g. `just authorship-train configs/authorship/distilbert.toml`
[positional-arguments]
authorship-train config *args:
    @case "$1" in -*) echo "usage: just authorship-train <config.toml> [--smoke] [--run <name>] [--stages a,b] [--set k=v]" >&2; exit 2;; esac
    uv run --group authorship python -m rogue_authorship train "$@"

# The config comes first, then the flags of authorship-train
# Liu & Buford replication into runs/replication/<timestamp>/, e.g. `just liu-buford-train configs/authorship/liu_buford.toml`
[positional-arguments]
liu-buford-train config *args:
    @case "$1" in -*) echo "usage: just liu-buford-train <config.toml> [--smoke] [--run <name>] [--stages a,b] [--set k=v]" >&2; exit 2;; esac
    uv run --group authorship python -m rogue_authorship train "$@"

# Run (or `--force` redo) the shortcut audit of a run dir (`--sections masking,length` for some)
[positional-arguments]
authorship-audit run *args:
    uv run --group authorship python -m rogue_authorship audit "$@"

# Two runs' metrics side by side; refused unless both were built from the same data and views
authorship-compare run_a run_b:
    uv run --group authorship python -m rogue_authorship compare {{run_a}} {{run_b}}

# Writes commands.parquet and windows.parquet
# Rebuild a run's training views from the raw tables of `just data`: [run or release tag] [--out dir]
authorship-views *args:
    uv run --group authorship python -m rogue_authorship views {{args}}

# Pack a run dir's shareable files into runs/releases/authorship-<run>.tar.gz, with its sha256 and release notes
models-pack run:
    uv run --group authorship python -m rogue_authorship pack {{run}}

# Create the GitHub release of a packed run (pin its sha256 in src/rogue_authorship/release.py and push first)
models-publish tag:
    uv run --group authorship python -m rogue_authorship publish {{tag}}
