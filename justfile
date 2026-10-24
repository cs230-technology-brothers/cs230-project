default:
    just -l

# Install the ml group (torch with CUDA 13, transformers, setfit, ...) on top of the base env
setup-ml:
    uv sync --group ml

format:
    uv run ruff format

lint:
    uv run ruff format --check
    uv run ruff check
    uv run ty check

test:
    uv run pytest

# Download the pinned raw files for the given sources (default: all) into data/raw/
data-fetch *ids:
    uv run python -m rogue_data fetch {{ids}}

# Normalize the given sources (default: all) to one row per command typed into the terminal
data-build *ids:
    uv run python -m rogue_data build {{ids}}

# Regenerate data/SOURCES.md from the source modules and data/index/
data-table:
    uv run python -m rogue_data table

# Fetch, build and tabulate every source: the whole data pipeline from scratch
data: data-fetch data-build data-table

# Open the data browser on the built parquet files
browse:
    uv run streamlit run src/rogue_browser/app.py

# Open the pair reader on the built parquet files
read:
    uv run uvicorn rogue_reader.api:app --host 127.0.0.1 --port 8502

# Download, verify and unpack a released model run (default: the pinned default release) into runs/authorship/
models-pull tag="":
    uv run python -m rogue_authorship pull {{tag}}

# Score shell commands from stdin (paste, then Ctrl-D) with the released models; see --help for --run, --mode, --file
[positional-arguments]
predict *args:
    uv run --group ml python -m rogue_authorship predict "$@"

# Rebuild a run's training views (commands.parquet, windows.parquet) from the raw tables of `just data`
authorship-views run="":
    uv run python -m rogue_authorship views {{run}}

# Pack a run dir's shareable files into runs/releases/authorship-<run>.tar.gz, with its sha256 and release notes
models-pack run:
    uv run python -m rogue_authorship pack {{run}}

# Create the GitHub release of a packed run (pin its sha256 in src/rogue_authorship/release.py and push first)
models-publish tag:
    uv run python -m rogue_authorship publish {{tag}}
