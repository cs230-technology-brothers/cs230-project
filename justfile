default:
    just -l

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

# Start the pair reader and the data browser together, and print the reader's URL
app:
    uv run python -m rogue_reader

# Open the data browser on the built parquet files
browse:
    uv run streamlit run src/rogue_browser/app.py

# Open the pair reader on the built parquet files
read:
    uv run uvicorn rogue_reader.api:app --host 127.0.0.1 --port 8502
