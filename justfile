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
