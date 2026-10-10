default:
    just -l

format:
    uv run ruff format

lint:
    uv run ruff format --check
    uv run ruff check
    uv run ty check
