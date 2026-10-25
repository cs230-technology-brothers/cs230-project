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

# Write deploy/.env with random secrets (production mode); re-running keeps existing values, --force rotates all
stack-env *args:
    uv run python deploy/stack_env.py {{args}}

# The same for local development: loopback http origin, fake scorer, random dev enroll token
stack-env-dev *args:
    uv run python deploy/stack_env.py --dev {{args}}

# Build and start the lab stack (published on ROGUE_BIND_ADDR, 127.0.0.1 by default) and wait until it is healthy
stack-up *args:
    uv run python deploy/stack_check.py
    docker compose -f deploy/compose.yaml up -d --build --wait {{args}}

# Stop the stack; keeps the volumes (add -v to delete the database)
stack-down *args:
    docker compose -f deploy/compose.yaml --profile test --profile dev down {{args}}

# Follow the logs of the stack (or of the named services)
stack-logs *services:
    docker compose -f deploy/compose.yaml logs -f --tail=100 {{services}}

# Re-run the one-shot migrate service (roles, Alembic, grants, first admin; idempotent)
stack-migrate:
    docker compose -f deploy/compose.yaml run --rm migrate

# Replay recorded sessions (a raw-table parquet or a .jsonl; see --help) through the ingest API of the running stack.
# The dev enroll token is read from deploy/.env into the environment for the first run and never printed; the host
# token is kept in ~/.local/state/rogue-replay (--state-dir). Set ROGUE_REPLAY_URL or pass --url to change the target.
[positional-arguments]
replay *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -z "${ROGUE_ENROLL_TOKEN:-}" && -f deploy/.env ]]; then
        token=$(sed -n 's/^ROGUE_DEV_ENROLL_TOKEN=//p' deploy/.env | head -n 1)
        if [[ -n "$token" ]]; then export ROGUE_ENROLL_TOKEN="$token"; fi
    fi
    uv run python -m rogue_sensor.replay "$@"

# Development only: replay the fixture from a container on the `front` network (needs the stack up and `just stack-env-dev`)
stack-replay:
    docker compose -f deploy/compose.yaml --profile dev run --rm --build replay

# Create a sensor host in the running stack and print its one-time enrollment token (stdout) and nothing else
[positional-arguments]
host-create name:
    docker compose -f deploy/compose.yaml exec -T api python -m rogue_server.admin create-host --name "$1"

# Run the server tests against the throwaway Postgres of the `test` profile (127.0.0.1:55432); `just test` skips them
[positional-arguments]
server-test *args:
    #!/usr/bin/env bash
    set -euo pipefail
    docker compose -f deploy/compose.yaml --profile test up -d --wait db-test
    # db-test has its own throwaway credentials (compose.yaml); pytest gets only this URL, never deploy/.env.
    export ROGUE_TEST_DATABASE_URL="postgresql://rogue_test:${ROGUE_TEST_DB_PASSWORD:-dev-only-test-password}@127.0.0.1:55432/rogue_test"
    uv run pytest tests/server "$@"
