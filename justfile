default:
    just -l

# Start JupyterLab on the project environment
lab:
    uv run --group authorship --group notebooks jupyter lab

format:
    uv run ruff format
    just web-format

# A notebook with outputs or execution counts fails (`just nb-strip` fixes it): outputs can hold data/local text
# ruff format check, ruff check, ty, the notebook strip check and web/ (tsc, ESLint, Prettier; needs Docker)
lint:
    uv run ruff format --check
    uv run ruff check
    uv run --group authorship --group notebooks --group server ty check
    uv run nbstripout --keep-id --extra-keys metadata.language_info --verify notebooks/*.ipynb
    just web-lint

# Strip outputs, execution counts and all notebook metadata but kernelspec from notebooks/*.ipynb, in place
nb-strip:
    uv run nbstripout --keep-id --extra-keys metadata.language_info notebooks/*.ipynb

# Run all tests: pytest with the authorship and server groups (the database tests skip without a database; `just
# server-test` runs them), then web/'s Vitest (needs Docker)
test:
    uv run --group authorship --group server pytest
    just web-test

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

# --- Web app: the lab server (src/rogue_server/, compose in deploy/) and the analyst UI (web/) -----------------------
# The host has no Node: every npm/node command runs in a container through web/scripts/node.sh (see web/README.md), so
# `just lint` and `just test` need a Docker daemon and fail without one.

# Write deploy/.env with random secrets (production mode); re-running keeps existing values, --force rotates all
stack-env *args:
    uv run python deploy/stack_env.py {{args}}

# The same for local development: loopback http origin, real scorer (needs `just models-pull`), random dev enroll token
stack-env-dev *args:
    uv run python deploy/stack_env.py --dev {{args}}

# Build and start the lab stack (published on ROGUE_BIND_ADDR, 127.0.0.1 by default) and wait until it is healthy
stack-up *args:
    uv run python deploy/stack_check.py
    docker compose -f deploy/compose.yaml up -d --build --wait {{args}}

# Stop the stack; keeps the volumes (add -v to delete the database)
stack-down *args:
    docker compose -f deploy/compose.yaml --profile mail down {{args}}

# Follow the logs of the stack (or of the named services)
stack-logs *services:
    docker compose -f deploy/compose.yaml logs -f --tail=100 {{services}}

# Re-run the one-shot migrate service (roles, Alembic, grants, first admin; idempotent)
stack-migrate:
    docker compose -f deploy/compose.yaml run --rm migrate

# Create a sensor host in the running stack and print its one-time enrollment token (stdout) and nothing else
[positional-arguments]
host-create name:
    docker compose -f deploy/compose.yaml exec -T api python -m rogue_server.admin create-host --name "$1"

# Clear the login lockout of a user in the running stack (the way back in when the admin locked out before ever
# getting a device cookie)
[positional-arguments]
user-unlock email:
    docker compose -f deploy/compose.yaml exec -T api python -m rogue_server.admin unlock-user --email "$1"

# Install web/node_modules from package-lock.json (a no-op while it is current)
web-install:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ web/node_modules/.package-lock.json -nt web/package-lock.json ]]; then exit 0; fi
    web/scripts/node.sh npm ci --no-fund --no-audit

# Regenerate web/src/api/schema.d.ts from web/openapi.json (idempotent); `just api-schema` refreshes the JSON first
web-gen: web-install
    web/scripts/node.sh npm run gen

# Vite dev server on http://127.0.0.1:5173 (host network, loopback only); /api is proxied to the stack on localhost:8080
web-dev: web-install
    ROGUE_NODE_DOCKER_ARGS="--network host" web/scripts/node.sh npm run dev

# Production build into web/dist (gitignored). The rogue-web image (`just stack-up`) runs the same build in its own stage.
web-build: web-install
    web/scripts/node.sh npm run build

# tsc --noEmit, ESLint and Prettier --check
web-lint: web-install
    web/scripts/node.sh npm run lint

# Vitest (jsdom, msw, jest-axe)
web-test: web-install
    web/scripts/node.sh npm test

# Apply Prettier to web/
web-format: web-install
    web/scripts/node.sh npm run format

# Playwright smoke test against the running stack (`just stack-up`), in the Playwright image on the host network. The dev
# bootstrap admin from deploy/.env is passed through the environment (never printed) for the login test.
web-e2e: web-install
    #!/usr/bin/env bash
    set -euo pipefail
    version=$(sed -n 's/.*"@playwright\/test": "\([^"]*\)".*/\1/p' web/package.json)
    if [[ -f deploy/.env ]]; then
        ROGUE_E2E_EMAIL=$(sed -n 's/^ROGUE_BOOTSTRAP_ADMIN_EMAIL=//p' deploy/.env | head -n 1)
        ROGUE_E2E_PASSWORD=$(sed -n 's/^ROGUE_BOOTSTRAP_ADMIN_PASSWORD=//p' deploy/.env | head -n 1)
        export ROGUE_E2E_EMAIL ROGUE_E2E_PASSWORD
    fi
    ROGUE_NODE_IMAGE="mcr.microsoft.com/playwright:v${version}-noble" \
    ROGUE_NODE_DOCKER_ARGS="--network host --ipc=host -e ROGUE_E2E_EMAIL -e ROGUE_E2E_PASSWORD -e ROGUE_E2E_SHOTS" \
        web/scripts/node.sh npx playwright test

# Screenshot every screen of the running stack (dark/light, 1440 and 390 wide) into web/test-results/ui-shots, plus a
# mocked-api pass into ui-shots/mock. Not part of web-e2e.
web-shots:
    ROGUE_E2E_SHOTS=1 just web-e2e

# Run the server tests, the database ones included, against a throwaway Postgres (127.0.0.1:55432, removed afterwards)
[positional-arguments]
server-test *args:
    #!/usr/bin/env bash
    set -euo pipefail
    # deploy/compose.test.yaml has no variables to interpolate: it needs no stack environment file and reads none.
    compose=(docker compose -f deploy/compose.test.yaml)
    trap '"${compose[@]}" down -v >/dev/null 2>&1' EXIT
    "${compose[@]}" up -d --wait db-test
    export ROGUE_TEST_DATABASE_URL="postgresql://rogue_test:dev-only-test-password@127.0.0.1:55432/rogue_test"
    uv run --group authorship --group server pytest tests/server "$@"

# Calibrate the session alert rule of a release (default: the pinned one) from its local run dir's saved predictions;
# writes src/rogue_server/calibration/<tag>.json for review. CPU only, seeded (ADR 0006)
[positional-arguments]
server-calibrate *args:
    uv run --group authorship --group server python -m rogue_server.calibration "$@"

# Write the sealed sensitivity presets next to a release's calibration (default: the pinned release); needs no data.
# Rerun after every calibration: the presets are bound to the calibration hash
[positional-arguments]
server-presets *args:
    uv run --group authorship --group server python -m rogue_server.calibration.presets "$@"

# Write web/openapi.json (the schema the web client is generated from) from the api app; keys sorted, no database needed
api-schema:
    uv run --group server python -m rogue_server.api.openapi web/openapi.json
