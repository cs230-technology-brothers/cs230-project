default:
    just -l

# Start JupyterLab on the project environment
lab:
    uv run --group authorship --group notebooks jupyter lab

# Pull up the Marimo notebook that generates figures
marimo:
    uv run --group authorship --group notebooks marimo edit notebooks/figures.py

# Python only, no Docker needed; web/ and sensor/ have `just web-format` and `just sensor-format`
format:
    uv run ruff format

# A notebook with outputs or execution counts fails (`just nb-strip` fixes it): outputs can hold data/local text
# ruff format check, ruff check, ty and the notebook strip check; no Docker needed. web/ (tsc, ESLint, Prettier) and
# sensor/ (gofmt, go vet) run in containers: `just web-lint` and `just sensor-lint`
lint:
    uv run ruff format --check
    uv run ruff check
    uv run --group authorship --group notebooks --group server ty check
    uv run nbstripout --keep-id --extra-keys metadata.language_info --verify notebooks/*.ipynb

# Strip outputs, execution counts and all notebook metadata but kernelspec from notebooks/*.ipynb, in place
nb-strip:
    uv run nbstripout --keep-id --extra-keys metadata.language_info notebooks/*.ipynb

# Run the Python tests with the authorship and server groups (tests/sensor and tests/lab included; the database tests
# skip without a database, `just server-test` runs them). web/'s Vitest and sensor/'s Go tests need Docker:
# `just web-test` and `just sensor-test`
test:
    uv run --group authorship --group server pytest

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

# Many runs' models on the same rows: dev selection metrics, size; --final, --speed, --ref RUN:MODEL (docs/training.md)
[positional-arguments]
authorship-bench +args:
    uv run --group authorship python -m rogue_authorship bench "$@"

# Train configs one after another at a seed, each into runs/authorship/<dir>-<file>-s<seed>/ (views, models, evaluate;
# no audit), keeping macOS awake; a run with results is skipped, a failed one reported. See docs/training.md
[positional-arguments]
authorship-sweep seed +configs:
    #!/usr/bin/env bash
    set -u
    seed="$1"; shift
    awake=""; command -v caffeinate >/dev/null && awake="caffeinate -i"
    failed=""
    for config in "$@"; do
        run="$(basename "$(dirname "$config")")-$(basename "$config" .toml)-s$seed"
        if [ -f "runs/authorship/$run/results.csv" ]; then echo "===== sweep: $run has results, skipped"; continue; fi
        echo "===== sweep: $config -> $run ($(date))"
        $awake uv run --group authorship python -m rogue_authorship train "$config" --run "$run" --set "seed=$seed" \
            --stages views,models,evaluate || failed="$failed $config"
    done
    if [ -n "$failed" ]; then echo "===== sweep failed:$failed" >&2; exit 1; fi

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
# the web-* recipes need a Docker daemon and fail without one.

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

# Stop the stack, the dev `replay` service included; keeps the volumes (add -v to delete the database and replay-state)
stack-down *args:
    docker compose -f deploy/compose.yaml --profile dev --profile mail down {{args}}

# Follow the logs of the stack (or of the named services)
stack-logs *services:
    docker compose -f deploy/compose.yaml logs -f --tail=100 {{services}}

# Re-run the one-shot migrate service (roles, Alembic, grants, first admin; idempotent)
stack-migrate:
    docker compose -f deploy/compose.yaml run --rm migrate

# Replay recorded sessions (a raw-table parquet or a .jsonl; see --help) through the ingest API of the running stack.
# kind and has_tty are NOT derived from the labels by default (--kind typed_line --tty true); `label` is an explicit,
# circular opt-in for dev demos.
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

# Development only: replay the fixture (or a file under data/, see below) from a container on the `front` network
# (needs the stack up and `just stack-env-dev`). Arguments replace the default input: input first, then options, e.g.
#   just stack-replay /data/processed/nl2bash.parquet --limit 5 --kind typed_line
# The dev enroll token goes into deploy/secrets/replay_enroll_token (0644 in a 0700 directory, gitignored; the
# container user is not the host user) and is mounted as a compose secret; it is never printed or put in the environment.
# The file is deleted when the run ends (the host token it earned lives in the replay-state volume, and the next run
# writes the file again). `--kind` and `--tty` default to label-blind values. The service runs the server image, which
# only `migrate` builds: it is rebuilt first, so the replay client is the checked-out one.
[positional-arguments]
stack-replay *args:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p deploy/secrets
    chmod 700 deploy/secrets
    token=$(sed -n 's/^ROGUE_DEV_ENROLL_TOKEN=//p' deploy/.env | head -n 1)
    if [[ -z "$token" ]]; then echo "no ROGUE_DEV_ENROLL_TOKEN in deploy/.env (run just stack-env-dev)" >&2; exit 1; fi
    (umask 133; printf '%s' "$token" > deploy/secrets/replay_enroll_token)
    trap 'rm -f deploy/secrets/replay_enroll_token' EXIT
    chmod 644 deploy/secrets/replay_enroll_token
    unset token
    docker compose -f deploy/compose.yaml build migrate
    docker compose -f deploy/compose.yaml --profile dev run --rm replay "$@"

# Development only: replay held-out human and AI sessions (the test split of the pinned release's commands view, shuffled,
# label-blind: opaque session ids, `typed_line`, has_tty true) into the running dev stack. The file and its answer key
# are written under the gitignored data/local/; extra arguments go to `rogue_sensor.demo` (--humans, --ais, --seed).
[positional-arguments]
stack-demo *args:
    #!/usr/bin/env bash
    set -euo pipefail
    view=$(uv run --group authorship python -c "from rogue_authorship import release; print(release.RUNS_DIR / release.run_name(release.DEFAULT_RELEASE) / 'commands.parquet')")
    uv run --group authorship python -m rogue_sensor.demo "$view" data/local/demo_sessions.jsonl "$@"
    just stack-replay /data/local/demo_sessions.jsonl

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

# --- sensor/ (Go + eBPF). Every Go/clang command runs in the toolchain container (sensor/scripts/toolchain.sh), so
# these need Docker and fail without it. None of them loads BPF: that happens only in the lab-host checks.

# Build static binaries for this machine's arch into sensor/bin/: rogue-capture and the capture-peek debug reader
sensor-build:
    #!/usr/bin/env bash
    set -euo pipefail
    version=$(git describe --always --dirty 2>/dev/null || echo dev)
    sensor/scripts/toolchain.sh sh -euc '
        go vet ./...
        go build -trimpath -ldflags "-s -w -X main.version='"$version"'" -o bin/rogue-capture ./cmd/rogue-capture
        go build -trimpath -ldflags "-s -w" -o bin/capture-peek ./cmd/capture-peek'

# Go unit tests (protocol golden fixtures, decoding, flags, queue); no BPF privileges. The BPF object is compiled
# first (go generate, when stale). -update rewrites the fixtures: sensor/scripts/toolchain.sh go test ./internal/proto -update
sensor-test:
    sensor/scripts/toolchain.sh go test ./...

# gofmt check and go vet
sensor-lint:
    sensor/scripts/toolchain.sh sh -euc 'out=$(gofmt -l cmd internal); [ -z "$out" ] || { echo "gofmt: $out" >&2; exit 1; }; go vet ./...'

sensor-format:
    sensor/scripts/toolchain.sh gofmt -w cmd internal

# The sensor package version: pyproject's version, the short commit, and .dirty when the package inputs have changes
# (tracked or untracked)
[private]
_sensor-version:
    #!/usr/bin/env bash
    set -euo pipefail
    base=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n 1)
    dirty=""
    if [[ -n "$(git status --porcelain -- sensor src/rogue_sensor src/rogue_data/__init__.py src/rogue_data/scrub.py)" ]]; then dirty=.dirty; fi
    echo "$base+g$(git rev-parse --short=7 HEAD)$dirty"

# Build the installable sensor package in Docker: dist/sensor/rogue-sensor-<version>-linux-arm64.tar.gz (rogue-capture,
# a pinned python-build-standalone runtime, the agent with the training scrubber rogue_data/scrub.py, systemd units,
# install.sh and uninstall.sh) and dist/sensor/SHA256SUMS for this build only (older tarballs are deleted).
# Deterministic for a given commit (sensor/package/build.sh). Packs tracked files only (git archive). A .dirty build is
# refused unless ROGUE_SENSOR_DIRTY=1, which packs the tracked changes (git stash create) but never untracked files.
# The build fails when the bundled scrubber's SCRUBBER_VERSION differs from the pinned release's. arm64 only.
sensor-package:
    #!/usr/bin/env bash
    set -euo pipefail
    case "$(uname -m)" in aarch64|arm64) arch=arm64 ;; *) echo "only linux-arm64 builds for now (bpf/vmlinux.h is this machine's)" >&2; exit 1 ;; esac
    version=$(just _sensor-version)
    rev=HEAD
    if [[ $version == *.dirty ]]; then
        if [[ -z "${ROGUE_SENSOR_DIRTY:-}" ]]; then
            git status --short -- sensor src/rogue_sensor src/rogue_data/__init__.py src/rogue_data/scrub.py >&2
            echo "package inputs have uncommitted or untracked changes: commit them, or set ROGUE_SENSOR_DIRTY=1" >&2
            exit 1
        fi
        rev=$(git stash create)
        rev=${rev:-HEAD}
    fi
    expect=$(uv run --group authorship python -c "from rogue_authorship import release; print(release.RELEASES[release.DEFAULT_RELEASE]['scrubber_version'])")
    mkdir -p dist/sensor sensor/.cache/python
    src=$(mktemp -d "$PWD/sensor/.cache/src.XXXXXX")
    trap 'rm -rf "$src"' EXIT
    git archive "$rev" -- sensor src/rogue_sensor src/rogue_data/__init__.py src/rogue_data/scrub.py | tar -C "$src" -xf -
    sensor/scripts/toolchain.sh go build -trimpath -ldflags "-s -w -X main.version=$version" -o bin/rogue-capture ./cmd/rogue-capture
    mkdir -p "$src/sensor/bin"
    install -m 0755 sensor/bin/rogue-capture "$src/sensor/bin/rogue-capture"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e VERSION="$version" -e ARCH="$arch" \
        -e SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)" -e COMMIT="$(git rev-parse HEAD)" -e EXPECT_SCRUBBER="$expect" \
        -v "$src:/src:ro" -v "$PWD/sensor/.cache/python:/cache" -v "$PWD/dist/sensor:/out" \
        rogue-sensor-build sh /src/sensor/package/build.sh

# --- Lab hosts: disposable containers for the sensor, never this machine. Capture is scoped in-kernel to the
# container's own cgroup subtree; nothing is installed on the host and no host sysctl is changed.

# Development only: start a disposable lab host container rogue-lab-<distro> (systemd as PID 1, private cgroupns) on
# the stack's `front` network. It gets CAP_BPF and CAP_PERFMON on top of Docker's defaults (override with
# ROGUE_LAB_CAPS="BPF PERFMON ..." for diagnostics); the sensor inside captures only this container's cgroup subtree.
lab-host-up distro="ubuntu":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{distro}}" in ubuntu|debian) ;; *) echo "distro must be ubuntu or debian" >&2; exit 2 ;; esac
    net="${COMPOSE_PROJECT_NAME:-rogue}_front"
    if ! docker network inspect "$net" >/dev/null 2>&1; then echo "no network $net: run just stack-up first" >&2; exit 1; fi
    docker build -q -t rogue-lab:{{distro}} -f deploy/lab/{{distro}}.Dockerfile deploy/lab >/dev/null
    caps=()
    for c in ${ROGUE_LAB_CAPS-BPF PERFMON}; do caps+=(--cap-add "$c"); done
    docker run -d --name rogue-lab-{{distro}} --hostname rogue-lab-{{distro}} --label rogue.lab=1 --network "$net" \
        --cgroupns private --security-opt writable-cgroups=true --tmpfs /run --tmpfs /run/lock --tmpfs /tmp \
        -v /sys/kernel/btf:/sys/kernel/btf:ro "${caps[@]}" rogue-lab:{{distro}} >/dev/null
    for _ in $(seq 30); do
        state=$(docker exec rogue-lab-{{distro}} systemctl is-system-running --wait 2>/dev/null || true)
        if [[ "$state" == running || "$state" == degraded ]]; then break; fi
        sleep 1
    done
    echo "rogue-lab-{{distro}}: systemd ${state:-unknown}"

# Remove the lab host container(s) and their anonymous volumes (default: all of them); their BPF programs go with them
lab-host-down distro="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -n "{{distro}}" ]]; then ids=$(docker ps -aq --filter name=^rogue-lab-{{distro}}$); else ids=$(docker ps -aq --filter label=rogue.lab=1); fi
    if [[ -n "$ids" ]]; then docker rm -fv $ids >/dev/null; fi
    echo "lab hosts left: $(docker ps -aq --filter label=rogue.lab=1 | wc -l)"

# Interactive login shell in a lab host
lab-shell distro="ubuntu":
    docker exec -it rogue-lab-{{distro}} bash -l

# Development only: copy rogue-capture and capture-peek into a lab host and run rogue-capture there with the given
# flags, e.g. `just lab-capture ubuntu --dump-json --scope cgroup:/` (see --help)
[positional-arguments]
lab-capture distro="ubuntu" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    docker cp -q sensor/bin/rogue-capture rogue-lab-{{distro}}:/usr/local/sbin/rogue-capture
    docker cp -q sensor/bin/capture-peek rogue-lab-{{distro}}:/usr/local/sbin/capture-peek
    docker exec -i rogue-lab-{{distro}} /usr/local/sbin/rogue-capture "${@:2}"

# Development only: build, then run rogue-capture in lab host rogue-lab-<distro> (`just lab-host-up <distro>` first)
# against the capture matrix, in and out of scope, and through the socket; fails on a missing record, an out-of-scope
# marker or a drop. Output in /tmp/capture-<distro>.*
lab-capture-check distro="ubuntu": sensor-build
    deploy/lab/capture-check.sh {{distro}}

# Development only: build, then run rogue-capture and the Python rogue-agent in lab host rogue-lab-<distro> against the
# dev stack (`just stack-up`, `just lab-host-up <distro>` first): enrolls a new sensor host, drives typed and `bash -c`
# commands and checks sessions, events, scores, quarantine and a redaction canary. Output in /tmp/agent-<distro>.*
lab-agent-check distro="ubuntu": sensor-build
    deploy/lab/agent-check.sh {{distro}}

# Development only: the user's install flow in a fresh lab host rogue-lab-<distro> against the dev stack (`just
# stack-up` first): package, download (or docker cp), sha256sum -c, tar xzf, install.sh, enroll with a new
# host's token on stdin, status
lab-install distro="ubuntu":
    deploy/lab/lab-install.sh {{distro}}

# Development only, after `just lab-install <distro>`: drive typed and `bash -c` commands with a redaction canary,
# check the server, the uid exclusion and a restart of both units, then `rogue-sensor uninstall --yes` and check that
# nothing is left. Output in /tmp/install-<distro>.*
lab-install-check distro="ubuntu":
    deploy/lab/install-check.sh {{distro}}

# Development only: a lab host for a live AI agent (`just stack-up` first). `just lab-install <distro>`, then the
# user dev, the fixture project /home/dev/app and lab-harness.service, which runs every `docker exec
# rogue-lab-<distro> lab-run '<cmd>'` as `bash -c` from one process; checks that ten such commands land in one
# session as scored `shell_c` units. Leaves the host up; `deploy/lab/session-report.sh <distro>` shows what was scored.
lab-agent-env distro="ubuntu":
    deploy/lab/agent-env.sh {{distro}}

# Remove the lab host(s) of `just lab-agent-env` (default: all); the sensor host stays on the server for reports
lab-agent-env-down distro="":
    just lab-host-down {{distro}}
