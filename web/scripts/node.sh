#!/usr/bin/env bash
# Run a command in a Node container with web/ mounted at /web (the host has no Node; see web/README.md).
# Extra `docker run` flags go in ROGUE_NODE_DOCKER_ARGS; the image in ROGUE_NODE_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/.."

image=${ROGUE_NODE_IMAGE:-node:22.23.4-bookworm-slim}
cache=${XDG_CACHE_HOME:-$HOME/.cache}/rogue-web-npm
mkdir -p "$cache" node_modules

flags=(--rm -i --init -u "$(id -u):$(id -g)" -e HOME=/tmp -e npm_config_cache=/npm-cache -e npm_config_update_notifier=false)
[[ -t 0 && -t 1 ]] && flags+=(-t)
[[ -n "${CI:-}" ]] && flags+=(-e CI)

# shellcheck disable=SC2086
exec docker run "${flags[@]}" ${ROGUE_NODE_DOCKER_ARGS:-} -v "$PWD":/web -v "$cache":/npm-cache -w /web "$image" "$@"
