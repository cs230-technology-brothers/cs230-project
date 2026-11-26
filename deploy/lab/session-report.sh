#!/usr/bin/env bash
# Per-session report of a lab sensor host from the dev stack: units in order with their scores and the session
# statistic after each, the alert, the release and its thresholds. Runs deploy/lab/session_report.py in the api
# container (no login, nothing secret printed). Usage: session-report.sh <host-name|ubuntu|debian> [--since T] [--all]
# A distro name means the host `just lab-install <distro>` last enrolled.
set -euo pipefail
cd "$(dirname "$0")/../.."
host=${1:?usage: session-report.sh <host-name|ubuntu|debian> [--since ISO_TIME] [--all]}
shift
case "$host" in ubuntu|debian) host=$(cat "/tmp/lab-install-$host.host") ;; esac
docker compose -f deploy/compose.yaml exec -T api python - "$host" "$@" <deploy/lab/session_report.py
