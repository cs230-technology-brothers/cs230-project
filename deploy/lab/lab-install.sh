#!/usr/bin/env bash
# The user's install flow, reproduced in a fresh lab host (development machine only; `just lab-install <distro>`).
# Needs the dev stack (`just stack-up`). Builds the package if missing, recreates rogue-lab-<distro>, fetches the
# tarball and SHA256SUMS from the server's /downloads/sensor/ (or docker cp when that route is not there), then as root
# in the lab host: sha256sum -c, tar xzf, install.sh --allow-insecure-http (the server is plain http://proxy:8080 on the
# compose network), enroll with a new host's one-time token on stdin (never printed), status. The host name goes to /tmp/lab-install-<distro>.host for `just lab-install-check`.
set -euo pipefail
distro=${1:-ubuntu}
lab=rogue-lab-$distro
server=http://proxy:8080
host=lab-install-$distro-$(date +%s)
compose=(docker compose -f deploy/compose.yaml)

curl -fsS -o /dev/null http://localhost:8080/healthz || { echo "dev stack is not up: run just stack-up" >&2; exit 1; }
version=$(just _sensor-version)
file=rogue-sensor-$version-linux-arm64.tar.gz
# Always rebuild: a .dirty version does not change with the working tree, and the build is deterministic.
just sensor-package

just lab-host-down "$distro" >/dev/null
just lab-host-up "$distro"

in_lab() { docker exec -i -w /root "$lab" "$@"; }
in_lab mkdir -p /root/dl
# The web app's SPA fallback answers unknown paths with 200 and HTML, so the route counts only if it lists the file.
if in_lab curl -fsS -o /root/dl/SHA256SUMS "$server/downloads/sensor/SHA256SUMS" 2>/dev/null &&
    in_lab grep -qF " $file" /root/dl/SHA256SUMS; then
    in_lab curl -fsS -o "/root/dl/$file" "$server/downloads/sensor/$file"
    echo "fetched $file from $server/downloads/sensor/"
else
    docker cp -q "dist/sensor/$file" "$lab:/root/dl/$file"
    docker cp -q dist/sensor/SHA256SUMS "$lab:/root/dl/SHA256SUMS"
    echo "no $server/downloads/sensor/ route: copied $file into the lab host"
fi

# --- The user flow, as root on the lab host.
in_lab sh -euxc "cd /root/dl && sha256sum -c --ignore-missing SHA256SUMS && tar xzf '$file' && ./rogue-sensor-*/install.sh --allow-insecure-http"
"${compose[@]}" exec -T api python -m rogue_server.admin create-host --name "$host" 2>/dev/null |
    docker exec -i "$lab" rogue-sensor enroll --server "$server" --token-stdin
echo "$host" >"/tmp/lab-install-$distro.host"
in_lab rogue-sensor status
