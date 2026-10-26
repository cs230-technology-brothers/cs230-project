#!/usr/bin/env bash
# Run a command in the sensor toolchain container (Go, bpf2go, clang, bpftool) with sensor/ mounted at /src, after
# generating bpf/vmlinux.h from this kernel's BTF and the bpf2go objects when they are missing or stale.
# Nothing is installed on the host. Usage: sensor/scripts/toolchain.sh <command> [args...]
set -euo pipefail
cd "$(dirname "$0")/.."
# No build context: the Dockerfile copies nothing, and sensor/.cache is large.
docker build -q -t rogue-sensor-build - <build.Dockerfile >/dev/null
exec docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e GOCACHE=/src/.cache/build \
    -e GOMODCACHE=/src/.cache/mod -e CGO_ENABLED=0 -e GOFLAGS=-buildvcs=false -v "$PWD:/src" \
    -v /sys/kernel/btf:/sys/kernel/btf:ro -w /src rogue-sensor-build sh -euc '
        [ -s bpf/vmlinux.h ] || bpftool btf dump file /sys/kernel/btf/vmlinux format c > bpf/vmlinux.h
        obj=$(ls cmd/rogue-capture/capture_*_bpfel.o 2>/dev/null | head -n 1)
        if [ -z "$obj" ] || [ bpf/capture.bpf.c -nt "$obj" ]; then go generate ./...; fi
        exec "$@"' toolchain "$@"
