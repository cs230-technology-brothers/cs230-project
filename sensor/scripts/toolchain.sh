#!/usr/bin/env bash
# Run a command in the sensor toolchain container (Go, bpf2go, clang, bpftool) with sensor/ mounted at /src, after
# generating bpf/vmlinux.h from this kernel's BTF and the bpf2go objects for this architecture when they are missing
# or stale. Nothing is installed on the host. Usage: sensor/scripts/toolchain.sh <command> [args...]
#
# bpf/vmlinux.h is never tracked (sensor/.gitignore): it is dumped from the running kernel every time, so it always
# has this machine's architecture (pt_regs and the BPF_URETPROBE macros differ between arm64 and x86). The file is
# rewritten only when the kernel's BTF changed, so an unchanged kernel does not trigger a rebuild. bpf2go names the
# object after its target (amd64 is x86), so a checkout that has the other architecture's object still generates.
set -euo pipefail
cd "$(dirname "$0")/.."
# No build context: the Dockerfile copies nothing, and sensor/.cache is large.
docker build -q -t rogue-sensor-build - <build.Dockerfile >/dev/null
exec docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e GOCACHE=/src/.cache/build \
    -e GOMODCACHE=/src/.cache/mod -e CGO_ENABLED=0 -e GOFLAGS=-buildvcs=false -v "$PWD:/src" \
    -v /sys/kernel/btf:/sys/kernel/btf:ro -w /src rogue-sensor-build sh -euc '
        btf=$(mktemp)
        bpftool btf dump file /sys/kernel/btf/vmlinux format c >"$btf"
        cmp -s "$btf" bpf/vmlinux.h || cp "$btf" bpf/vmlinux.h
        rm -f "$btf"
        arch=$(go env GOARCH)
        case $arch in amd64 | 386) arch=x86 ;; esac
        obj=cmd/rogue-capture/capture_${arch}_bpfel.o
        if [ ! -s "$obj" ] || [ bpf/capture.bpf.c -nt "$obj" ] || [ bpf/vmlinux.h -nt "$obj" ]; then go generate ./...; fi
        exec "$@"' toolchain "$@"
