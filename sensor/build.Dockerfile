# Build toolchain for the sensor (Go + cilium/ebpf bpf2go, clang/llvm, libbpf headers, bpftool). Used by
# `just sensor-build`; never installed on a host.
FROM golang:1.27.4-trixie
RUN apt-get update \
    && apt-get install -y --no-install-recommends clang llvm libbpf-dev bpftool \
    && rm -rf /var/lib/apt/lists/*
