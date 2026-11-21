# ADR 0002: Sensor toolchain

Status: Proposed (2026-10-25, endpoint-engineer). Updated 2026-10-26 with the M0 spike results ([spikes/m0.md](../spikes/m0.md): `uprobe_multi`, kernel floor 6.6, path hook, busybox applet) and with M2a: capture listens on the socket, self-exclusion and scope flags, [capture-proto.md](../capture-proto.md); and with M3: the package (bundled Python, plain package directory, agent uid exclusion). Related: 0003 (redaction), 0005 (tokens); ingest contract in `architecture.md` section 4.

## Context

The sensor runs on lab VMs (Vagrant/libvirt or multipass now, cloud VMs later) and, optionally, in a privileged container on such a VM. It must:

- trace `execve` (all processes, all containers on the host) and bash `readline` returns (uretprobe);
- redact on the host with the training scrubber `rogue_data/scrub.py` before anything touches disk or the network (ADR 0003);
- sessionize (deterministic uuid5 `session_id`), spool and ship to `POST /api/v1/ingest/batches` (plus a 60 s empty-batch heartbeat), and share that code with the replay client.

Constraints that decide it:

- **The team writes Python.** Code that changes often (sessions, redaction, transport) must be Python and testable without root.
- **The scrubber is Python `re`** with lookbehind, lookahead and backreferences (`(?<=://)`, `(?!<REDACTED)`, `\1`). Go `regexp` (RE2) and Rust `regex` support none of these ([RE2 syntax](https://github.com/google/re2/wiki/Syntax), [regex crate](https://docs.rs/regex/latest/regex/#syntax)). A Go/Rust port would be a second redaction path, which the project rules forbid.
- **Kernels:** Ubuntu 24.04 (6.8) and Debian 12 (6.1) lab images ship BTF (`/sys/kernel/btf/vmlinux`), so CO-RE works without kernel headers ([BPF CO-RE](https://nakryiko.com/posts/bpf-portability-and-co-re/), [libbpf README](https://github.com/libbpf/libbpf#bpf-co-re-compile-once--run-everywhere)). `CAP_BPF`/`CAP_PERFMON` and the BPF ring buffer need ≥ 5.8 ([capabilities(7)](https://man7.org/linux/man-pages/man7/capabilities.7.html), [BPF ring buffer](https://nakryiko.com/posts/bpf-ringbuf/)).
- **Prior art:** bcc's `bashreadline` is a uretprobe on `readline` that filters `comm == "bash"` ([libbpf-tools/bashreadline.bpf.c](https://github.com/iovisor/bcc/blob/master/libbpf-tools/bashreadline.bpf.c)). On Ubuntu `/bin/bash` exports `readline` itself (no `libreadline.so`), checked read-only with `nm -D`.

## Decision

A **hybrid, split by privilege**:

1. **`rogue-capture`** (privileged, small, rarely changes; lives in `sensor/`):
   - eBPF programs in C, compiled once with clang and loaded with libbpf CO-RE semantics through Go [`cilium/ebpf`](https://github.com/cilium/ebpf). [`bpf2go`](https://pkg.go.dev/github.com/cilium/ebpf/cmd/bpf2go) embeds the object in one static binary.
   - Programs: `tp_btf/sched_process_exec`, `sched_process_exit`, `fentry/security_file_open` (resolved exec path through `bpf_d_path`), and uretprobes on bash `readline` (the line) and `read_command` (the command boundary; both exported by Ubuntu's bash 5.2.21 and Debian 12's 5.2.15), attached as `uprobe_multi` links. Events go out over a ring buffer.
   - Identifies shells per mount namespace, never by `argv[0]` or `comm`, which `exec -a` and `prctl` change. Each exec record carries `mnt_ns`, the file's `dev` and `ino`, its resolved `path` in that namespace and argv. The agent learns a shell when `path` is `bash`, `dash`, `sh` or `zsh` under `/bin`, `/usr/bin` or `/usr/local/bin`, caches the verdict per `(mnt_ns, dev, ino)`, and marks `is_shell`, so container shells are recognized and a renamed, linked or `exec -a` shell still is; a copy has a new inode. A busybox exec (resolved path `busybox`) is a shell only when its applet is `sh`, `ash` or `bash`; the applet is `basename(argv[0])`, or `argv[1]` when that is `busybox`, as busybox itself decides. The hooks were settled by the M0 spike (`spikes/m0.md`, question 27).
   - Runs as `User=rogue-capture` with `CapabilityBoundingSet=CAP_BPF CAP_PERFMON` only. It does no parsing beyond fixed-size structs. It never opens a network socket (`IPAddressDeny=any`), never writes files other than its socket, and never logs command text.
   - Owns the socket (changed in M2a, 2026-10-26). Capture listens on `/run/rogue/capture.sock`: mode 0660 in group `rogue`, directory 0750. It accepts one peer at a time and only if the peer's `SO_PEERCRED` uid is `--agent-uid`. After a `hello`/`ack` handshake it sends [capture_proto v1](../capture-proto.md) records one way. Capture is the side that holds unredacted text and stays up across agent restarts, so it owns the socket, and while no agent is connected it buffers in a bounded queue (16 MiB, oldest dropped and counted).
   - Scope and self-exclusion are in the kernel. Every program checks `bpf_current_task_under_cgroup` against the scope:
     - `--scope self` is the default (capture's own cgroup);
     - `--scope cgroup:<path>` picks another cgroup;
     - `--lab-host` allows the host root cgroup, and only with that flag.

     A BPF hash excludes capture's own tgid and, while connected, the agent's tgid from `SO_PEERCRED`. Those tgids are matched at capture's pid-namespace level, so the agent's own execs (and the `/proc` reads they cause) never feed back into the stream.
   - Target size: a few hundred lines of Go plus about 300 lines of BPF C.
2. **`rogue-agent`** (unprivileged Python ≥ 3.13, stdlib only, in `src/rogue_sensor/`, `User=rogue`, empty capability set):
   - connects to capture's socket (it is in group `rogue`, so it needs no capability), checks the `hello`, acks it and reads records. Only root or `rogue-capture` could have bound the socket path in the 0750 runtime directory, so no other local process can inject lines. The agent detects `sh -c`, joins continuation lines and sessionizes;
   - redacts with `rogue_data.scrub.scrub`, spools to SQLite and ships over HTTPS with a Bearer host token (`rgh_…`, ADR 0005), reporting `capture_stats` in each batch.
   - The **replay client** is the same package minus the socket reader.

## Alternatives considered

| Option | For | Against |
|---|---|---|
| **bcc / Python only** | One language; fastest spike | Compiles BPF with clang at runtime: needs kernel headers and LLVM (~100+ MB) on every host, slow start, fragile across kernels ([bcc INSTALL](https://github.com/iovisor/bcc/blob/master/INSTALL.md)). The redaction process would also hold `CAP_BPF`/`CAP_PERFMON` plus network access. Good for a one-day feasibility spike only. |
| **Rust `aya`** (all Rust) | Single binary, no C | Needs nightly Rust and `bpf-linker` ([aya book](https://aya-rs.dev/book/start/development/)). Nobody on the team writes Rust. The scrubber can't be ported without `fancy-regex`/PCRE2, so it would be a second redaction path. |
| **libbpf C + Go, all logic in Go** | One static binary | Same second-redaction-path problem (RE2). Sessionizing and transport would be in a language the team doesn't test with pytest. |
| **Adopt Tetragon/Falco as capture** | Mature exec capture | Heavy, Kubernetes-oriented; readline-return capture and our session model would still be custom. Not evaluated in depth. |
| **bpftrace** | One-liners | Fine for spikes on a lab VM; no structured output contract or packaging. |

## Consequences

- **Kernel floor:** ≥ 6.6 with `CONFIG_DEBUG_INFO_BTF=y` (changed after M0, 2026-10-26). 5.8 brings `CAP_BPF`/`CAP_PERFMON` and the ring buffer; 5.11 moves BPF memory to memcg accounting, so no `CAP_SYS_RESOURCE` is needed for memlock; 6.6 brings `uprobe_multi` links, which attach uprobes without `perf_event_open`. Under Ubuntu's `perf_event_paranoid=4` a perf-event uprobe needs `CAP_SYS_ADMIN` (M0: `EACCES` with `CAP_BPF` + `CAP_PERFMON`, independent of seccomp and AppArmor), while `uprobe_multi` works with `CAP_BPF` + `CAP_PERFMON`. Debian 12 lab VMs therefore use the bookworm-backports kernel; its stock 6.1 is untested. Older kernels would need BTFHub ([aquasecurity/btfhub](https://github.com/aquasecurity/btfhub)); out of scope.
- **Privilege split:** only `rogue-capture` holds `CAP_BPF` + `CAP_PERFMON`, and it has no network or token. `rogue-agent` holds the token and network but no capabilities. Unredacted text exists only in memory and on the 0660 Unix socket between the two (peer uid checked; `LimitCORE=0` keeps it out of core dumps). The full hardening list (`SystemCallFilter` allowing `bpf` for capture, `IPAddressAllow` for the agent) is in `architecture.md` section 9.
- **Containers and ptrace (decided 2026-10-25):** the sensor does not take `CAP_SYS_PTRACE` in v1 and keeps `CAP_BPF` + `CAP_PERFMON` only. Typed lines inside containers are therefore not captured (the readline uprobe attaches to the host bash inode only); containers on lab hosts get `sh -c` capture and `exec` context only. `zsh -c` is captured and scored like `sh -c`; interactive zsh and bash fed on a stdin pipe are not scored in v1.
- **Token storage (decided 2026-10-25):** the host token is owned by `rogue`, mode 0600, in a 0700 directory (`/var/lib/rogue/`), so the agent can rewrite it on rotation. Accepted for the lab: the threat is other non-root users, and root can read anything anyway. systemd `LoadCredential=` with a root-run rotation is a later hardening option.
- **Two languages, two artifacts:** a Go binary and a Python package. Build needs clang + Go (in Docker) only; hosts need neither. Only linux-arm64 is built for now (`bpf/vmlinux.h` is the build machine's); amd64 needs its own BTF header and Python pin.
- **Testing:**
  - The Go side is tested with fixed-struct decode tests.
  - The C side gets a verifier load test on a lab VM only (or optionally `vimto`/virtme-ng in CI with KVM). On the developer machine it runs only in the lab-host containers of `deploy/lab/`, scoped in-kernel to their cgroup (M0).
  - The Python side is fully unit-testable without root, with the same pytest as the rest of the repo.
- **Record format:** the capture-to-agent format is internal and versioned. It is specified in [capture-proto.md](../capture-proto.md) (v1) and pinned by the golden frames in `sensor/testdata/proto/`. It is not the ingest contract.
- **Upgrades:** scrubber or session changes ship as a Python package upgrade; the privileged binary is untouched.

## Packaging (M3, 2026-10-26)

- **Bundled Python.** The package ships a pinned [python-build-standalone](https://github.com/astral-sh/python-build-standalone) CPython 3.13 (`sensor/package/python.lock`, SHA256 checked at every build) instead of using the distro `python3`. The agent is stdlib-only and ran on Ubuntu 24.04's 3.12 and Debian 12's 3.11 in M2b, but the project targets 3.13, and testing one interpreter on every distro beats a version matrix. Cost: about 10 MB of the 13 MB tarball and one more pin to update for security fixes. Rejected: a uv-managed venv on the host (needs network and uv at install time), a wheel (would refuse 3.11 through `requires-python`), a zipapp on the distro Python (still the version matrix).
- **Plain package directory.** `lib/rogue_sensor` and the four `rogue_data` scrubber modules are copied as source and put on the bundled Python's path by a `.pth`; no wheel, no installer, no site-packages of our own. The launcher runs `python3 -I -B -m rogue_sensor`. No bytecode is shipped (`marshal` output varies between runs, so it would break the deterministic build) or written (`/opt/rogue` is read-only to the services).
- **uid exclusion.** Besides the tgid set, the BPF programs drop every task whose real uid (init user namespace) is the agent's (`--agent-uid`, a load-time constant). Root runs the CLI's `enroll`, `selftest` and `status` work as `rogue`, which the tgid set alone would capture because those processes are not the connected agent. Capture refuses uid 0. A task running as `rogue` is invisible, which only matters after the agent is compromised (it holds the token anyway).
- **Root CLI, unprivileged services.** `install.sh` and `rogue-sensor enroll/start/stop/restart/uninstall` run as root; the services never do. Details in `architecture.md` sections 3 and 9.
