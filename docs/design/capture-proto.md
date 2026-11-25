# capture_proto v1

The record stream from `rogue-capture` (Go, privileged) to `rogue-agent` (Python, unprivileged) over a local Unix socket. It is internal to the host and is not the ingest contract (`architecture.md` section 4). Context: [ADR 0002](adr/0002-sensor-toolchain.md), `architecture.md` section 3.

- Go encoder and decoder: `sensor/internal/proto/proto.go`.
- Golden frames: `sensor/testdata/proto/` (list at the end). A decoder is correct when, for every `.bin`, its decoded record equals the parsed `.json`.
- Everything here is exact. A change to any layout is a new protocol version (see "Versioning").

## Transport and roles

- `rogue-capture` **listens** on a `SOCK_STREAM` Unix socket (default `/run/rogue/capture.sock`). The socket is mode 0660 in group `--socket-group` (default `rogue`). If capture creates the parent directory, it is 0750 in that group. A stale socket at the path is replaced; any other file there is an error.
- `rogue-agent` **connects**. Capture reads the peer's `SO_PEERCRED` and closes the connection before sending anything unless the peer uid is `--agent-uid` (counter `peer_rejected`).
- One agent at a time. A second connection is closed immediately (`busy_rejected`).
- After the handshake the stream is one way, capture to agent. Capture shuts down its read side, so anything the agent sends later is never read.

## Framing

Every message is one frame: an 8-byte header and a body. All integers are little-endian and unsigned unless marked `i32`.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | `body_len`: body bytes after the header, at most 65536 (`MaxBody`) |
| 4 | u16 | `type` (table below) |
| 6 | u16 | reserved, must be 0 |

| `type` | Record | Direction |
|---|---|---|
| 1 | `hello` | capture → agent, first frame |
| 2 | `ack` | agent → capture, the only frame the agent ever sends |
| 3 | `exec` | capture → agent |
| 4 | `exit` | capture → agent |
| 5 | `line` | capture → agent |
| 6 | `boundary` | capture → agent |
| 7 | `stats` | capture → agent |
| 8 | `heartbeat` | capture → agent |

Body encodings:

- Fixed fields are packed with no padding or alignment.
- `str` is `u16 len` followed by `len` bytes, with no NUL. Capture writes at most 4096 bytes (`MaxString`); a decoder rejects more.
- `blob` is `u32 len` followed by `len` bytes. The bounds are per field (`argv` and `text`: 16384).
- Bit flags are numbered from bit 0, the least significant. Unknown flag bits are ignored.
- Text (`str`, `argv`, `text`) is bytes as the kernel saw them. It is not guaranteed to be UTF-8.

A decoder must reject a frame with:

- `body_len` > 65536;
- a reserved header field that is not 0;
- a body shorter than its fields need;
- trailing bytes after the last field of a known type;
- a `str` or `blob` over its bound;
- a bad magic in `hello` or `ack`.

An unknown `type` is skipped by `body_len` (see "Versioning").

## Handshake

1. The agent connects. Capture checks the peer uid.
2. Capture sends `hello` within 5 s.
3. The agent replies with one `ack` frame: `body_len` = 8, `proto` = 1. Capture closes the connection on anything else, or after 5 s (`handshake_errors`).
4. Capture calls `shutdown(SHUT_RD)`. It adds the agent's tgid (from `SO_PEERCRED`) to the in-kernel exclusion set and counts the connection in `connections`.
5. Capture then sends queued records in order. A fresh `hello` starts every connection, so its clock pair and bash list are current.

The exclusion entry is removed on disconnect. Because a tgid survives `execve`, an agent that execs keeps its exclusion while connected.

## Records

Offsets are into the body. `ts` is the kernel event time on `CLOCK_BOOTTIME` (see "Clocks").

Process fields shared by the records:

- `pid`, `tgid` and `ppid` are host pids, in the initial pid namespace. Identify a process by `(tgid, start_ns)`, which survives pid reuse.
- `start_ns` is the process start time on the `CLOCK_BOOTTIME` clock: `task->start_boottime` of the thread group leader. It is the same value in the `exec`, `exit`, `line` and `boundary` records of one process.
- `cgroup_id` is the cgroup v2 id (directory inode) of the task at event time. It is always in the scope subtree.

### `hello` (type 1)

| Offset | Type | Field |
|---|---|---|
| 0 | 4 bytes | magic `RGCP` |
| 4 | u16 | `proto` = 1 |
| 6 | u16 | flags: bit 0 `lab_host` (capture runs with `--lab-host`) |
| 8 | u64 | `clock.boot_ns` (`CLOCK_BOOTTIME`) |
| 16 | u64 | `clock.realtime_ns` (`CLOCK_REALTIME`, sampled right after) |
| 24 | u64 | `scope_cgroup_id`: inode of the scope cgroup directory |
| 32 | str | `capture_version` (`git describe` of the build) |
| | str | `kernel` (`uname -r`) |
| | str | `machine` (`uname -m`) |
| | str | `boot_id`, dashed lowercase as in `/proc/sys/kernel/random/boot_id` (the unit passes systemd's `%b` as `--boot-id`) |
| | str | `scope`: scope directory as capture opened it, e.g. `/sys/fs/cgroup` |
| | u16 | `n_bash` |
| | n_bash × bash | one entry per `--bash` flag, in flag order, then one per replaced binary hooked since (below) |

Each bash entry:

| Type | Field |
|---|---|
| u8 | `status`: 0 hooked, 1 missing symbols, 2 error, 3 duplicate (same `dev`/`ino` as an earlier entry; not hooked again) |
| u8 | `symbols`: bit 0 `readline`, bit 1 `read_command` hooked. Both or neither: a binary is hooked only if both attach |
| u32 | `dev_major` |
| u32 | `dev_minor` |
| u64 | `ino` |
| str | `path` as given |
| str | `resolved`: absolute path after symlinks |
| str | `error`: empty when hooked; otherwise at most 256 bytes, no command text |

### `ack` (type 2)

| Offset | Type | Field |
|---|---|---|
| 0 | 4 bytes | magic `RGCP` |
| 4 | u16 | `proto`: the version the agent speaks, must be 1 |
| 6 | u16 | reserved, 0 |

### `exec` (type 3)

One successful `execve`/`execveat` (`tp_btf/sched_process_exec`) in scope.

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `ts` |
| 8 | u64 | `start_ns` |
| 16 | u64 | `parent_start_ns`: `start_ns` of the real parent (pairs with `ppid`) |
| 24 | u64 | `cgroup_id` |
| 32 | u64 | `ino`: inode of the executed file |
| 40 | u32 | `pid` (equals `tgid` after exec) |
| 44 | u32 | `tgid` |
| 48 | u32 | `ppid`: real parent's tgid |
| 52 | u32 | `ns_tgid`: tgid in the process's own innermost pid namespace (the pid a container sees) |
| 56 | u32 | `ns_sid`: session id, read in the session leader's innermost pid namespace |
| 60 | u32 | `uid`: real uid, in the initial user namespace |
| 64 | u32 | `loginuid` (4294967295 = unset, e.g. `docker exec`, or a kernel without `CONFIG_AUDITSYSCALL`) |
| 68 | u32 | `mnt_ns`: mount namespace inode number |
| 72 | u32 | `dev_major` of the executed file's filesystem |
| 76 | u32 | `dev_minor` |
| 80 | u32 | `argc` from the kernel. It may be larger than the number of arguments in `argv` when truncated |
| 84 | u32 | flags (below) |
| 88 | str | `path`: resolved path of the executed file (`bpf_d_path` from `fentry/security_file_open`), relative to the process's root (a container sees its own paths). Empty when `path_missing` |
| | str | `filename`: the path passed to `execve` (may be relative or `/dev/fd/N`) |
| | str | `interp`: `bprm->interp`. Equals `filename` unless a `#!` script or `binfmt_misc` rewrote it; empty when unreadable |
| | str | `dentry`: name of the executed file (for `/usr/bin/sh` → dash, `dash`) |
| | blob | `argv`: the raw argument area, at most 16384 bytes (`MaxArgv`). Each argument ends with a NUL; the last one may be cut and have no NUL when `argv_truncated`. Length 0 when unreadable |

The executed file (`path`, `dev`, `ino`, `dentry`) is the one finally run. For a `#!` script that is the interpreter.

Flags:

| Bit | Name | Meaning |
|---|---|---|
| 0 | `has_tty` | the process has a controlling terminal |
| 1 | `argv_truncated` | the argument area was over 16384 bytes and `argv` holds its first 16384 |
| 2 | `path_missing` | no resolved path; `path` is empty |
| 3 | `path_truncated` | `path` did not fit 511 bytes (`ENAMETOOLONG`); `path_missing` is also set |
| 4 | `filename_truncated` | `filename` cut at 511 bytes |
| 5 | `interp_truncated` | `interp` cut at 511 bytes |
| 6 | `dentry_truncated` | `dentry` cut at 255 bytes |

Splitting `argv` (as `SplitArgv` does): an empty blob gives `[]`. Otherwise drop one trailing NUL if present and split on NUL, keeping empty arguments: `a\0\0b\0` → `["a", "", "b"]`, and the truncated `bash\0-c\0ec` → `["bash", "-c", "ec"]`.

### `exit` (type 4)

A thread group leader exits (`tp_btf/sched_process_exit`, main thread only).

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `ts` |
| 8 | u64 | `start_ns` |
| 16 | u64 | `cgroup_id` |
| 24 | u32 | `pid` |
| 28 | u32 | `tgid` |
| 32 | u32 | `code`: exit status, 0-255 (`(exit_code >> 8) & 0xff`) |
| 36 | u32 | `signal`: terminating signal, 0 if none (`exit_code & 0x7f`) |
| 40 | u32 | flags: bit 0 `core_dumped` |

`exit` is reported for every in-scope process, exec'd or not. Fork-only children have an `exit` with no `exec`.

### `line` (type 5)

A non-NULL return of bash `readline()` (uretprobe) in a hooked bash binary: one physical line as edited, without its newline. EOF (Ctrl-D, NULL) sends nothing.

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `ts` |
| 8 | u64 | `start_ns` (of the bash process) |
| 16 | u64 | `cgroup_id` |
| 24 | u32 | `pid`: the thread |
| 28 | u32 | `tgid` |
| 32 | u32 | flags: bit 0 `has_tty`, bit 1 `truncated` (the line is 16384 bytes or longer and `text` holds the first 16384) |
| 36 | blob | `text`: at most 16384 bytes (`MaxLine`) |

`readline` also returns lines read by `read -e` and `select`. The agent filters those out (`architecture.md` section 3); capture does not.

### `boundary` (type 6)

A return of bash `read_command()` (uretprobe): bash has parsed one complete command, possibly spanning several `line`s (continuations, open quotes, heredocs).

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `ts` |
| 8 | u64 | `start_ns` |
| 16 | u64 | `cgroup_id` |
| 24 | u32 | `pid` |
| 28 | u32 | `tgid` |
| 32 | i32 | `ret`: `read_command`'s return value (0 = a command was read; nonzero on EOF or error) |
| 36 | u32 | reserved, 0 |

A typed command is the `line`s of one `tgid` since that tgid's previous `boundary`. Bash fed on a pipe or with `--noediting` produces boundaries without lines.

### `stats` (type 7)

Cumulative counters since capture started. Kernel counters are per-CPU maps summed over `ncpu` CPUs.

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `ts` (`CLOCK_BOOTTIME`, sampled in user space) |
| 8 | u16 | `ncpu`: possible CPUs summed over |
| 10 | u16 | `n` |
| 12 | n × (u16 `id`, u64 `value`) | 10 bytes each |

Readers keep unknown ids and name them `counter<id>`.

Counters 1-17 are kernel counters, summed per-CPU. A `_seen` counter counts calls of a program before the scope filter, host-wide for exec, exit and open, and in every hooked bash for line and boundary. An `_in_scope` counter counts calls that passed the scope filter and self-exclusion.

| id | name | meaning |
|---|---|---|
| 1 | `exec_seen` | exec events seen (before scope) |
| 2 | `exec_in_scope` | exec events in scope |
| 3 | `exit_seen` | leader exits seen |
| 4 | `exit_in_scope` | leader exits in scope |
| 5 | `line_seen` | `readline` returns, including NULL |
| 6 | `line_in_scope` | non-NULL `readline` returns in scope |
| 7 | `boundary_seen` | `read_command` returns |
| 8 | `boundary_in_scope` | `read_command` returns in scope |
| 9 | `open_exec_seen` | exec-opens of a file (`__FMODE_EXEC`; includes ld.so and script interpreters) |
| 10 | `open_exec_in_scope` | exec-opens in scope |
| 11 | `exec_ring_drops` | `exec` or `exit` records lost because the 8 MiB exec ring was full |
| 12 | `line_ring_drops` | `line` or `boundary` records lost because the 2 MiB line ring was full |
| 13 | `path_miss` | in-scope `exec` with no recorded path and not `ENAMETOOLONG` |
| 14 | `argv_truncated` | `exec` records with `argv_truncated` |
| 15 | `line_truncated` | `line` records with `truncated` |
| 16 | `self_excluded` | program calls dropped because the task is capture, the connected agent, or of the agent's uid in capture's pid and user namespace |
| 17 | `line_read_errors` | in-scope `readline` returns whose string could not be read (`bpf_probe_read_user_str` failed); no record is sent |

Counters 32-42 come from user space:

| id | name | meaning |
|---|---|---|
| 32 | `exec_ring_records` | samples read from the exec ring |
| 33 | `line_ring_records` | samples read from the line ring |
| 34 | `queue_drops` | frames dropped from the 16 MiB send queue when it is full (exec-ring frames first, oldest first) |
| 35 | `queue_bytes` | gauge: bytes queued now |
| 36 | `peer_rejected` | connections closed for a wrong peer uid |
| 37 | `busy_rejected` | connections closed because an agent was already connected |
| 38 | `send_errors` | failed writes to the agent (the frame goes back to the head of the queue; not a loss) |
| 39 | `decode_errors` | ring samples or records capture could not convert |
| 40 | `connections` | agents that completed the handshake |
| 41 | `handshake_errors` | handshakes that failed |
| 42 | `bash_hooked` | gauge: bash entries with status 0 |

On each stats tick capture also stats every `--bash` path again. When one resolves to a `dev`/`ino` it has not tried yet (a package upgrade replaced the binary), it hooks that file too and keeps the old hooks for shells still running the old one. The new entry is appended to the bash list of later `hello`s (at most 32 entries, 32 KiB) and logged; `bash_hooked` counts it. Lines typed in a shell of the new binary before that tick are missed.

Capture sends `stats` every `--stats-interval` (default 30 s) and once at shutdown. It logs the same counters, and only counters, to stderr as JSON.

### `heartbeat` (type 8)

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | `clock.boot_ns` |
| 8 | u64 | `clock.realtime_ns` |

Sent every 5 s. It goes through the same queue as records, so it may arrive late after a backlog, but its two clocks were sampled together and stay valid.

## Clocks

- Every `ts` and `start_ns` is `CLOCK_BOOTTIME` in nanoseconds: `bpf_ktime_get_boot_ns()` in BPF, `task->start_boottime` for start times, and `clock_gettime(CLOCK_BOOTTIME)` in user space. Boot time keeps counting through suspend, so all records share one clock.
- `hello` and `heartbeat` carry a pair `(boot_ns, realtime_ns)` sampled back to back. Wall time of an event is `realtime_ns + (ts − boot_ns)` using the latest pair. Re-anchoring on each heartbeat follows `CLOCK_REALTIME` steps (NTP).
- `boot_id` in `hello` scopes all boot-time values and host pids. After a reboot they restart.

## Ordering and delivery

- Capture reads two kernel rings: **exec** (`exec`, `exit`) and **line** (`line`, `boundary`). Each ring keeps its own order. Frames from the two rings are interleaved in the order capture reads them. **Order across rings is not guaranteed**: a typed `line` may arrive after the `exec` it caused. Order by `ts` where it matters.
- Capture batches nothing. Each kernel event becomes one frame, pushed onto a bounded in-memory FIFO (16 MiB of frames).
- While no agent is connected, capture keeps capturing into the queue. When the queue is full it drops the oldest `exec`/`exit` frames first; a new `exec`/`exit` frame never evicts a `line`, `boundary` or control frame, and only when none of the former is left does the oldest of the latter go. Every drop counts in `queue_drops`. Frames leave in the order they were queued. A frame whose write fails goes back to the head of the queue. The next agent receives the backlog after its `hello`.
- A frame whose write fails (`send_errors`) is sent again, whole, to the next agent; the agent discards the partial frame of the broken connection. Frames already written into the socket buffer but not read when the agent goes away are lost without a counter. There are no sequence numbers in v1, so the agent detects loss only from the ring and queue drop and decode error counters (`lost` in `capture_stats`); a frame sequence number in a later version would show the silent case.
- On SIGTERM or SIGINT capture stops reading the rings (samples still in them are lost), queues a final `stats`, and gives a connected agent up to 3 s to read the queue. With no agent connected it exits at once. It then detaches the programs and removes the socket.

## Scope and self-exclusion (in kernel)

- **Scope.** Every program first calls `bpf_current_task_under_cgroup` against a one-entry `CGROUP_ARRAY` that holds the scope directory. Events outside the subtree are counted in `_seen` and go no further. The scope is chosen as follows:
  - `--scope self`, the default: the cgroup capture runs in (`/proc/self/cgroup`, relative to its cgroup namespace). As a systemd service that is its own unit, so a real deployment passes `--lab-host` or an explicit scope.
  - `--scope cgroup:<path>`: `<path>` is absolute and clean, under `/sys/fs/cgroup`.
  - `--lab-host` with no `--scope`: the root cgroup, which means host-wide capture.
  - Capture refuses a scope that is not cgroup v2. It refuses the host's root cgroup (inode 1) unless `--lab-host` is given. In a container with a private cgroup namespace, `/sys/fs/cgroup` is the container's own cgroup, not inode 1, so `--scope cgroup:/` is allowed there. It also refuses a systemd slice (a last path component ending in `.slice`: `/user.slice`, `/system.slice`, `/user.slice/user-1000.slice`, `/machine.slice`) unless `--lab-host` is given, because a slice holds many units or a host's containers; a unit or container cgroup below one (`/system.slice/docker-<id>.scope`) is allowed.
- **Self-exclusion.** A BPF hash of up to 16 tgids, written by capture: its own tgid at load, and the connected agent's tgid from `SO_PEERCRED` while connected. These tgids are numbered in capture's pid namespace (`/proc/self/ns/pid`, whose inode number is in BPF read-only data). For each event, the program walks the task's `struct pid` levels, up to 8, for the level whose namespace has that inode, and looks up the tgid at that level. User space never needs the nesting level. Every task whose real uid is the agent's (`--agent-uid`; capture refuses 0) is excluded too, but only when its own (innermost) pid namespace and its user namespace are capture's (both inode numbers are in read-only data), so a container user with the same uid number stays in scope. Matches are counted in `self_excluded`, which stays local: the ingest schema has no field for it.
- `--dump-json` (debug) writes records as JSON lines to stdout instead of the socket. It needs an explicit `--scope cgroup:<path>` and no `--lab-host`.

## Versioning

- `proto` in `hello` and `ack` is the protocol version, 1 here. Capture speaks exactly one version and closes the connection if the `ack` names another.
- **Within v1** these changes are allowed:
  - new record `type` values (readers skip unknown types by `body_len`);
  - new counter ids;
  - new flag bits (readers ignore unknown ones);
  - new bash `status` values (readers treat them as an error).
- **Anything else needs v2**: a new or reordered field in an existing record, a changed bound, header or string encoding, or a changed meaning. A v1 decoder rejects trailing bytes, so appending a field is a breaking change.
- The kernel-to-capture structs in `sensor/bpf/capture.bpf.c` are not part of this protocol. They can change freely between capture builds.

## JSON rendering

Used by `--dump-json`, `capture-peek` and the `.json` fixtures:

- One object per frame, with `"type"` first (the record name), then the fields in the order of the tables above, with snake_case names as listed. Flag bits become booleans, and the `hello` and `heartbeat` clock pairs become a `clock` object.
- `exec.argv` is a list of strings, split as above. `line.text` is a string. Bytes that are not valid UTF-8 become U+FFFD (Go `encoding/json`).
- `stats.counters` is an object from counter name to value, with keys sorted. Unknown ids are named `counter<id>`.
- An unknown type renders as `{"type": "type<N>", "len": <body_len>}`.

## Golden fixtures

`sensor/testdata/proto/` holds one frame per file (`.bin`) and its JSON rendering (`.json`, one line with a newline). `go test ./internal/proto` checks them, and `-update` rewrites them.

| File | Content | `.bin` bytes |
|---|---|---|
| `hello` | v1, 2 bash entries (one hooked, one missing symbols) | 277 |
| `ack` | v1 | 16 |
| `exec` | `sh -c 'echo hi \| wc -c'` via `/usr/bin/sh` → dash, unset loginuid | 158 |
| `exec_truncated` | argv cut at 16384 (no final NUL), `has_tty`, `path_missing` + `path_truncated`, `uid` 0 | 16522 |
| `exit` | killed by signal 15 | 52 |
| `line` | `echo cont \` with `has_tty` | 59 |
| `boundary` | `ret` 0 | 48 |
| `stats` | 6 counters, `ncpu` 20 | 80 |
| `heartbeat` | clock pair | 24 |
| `mixed.bin` / `mixed.jsonl` | the stream hello, exec, line, line, boundary, exec_truncated, exit, heartbeat, stats, concatenated (no ack) | 17279 |
