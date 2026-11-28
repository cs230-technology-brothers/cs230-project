# ROGUE prototype architecture

ROGUE (**R**ecognizing **O**perators vs. **G**enerative agents on **U**nix **E**ndpoints) is the lab prototype around the authorship classifier: an eBPF sensor on lab hosts captures shell commands, redacts them on the host and ships them to a web application, which scores the sessions with a pinned model release and raises alerts on likely AI-agent activity. The codename and the packages are `rogue_*`.

Status: partly built. The repository implements the server (`src/rogue_server/`), the web UI (`web/`), the compose stack (`deploy/`) and the eBPF sensor with its tooling (`sensor/`, `src/rogue_sensor/`, `deploy/lab/`, the `just sensor-*`, `lab-*`, `replay`, `stack-replay` and `stack-demo` recipes; wire format in [capture-proto.md](capture-proto.md)). Each section below opens with a status line: **built** (described in the present tense) or **planned** (not implemented yet). Where a section mixes them, the sentence says which. Rationale for each major choice is in the decision records (ADRs), which this document links instead of repeating. Related: [PRODUCT.md](PRODUCT.md) (product context), [DESIGN.md](DESIGN.md) (design system), [docs/model.md](../model.md) (the model and its limits), [docs/usage.md](../usage.md) (serving API), [docs/releases.md](../releases.md) (pinned releases).

| ADR | Decision |
|---|---|
| [0001](adr/0001-compose-first-cloud-portable.md) | Compose first, cloud-portable by construction |
| [0002](adr/0002-sensor-toolchain.md) | Sensor toolchain: privileged Go and eBPF capture, unprivileged Python agent |
| [0003](adr/0003-on-host-redaction-parity.md) | On-host redaction with train/serve parity |
| [0004](adr/0004-datastore-and-jobs.md) | Postgres as system of record and job queue |
| [0005](adr/0005-authentication.md) | Host tokens and analyst accounts |
| [0006](adr/0006-model-serving.md) | Model serving, session aggregation, calibration |

## 1. Summary, goals and non-goals

Status: goals describe the whole prototype. The server, UI, capture and host-redaction goals are built; the measurement goal is planned (section 12).

**Goals**

- Detect AI-agent activity on a Linux lab host from the command text alone, at the session level, and show an analyst why a session alerted and how sure the model is.
- Score only text that matches the training text: interactive lines typed into a shell, and the command string an agent hands to `sh -c` / `bash -c` / `dash -c` / `zsh -c`, after known harness wrappers are unwrapped (section 5).
- Keep capture-path metadata (TTY, process tree, harness names) out of the model. It may drive a separate heuristic signal in the UI.
- Redact on the host before anything leaves it, with the training scrubber, so train and serve text match.
- Run first as a docker compose stack on one host, and move to AWS or GCP without application changes.
- Measure the prototype honestly (section 12): capture fidelity, session-level precision and recall, time to detection, false alerts per host-hour.

**Non-goals**

- Personal or production machines. The sensor runs on lab VMs and lab containers only.
- Enforcement. ROGUE alerts; it does not block or kill anything.
- Real-time scoring. The worker batches; seconds to minutes of latency is accepted.
- Capture of non-bash interactive shells, direct `execve` without a shell and `python -c` (section 3 lists the gaps).
- High availability, multi-tenancy, SSO (reserved in the schema, ADR 0005) and a webhook outbox in v1.
- A claim that the model is validated against real lab humans. Calibration is provisional until labelled lab sessions exist (section 5).

## 2. System overview

Status: the server side of the diagram (`proxy`, `web`, `api`, Postgres, `worker`, `notifier`, `models`, the model volume) is built. So are the lab VM box (eBPF programs, `rogue-capture`, `rogue-agent`, `spool.db`) and the replay client (the compose `replay` service, `dev` profile). The worker's export duty is planned (section 10), and the diagram omits the `notifier` service (email, section 8).

```mermaid
flowchart LR
  subgraph lab[Lab VM, never personal or production]
    K[eBPF programs] --> C[rogue-capture<br/>CAP_BPF + CAP_PERFMON<br/>no network, no disk]
    C -->|unix socket 0660, SO_PEERCRED, raw text in memory| AG[rogue-agent<br/>no capabilities<br/>sessionize, redact, spool]
    AG --> SP[(spool.db<br/>redacted only)]
  end
  AG -->|HTTPS, host token rgh_| PX
  RP[replay client<br/>compose dev profile] -->|same ingest API| PX
  AN[analyst browser] -->|HTTPS, session cookie| PX
  subgraph stack[compose stack, or managed services in the cloud]
    PX[proxy: Caddy / ALB]
    WEB[web: static SPA]
    API[api: FastAPI]
    DB[(Postgres<br/>events, jobs, scores, alerts)]
    WK[worker: scorer, alerts,<br/>retention, export]
    MC[(model-cache)]
  end
  PX --> WEB
  PX -->|/api/*| API
  API <--> DB
  WK <-->|claim jobs, write scores| DB
  MC -->|read-only| WK
  GH[GitHub release] -.->|models job, GH_TOKEN| MC
```

| Component | Where | Role |
|---|---|---|
| `rogue-capture` | lab VM, privileged | eBPF capture; ships raw records to the agent over a local socket |
| `rogue-agent` | lab VM, unprivileged | joins lines, finds `sh -c`, groups sessions, redacts, spools, ships |
| replay client | compose `dev` profile | the agent's code without the socket reader; replays recorded sessions |
| `api` | compose, `rogue_server` | ingest and analyst API, auth, re-scrub, enqueue jobs |
| `worker` | compose, `rogue_server` | scoring with the pinned release, session statistics, alerts, retention; export is planned |
| `notifier` | compose, `rogue_server` | email notifications for alert rules (section 8) |
| `db` | compose | Postgres: the only datastore and the job queue |
| `models` | compose, one-shot | fetches the pinned release into the model volume |
| `proxy` (`rogue-web` image, holds the static SPA) | compose | plain HTTP, static SPA, `/api/*` routing, Host check |

**Data flow.**

1. The agent posts redacted batches; the server accepts them from any client that follows the contract (section 4). `api` authenticates the host token, enforces limits, validates, re-scrubs every string and, in one transaction, upserts sessions, inserts events (resolving `nested_in`, section 3), writes the `unscored` score rows of events that cannot be scored, and enqueues one `score_session` job per touched session.
2. `worker` claims jobs, unwraps harness wrappers from `shell_c` events (rule table, section 5), splits each event with `split_commands`, builds model text with `clean(text, release.config)`, scores `typed_line` and `shell_c` units, recomputes session statistics and writes scores, session scores and alerts.
3. The SPA polls the analyst API. `exec` events and capture context feed only the separate heuristic.

**Trust boundaries**

| Boundary | Crossing | Control |
|---|---|---|
| Host kernel to `rogue-capture` | BPF ring buffers | fixed-size structs, bounded parsing |
| `rogue-capture` to `rogue-agent` | Unix socket (0660, group `rogue`), owned by capture | privilege split; capture serves only the agent uid (`SO_PEERCRED`) and only capture can bind the path; raw text only in memory; capture never touches the network |
| Host to server | HTTPS, public network or lab LAN | TLS, per-host bearer token, host-side redaction, limits |
| Server `api` / `worker` to Postgres | private network | `backend` network is `internal: true`; parameterized SQL only; separate DB roles (section 5) |
| Worker to model | read-only volume | the worker verifies every extracted file against a per-file SHA256 manifest before loading anything and never unpickles (section 5); no egress |
| Browser to server | HTTPS | server-side session cookie, CSRF, CSP, role checks |

Captured text is attacker-controlled at every crossing: a user, or an agent, chooses what the command says.

## 3. Endpoint sensor

Status: **built** (`sensor/`, `src/rogue_sensor/`, `deploy/lab/`), except where a sentence says planned: the Vagrant or cloud-init VM provisioning, the `lab-up`, `lab-enroll` and `lab-fidelity` recipes, the optional sensor container image, and the overhead measurement on a lab VM. The sensor has been run only in lab-host containers on the developer machine. The server side of the sensor, the enrollment API, the `/ingest/config` endpoint, the Add host dialog and the package list (`GET /api/v1/sensor/package`), is built too. Toolchain and the split by privilege: [ADR 0002](adr/0002-sensor-toolchain.md). Redaction parity: [ADR 0003](adr/0003-on-host-redaction-parity.md). The sensor is never in the default compose stack.

```mermaid
flowchart LR
  subgraph host[Lab VM]
    P1[tp_btf sched_process_exec / exit] --> RB1[ring: exec]
    P4[fentry security_file_open: exec path] --> P1
    P2[uretprobe.multi bash readline] --> RB2[ring: line]
    P3[uretprobe.multi bash read_command] --> RB2
    RB1 --> CAP[rogue-capture, Go]
    RB2 --> CAP
    CAP -->|socket| AG[rogue-agent, Python]
    AG --> SP[(spool.db, 0600)]
  end
  AG -->|POST /api/v1/ingest/batches| SRV[rogue_server]
```

### Capture

| Captured unit | How | `kind` | Scored? |
|---|---|---|---|
| Interactive line typed into bash | uretprobe on `readline` (line as edited: tab completion applied, up-arrow recall included, `!!` not expanded); lines read by `read -e` or `select` discarded by a completeness rule (below) | `typed_line` | yes |
| String passed to `sh -c` / `bash -c` / `dash -c` / `zsh -c` | argv parsed in the agent from the `execve` record, only if the exec'd binary is a shell (below); clustered options (`-lc`), `-c` anywhere among options, `-o`, `--rcfile`, `--` | `shell_c` | yes |
| Any other successful `execve` | `sched_process_exec`; text is `shlex.join(argv)`, scrubbed as one string | `exec` | never; context and heuristic only |

- **Command boundary.** A uretprobe on bash's exported `read_command` marks the end of a command. The agent joins the `readline` lines since the last boundary with `\n`, so continuations (`\`, `|`, `&&`), open quotes and heredocs become one `typed_line`, as `split_commands` joins them. A multi-line compound command (`for`, `if`, a function body) is also one `typed_line`, but `split_commands` splits it by line. The server therefore splits again before scoring (section 5), so serving text matches the training units.
- **Stale lines.** Lines read by `read -e` or `select`, and a continuation abandoned with Ctrl-C, have no boundary of their own and land in front of the next command. Proto v1 carries no prompt, so the agent replays bash's rule instead: a command ends at the first line where it is complete, so a complete prefix followed by more lines is discarded (counted as `lines_discarded`), and if the rest is still incomplete the shortest complete suffix is kept. `lab-agent-check` checks that a `read -e` answer never reaches the server.
- **Shell identity.** Resolved per mount namespace, never by `argv[0]` or `comm`. For each exec, capture ships `mnt_ns` (the mount namespace inode number), the exec'd file's `dev` and `ino`, its resolved `path` in that namespace (`bpf_d_path` in `fentry/security_file_open`, keyed by `struct file`, because the ELF interpreter is exec-opened too) and argv; the agent derives the `applet` as busybox does: `basename(argv[0])`, or `argv[1]` when that is `busybox` (M0 spike: [spikes/m0.md](spikes/m0.md)). The agent learns a shell when `path` is `bash`, `dash`, `sh` or `zsh` under `/bin`, `/usr/bin` or `/usr/local/bin`, and caches the verdict per `(mnt_ns, dev, ino)` (bounded LRU). A later exec of the same file under another name (symlink, hardlink, rename) in that mount namespace is a shell too (nothing is learnt before the first canonical exec: the units' private mount namespaces cannot name the captured ones), a copy has a new inode, and `exec -a` and `prctl(PR_SET_NAME)` change neither. **Busybox** applets share one inode, so an exec whose resolved path is `busybox` is a shell only when `applet` is `sh`, `ash` or `bash`, and the cache key adds the applet; with the argv rule `busybox sh -c` is recognized too. The agent sets `is_shell` on `exec` events and parses `-c` only for shells. `zsh -c` is a shell and is scored like `sh -c`; typed lines in an interactive zsh are not captured (gap table). ksh is not on the list. Residual risk: section 9; open question 27.
- **Nested units.** Only a `shell_c` can be nested; a `typed_line` never is, so lines typed in a subshell (a human typed `bash`) are scored. `exec` and `shell_c` events carry `cause` = `{seq, session_id?}`: the event that caused their process (a typed line, a `shell_c`, or the `exec` of the parent). `session_id` defaults to the event's own session and differs when anchoring splits parent and child (section 4). A `shell_c` is nested, and not scored, only if its cause chain reaches a scored unit through shell execs (`is_shell`) only: `bash -c "bash -c 'ls'"`, or a typed `bash -c '…'`. A non-shell process in between breaks the chain, so when a human types `claude`, each `bash -c` that `claude` or its tools spawn is scored. An unknown cause (a dropped or rate-limited parent) never nests: the unit is scored and the miss is counted (section 4). `api` resolves this at ingest into `events.nested_in`.
- **Every non-nested `-c` is scored, in human sessions too.** The rule above does not know who started the shell, so a `-c` string whose cause is a non-shell process is a scored unit wherever it comes from: `su -c`, `sudo sh -c`, `ssh host 'cmd'` (sshd runs the login shell with `-c`), cron and systemd `ExecStart=sh -c`, `xargs sh -c`, make recipes, `script(1)` (it starts `$SHELL -c`), git hooks and editors. These strings are mostly not typed at a prompt and may score as AI; analysts read them as such, and the evaluation counts them as their own unit class. The lab checks start their interactive bash with a python `pty.spawn` driver, not `script -qfc`, so the harness itself adds no scored `-c`.
- **Containers.** `exec` and `sh -c` are captured in every PID namespace, and shell identity is per mount namespace, so a container's own `/bin/sh` is learnt on its first exec. Typed lines in `docker exec -it c bash` are a v1 gap: the readline uprobe attaches to the host bash inode only, and attaching to per-container bash binaries would need `CAP_SYS_PTRACE`, which the sensor does not take in v1 (section 14, question 3). Containers on lab hosts therefore get `sh -c` capture and `exec` context only. A uprobe attached through a container path fires in every container sharing that image layer (overlayfs maps them to one inode; M0), so any future container attach needs a per-event cgroup check. `docker exec` sessions have `loginuid` unset.
- **TTY is not a human signal.** Harnesses that drive an interactive bash on a pty (tmux `send-keys`, pexpect) give `typed_line` with `has_tty=true`. That is one more reason TTY never enters the model.
- **Back-pressure.** There are two ring buffers: `exec` (8 MiB: execs and exits) and `line` (2 MiB: readline lines and boundaries), so an exec flood cannot crowd out typed lines in the kernel. Behind them, capture's 16 MiB send queue evicts exec-ring frames first: when it is full, the oldest exec or exit frame goes, a new exec frame never evicts a line, boundary or control frame (it is dropped instead), and only when no exec frame is left does the oldest line-ring frame go. So neither an exec flood nor a slow agent pushes out typed lines and boundaries. A frame whose write to the agent fails is put back at the head for the next connection. Capture cannot tell a shell exec from any other exec, because shell identity is learnt in the agent, so a flood of execs can crowd out `shell_c` execs too. Context execs are rate-limited per session in the agent; scored units are never sampled. Ring drops are counted per CPU, and send-queue drops are counted too (counters in [capture-proto.md](capture-proto.md)). The agent ships them as `capture_stats`.

**Gaps.** They are documented and counted, never silently scored.

| Gap | Consequence | Visible as |
|---|---|---|
| zsh (ZLE), fish, interactive dash/ash/busybox | typed lines missing; their `-c` is still captured for dash and zsh | `exec` only; no unit |
| bash with `--noediting`, or bash fed on a stdin pipe (decided: not scored in v1, context only; revisit later) | `read_command` fires with no readline line | `commands_without_text` counter |
| Direct `execve` of argv lists, `python -c`, `bash script.sh`, `bash -s` | never scored | `exec` only |
| A copied bash (new inode, non-canonical path), `LD_PRELOAD` readline shims | no probe attached, `-c` not recognized | heuristic: bash-like exec from an unexpected path |
| `exec -a`, `prctl` comm rename, a symlink, hardlink or rename of a known shell | still captured: identity is `(mnt_ns, dev, ino)` (`lab-capture-check` checks it) | none |
| A hardlink or rename of a shell run before that shell ran once by its canonical path in the same mount namespace | `-c` not recognized until then | `exec` only |
| A bash binary replaced in place (a package upgrade) | new shells run a new inode; capture hooks it on its next stats tick (default 30 s), so lines typed in a new shell before that are missed | `bash_hooked` gauge; a capture log line |
| Typed lines inside containers | not captured in v1 (no `CAP_SYS_PTRACE`); containers get `sh -c` capture only | none; documented |
| Event flood to fill the spool | whole pending batches dropped first (oldest first), then the oldest unbatched events | `dropped` counter |

**Harness wrappers.** Some agents wrap each command in a shell snapshot or an `eval` and a `pwd` write. The training text never had that wrapper, and it is a giveaway the model could latch onto. The sensor ships the `shell_c` string as captured (redacted); the server unwraps known wrappers before scoring and scores the inner command, and the raw string stays context only (section 5, [ADR 0006](adr/0006-model-serving.md)).

### Session model

- **Anchor.** Each event belongs to an anchor process. With a TTY: the session leader of the shell's `sid` (ssh login, console, tmux pane). Without a TTY: the topmost ancestor with the same `loginuid` below a service boundary (pid 1, `systemd --user`, `sshd` session, `containerd-shim`, `cron`), which is typically the harness. The process tree only groups events; it never enters the text.
- **Segments.** A session closes on anchor exit (`end_reason=exit`), after 30 minutes without a scored unit (`idle`) or at 24 hours or 10,000 events (`rotate`). The next event opens a new segment whose `parent_session_id` points to the previous one.
- **`session_id`** = `uuid5(host_id, f"{boot_id}:{anchor_tgid}:{anchor_start_ns}:{segment}")`. It is deterministic, so an agent restart rebuilds the same ids from the process and session state in the spool (no `/proc` scan), and idempotency on `(host_id, session_id, seq)` survives crashes. `seq` is per session, monotonic, persisted in the spool. Process identity everywhere is (tgid, start time), which survives pid reuse.

### Transport

- **Spool.** SQLite (WAL) at `/var/lib/rogue/spool.db`, directory 0700 and file 0600, holding redacted text only. Capped at 128 MiB or 500k events (stored batches count too), checked on every insert that could cross the cap and swept every minute: when full, whole pending batches go first, oldest first (they hold the oldest events), then the oldest unbatched events, all counted in `dropped`. Unsent data older than 7 days is dropped and counted. A batch the server rejects with 400, 413, 415 or 422 moves to a `quarantine` table (redacted text only) capped at 20 batches or 8 MiB and deleted after 7 days; its counters stay.
- **Batching.** Flush at 500 events, 256 KiB or 5 s. A formed batch is stored with its `batch_id` and bytes, so a retry is byte-identical. It is deleted on 200 or 202. One batch is in flight per host, to keep order.
- **Retry.** Exponential backoff with full jitter, 1 s base, 300 s cap; `Retry-After` wins when present.
- **Heartbeat.** An empty `sessions: []` batch every 60 s.
- **TLS.** Python `ssl` with `cafile=/etc/rogue/ca.pem`, TLS 1.2 or newer, hostname verification on, no HTTP fallback, no proxy. The compose stack serves plain HTTP, so a TLS front must supply the certificate (section 14, question 28); its CA goes into `ca.pem`, and its SAN must cover the name or address the lab VMs use. In the cloud the system trust store applies, with an optional SPKI pin.
- **Clock.** Events use `bpf_ktime_get_boot_ns()`, mapped to wall time with an offset re-sampled every 60 s. The server stores `received_at` and flags a host whose `|received_at − sent_at|` exceeds 120 s. Lab VMs run chrony.

### Packaging

- Repo: `sensor/` (BPF C and Go, a static binary; arm64 only for now, see Package), `sensor/package/` (the package build, `install.sh`, `uninstall.sh`, systemd units, launcher, README), `src/rogue_sensor/` (agent, CLI, replay client, selftest). The agent is stdlib-only and imports `rogue_data.scrub` only (no pyarrow, pandas or torch).
- **Package** (changed in M3, 2026-10-26): one self-contained tarball, `rogue-sensor-<version>-linux-<arch>.tar.gz`, built in Docker by `just sensor-package` into `dist/sensor/`, which then holds only this build and its `SHA256SUMS` (older tarballs are deleted). It packs tracked files only (`git archive`), never the working tree. `<version>` is pyproject's version plus `+g<commit>`; when the package inputs have uncommitted or untracked changes the build is refused, unless `ROGUE_SENSOR_DIRTY=1` forces a `.dirty` build of the tracked changes (`git stash create`). It holds `bin/rogue-capture`, a pinned [python-build-standalone](https://github.com/astral-sh/python-build-standalone) CPython 3.13 (`sensor/package/python.lock`: URL and SHA256, verified at every build; Tk, IDLE, pip, tests and headers dropped), the agent as a plain package directory (`lib/rogue_sensor`, `lib/rogue_data/{__init__,scrub}.py`, put on the bundled Python's path by a `.pth`), the units, `install.sh`, `uninstall.sh`, a README and `VERSION` (package version, commit, `capture_proto`, `scrubber_version`, Python). About 13 MB. The build is deterministic for a commit (sorted entries, `SOURCE_DATE_EPOCH` mtimes, owner 0:0, `gzip -n`, no bytecode: `marshal` output varies between runs) and smoke-tests the bundled scrubber on a canary before packing. arm64 only for now (`bpf/vmlinux.h` is the build machine's); amd64 needs its own Python pin and BTF header.
- **User flow** (root on the lab host; the server's Add host dialog prints it with the server URL, and the api serves the files read-only at `/downloads/sensor/<file>` behind Caddy, never following a symlink, section 8):

  ```sh
  curl -f -O <server>/downloads/sensor/SHA256SUMS -O <server>/downloads/sensor/rogue-sensor-<version>-linux-arm64.tar.gz
  sha256sum -c --ignore-missing SHA256SUMS
  tar xzf rogue-sensor-<version>-linux-arm64.tar.gz
  sudo ./rogue-sensor-<version>/install.sh            # --lab-host for host-wide capture on a lab VM; --allow-insecure-http for http://proxy:8080 in the lab compose network
  sudo rogue-sensor enroll --server <server>         # token asked without echo, or --token-stdin
  sudo rogue-sensor status
  ```

  `install.sh` checks root, arch, kernel ≥ 6.6, BTF, cgroup v2 and systemd; creates the system users `rogue` and `rogue-capture` (in group `rogue`) and records them with their ids in `/etc/rogue/accounts`, refusing to run when one of these accounts exists without that record (capture would exclude its uid in-kernel and uninstall would kill and delete it); swaps a fresh root-owned `/opt/rogue` in; links `/usr/local/bin/rogue-sensor`; writes `/etc/rogue/sensor.toml` (root:rogue 0640, kept on upgrade) and the units, which it neither enables nor starts (an upgrade restarts running ones). It is idempotent. `enroll`, as root, checks `<server>/healthz` before spending the one-time token, then runs the enrollment as `rogue` with the token on the child's stdin (never argv; stored only as the host token in `/var/lib/rogue/host.json`, 0600, with the server URL). It writes the agent's `IPAddressAllow` drop-in (`rogue-agent.service.d/20-server.conf`: the server's resolved addresses and the DNS resolvers; `start` and `restart` rewrite it), enables and starts both units, waits for the agent to connect and runs `selftest`; `--no-service` enrolls only (for `lab-agent-check`). The CLI also has `start`, `stop`, `restart`, `status [--json]`, `selftest`, and `uninstall [--yes]` (runs `/opt/rogue/uninstall.sh`: stops and removes the units and drop-ins, `/opt/rogue`, `/etc/rogue`, the state directory (`/var/lib/rogue` and a `state_dir` from `sensor.toml` when it is a real directory owned by `rogue`) with the spool and token, the link and both users if install.sh recorded them; the host stays on the server, to be revoked there).
- Settings: `/etc/rogue/sensor.toml`: `scope`, `lab_host` (read by `rogue-capture --config`), `server`, `ca_file`, `socket`, `state_dir`, `allow_insecure_http` (read by the agent; the enrolled server URL lives in `host.json`). install.sh writes `scope = "cgroup:/"`: the visible cgroup root, which is the container itself in a container with a private cgroup namespace, and the host root on a VM, which capture refuses unless `lab_host = true`. It sets the two opt-ins, `lab_host` and `allow_insecure_http`, from its flags on every run, so a re-install without a flag turns it off.
- **Plain http.** The agent and the CLI accept `http://` only for a loopback server, or for any host when `allow_insecure_http = true` (`install.sh --allow-insecure-http`; `--allow-insecure-http` on `enroll --no-service`, `agent run` and `selftest`). That opt-in is for lab hosts on the dev stack's compose network (`http://proxy:8080`), where the token and text never leave the machine; a single-label name like `proxy` is otherwise resolved through the resolv.conf search domains, so no host name is trusted by default. Root `enroll` refuses the flag unless the config has the key, because the service reads only the config.
- systemd: `rogue-capture.service` (`User=rogue-capture`, `RuntimeDirectory=rogue`, mode 0750) listens on `/run/rogue/capture.sock`. The socket is mode 0660 in group `rogue`, and `rogue-capture` is a member of that group. `rogue-agent.service` (`User=rogue`) runs after it and connects; it reconnects with backoff. Capture serves one connection at a time and only to the `SO_PEERCRED` uid given by `--agent-uid rogue`. Only root or `rogue-capture` can bind in that directory, so no other local process can pose as capture and inject `typed_line`s. While no agent is connected, capture keeps capturing into a bounded queue. Wire format: [capture-proto.md](capture-proto.md). Both units are hardened (section 9).
- **Scope and self-exclusion** are enforced in the kernel by every program (details in [capture-proto.md](capture-proto.md), "Scope and self-exclusion in kernel"):
  - The scope is a cgroup v2 subtree: `--scope self` (the default, capture's own cgroup) or `--scope cgroup:<path>`.
  - Host-wide capture on a lab VM needs `--lab-host`, the only flag that allows the root cgroup.
  - A BPF tgid set excludes capture itself and the connected agent, matched in capture's pid namespace, so the agent's activity never loops back.
  - Every task whose real uid is the agent's (`--agent-uid rogue`) and that runs in capture's own pid and user namespace is excluded too (M3), so the CLI's own work as `rogue` (enroll, selftest, status) is never captured, while a container user with the same uid number (999 in the postgres image) stays in scope. `uninstall.sh` likewise kills leftover `rogue` processes only in the host's pid and user namespace. Capture refuses uid 0. Commands an admin runs as root, `sudo rogue-sensor …` included, are captured.
  - `--dump-json` (debug, lab only) prints records instead and needs an explicit non-root `--scope`.
- Token storage: the host token and the cached `/ingest/config` live in `/var/lib/rogue/` (the agent's state directory, with the spool): directory 0700, files 0600, owned by `rogue`, so the agent can rewrite them on rotation. Accepted for the lab: the threat is other non-root users, and root can read anything anyway. systemd `LoadCredential=` with a root-run rotation is a later hardening option (section 14, question 4).
- Planned: an optional container image for lab VMs, run with `--pid=host`, `--cap-add BPF --cap-add PERFMON` and a custom seccomp profile.
- Lab provisioning (planned: Vagrant for libvirt or cloud-init for multipass): Ubuntu 24.04 and Debian 12 VMs, chrony and no swap, copy `ca.pem`, then the user flow above with `install.sh --lab-host` and the token on stdin. The bundled Python means the distro's `python3` (3.12 on Ubuntu 24.04, 3.11 on Debian 12) is never used. Kernel floor 6.6 with BTF (`uprobe_multi`, so uprobes need no `perf_event_open`; M0); Debian 12 VMs use the bookworm-backports kernel.
- Developer-machine testing: `deploy/lab/` also has systemd lab-host containers (`just lab-host-up [ubuntu|debian]`, `lab-shell`, `lab-host-down`) with `CAP_BPF` + `CAP_PERFMON` only; capture there is scoped in-kernel to the container's cgroup (`bpf_current_task_under_cgroup`), a capture flag that stays off on lab VMs.
- `just` recipes: `sensor-build`, `sensor-test`, `sensor-lint`, `sensor-format`, `replay` (planned for lab VMs: `lab-up`, `lab-enroll`, `lab-fidelity`). For the developer machine there are also `lab-host-up`, `lab-host-down`, `lab-shell`, `lab-capture` (run `rogue-capture` in a lab host), `lab-capture-check` (the M0 capture matrix against `rogue-capture`, in and out of scope and through the socket) `lab-agent-check` (capture plus the Python agent enrolled against the dev stack: typed and `bash -c` units, nesting, causes, scores, quarantine and a redaction canary on the server and in the spool), `sensor-package`, `lab-install` (the user flow above in a fresh lab host: download from `/downloads/sensor/`, or `docker cp` when the server does not list the package; checksum, unpack, `install.sh --allow-insecure-http`, enroll with a new host's token piped from `rogue_server.admin create-host`, status) and `lab-install-check` (typed and `bash -c` units with a redaction canary on the server, in the sensor's files and in the journal; the agent uid excluded; no duplicate events after restarting both units; nothing left after `uninstall --yes`; the host revoked). Every `docker exec` into a lab host is in scope, so it shows up as a session of its own. `lab-agent-env` prepares a lab host for a live AI agent: after `lab-install` it adds the user `dev`, a fixture project and `lab-harness.service` (`deploy/lab/lab_harness.py`), one long-lived process that runs each `docker exec rogue-lab-<distro> lab-run '<cmd>'` as a direct child `bash -c <cmd>`, like a real harness. The `-c` string is the command unchanged (the cwd is carried by a `BASH_ENV` EXIT trap, outside the scored text), so all of an agent's commands form one session of `shell_c` units, and each `lab-run` call is a context-only session. `deploy/lab/session-report.sh <distro>` prints each session's units, scores, trace and alert.

## 4. Ingest contract (v1)

Status: **built** on the server (`src/rogue_server/api/ingest/`) and in the sensor and the replay client (`src/rogue_sensor/client.py`, `build.py`), which send these requests and are tested against the server's own request models (`tests/sensor/test_ingest_conformance.py`); the server also accepts hand-made batches from a development host (`ROGUE_DEV_ENROLL_TOKEN`, section 8).

One contract for the sensor, the replay client and the server. Breaking changes go to `/api/v1` successors (`/api/v2`).

### Routes

| Route | Auth | Purpose |
|---|---|---|
| `POST /api/v1/ingest/enroll` | enrollment token `rge_…` (Bearer) | exchange for a host token; body `{sensor_version}`; returns `{host_id, host_token, expires_at, rotate_after}`; the only recovery from a `401` |
| `POST /api/v1/ingest/batches` | host token `rgh_…` | the batch below |
| `POST /api/v1/ingest/token/rotate` | host token | body `{rotation_id}`; returns a new token; the old one stays valid for a grace period. A retry with the same `rotation_id` is allowed (crash recovery); any other rotation from it, or any use of it after its successor was used, counts as theft (ADR 0005) |
| `GET /api/v1/ingest/config` | host token | `{limits, scrubber_version, name_hmac_key, server_time}`; the sensor reads it at start and after each rotation, and caches it 0600 beside the token |

Ingest routes ignore cookies; analyst routes reject bearer tokens (section 7).

### Request

Gzip bodies carry `Content-Encoding: gzip`. Timestamps are RFC 3339 UTC with microseconds. `text` is UTF-8 with invalid bytes replaced by U+FFFD (a literal typed `\x41` stays distinct) and NULs dropped on the host. Order comes from `seq`, never `ts`. The scrubber version below is illustrative.

```json
{
  "host_id": "5b7d3a0e-6f0c-4a49-9d57-0a1f2c8e9b11",
  "sensor_version": "0.1.0",
  "scrubber_version": "scrub-3f9a1c0d2b47",
  "batch_id": "0d6c1f52-7a0e-4c0b-8d5e-3f2a9b7c1e44",
  "sent_at": "2026-10-25T16:02:11.402133Z",
  "capture_stats": {"lost": 0, "dropped": 0, "truncated": 1, "commands_without_text": 2},
  "sessions": [
    {
      "session_id": "c2f3a8de-1b6a-5e0f-9a4d-7c58e1d0b2a6",
      "started_at": "2026-10-25T15:58:03.120044Z",
      "ended_at": null,
      "end_reason": null,
      "parent_session_id": null,
      "user": {"uid": 1000, "name_hmac": "9c1f0a3be27d44e1"},
      "context": {"has_tty": true, "anchor_comm": "sshd", "container": null},
      "events": [
        {"seq": 0, "ts": "2026-10-25T15:58:09.514002Z", "kind": "typed_line",
         "text": "cd /srv/app && git pull", "redactions": {}, "truncated": false,
         "context": {"pid": 4121, "ppid": 4102, "comm": "bash", "parent_comm": "sshd", "has_tty": true}},
        {"seq": 1, "ts": "2026-10-25T15:58:09.530871Z", "kind": "exec",
         "text": "git pull", "redactions": {}, "truncated": false, "cause": {"seq": 0}, "is_shell": false,
         "context": {"pid": 4133, "ppid": 4121, "comm": "git", "parent_comm": "bash", "has_tty": true}},
        {"seq": 2, "ts": "2026-10-25T15:58:41.007316Z", "kind": "typed_line",
         "text": "export AWS_ACCESS_KEY_ID=<REDACTED:aws_key>", "redactions": {"aws_key": 1}, "truncated": false,
         "context": {"pid": 4121, "ppid": 4102, "comm": "bash", "parent_comm": "sshd", "has_tty": true}}
      ]
    }
  ]
}
```

| Object | Fields |
|---|---|
| Batch | `host_id`, `sensor_version`, `scrubber_version`, `batch_id` (uuid), `sent_at`, `capture_stats`, `sessions` |
| `capture_stats` | cumulative counters: `lost` (ring-buffer reserve failures), `dropped` (spool drops plus rate-limited context execs), `truncated`, `commands_without_text` |
| Session | `session_id` (uuid5, section 3), `started_at`, `ended_at?`, `end_reason?` (`exit` \| `idle` \| `rotate`), `parent_session_id?`, `user: {uid, name_hmac}`, `context: {has_tty, anchor_comm, container?}`, `events` |
| Event | `seq`, `ts`, `kind` (`typed_line` \| `shell_c` \| `exec`), `text` (redacted), `redactions` (`{kind: count}`), `truncated`, `cause?` (`{seq, session_id?}`; `exec` and `shell_c` only, `session_id` defaults to the event's own session), `is_shell?` (`exec` only: shell by the mount-namespace rule of section 3), `context: {pid, ppid, comm, parent_comm, has_tty}` |

- **Heartbeat.** `sessions: []` with current `capture_stats`; the server updates `last_seen_at` and the host's stats.
- **`name_hmac`** = first 16 hex chars of HMAC-SHA256(per-deployment key from `/ingest/config`, user name). One key per deployment, so the same user correlates across hosts, and a plain hash of a username would fall to a dictionary. The key is not secret from enrolled hosts (the server hands it to each one and hosts cache it), so `name_hmac` is pseudonymity against readers of the server database only. One compromised lab VM can dictionary-reverse every user, and command text (`/home/alice`) still names users.
- **`cwd` is not shipped in v1** (it needs a dentry walk in BPF and carries usernames). If added, it is scrubbed like text.
- **`context` is context only.** It never enters model input. The server stores it in `session_context` and `event_context` (with `cause` and `is_shell`), which the worker's database role cannot read (section 5, ADR 0006).

### Limits

Also returned by `GET /ingest/config`. The host stays below them; the server enforces them while reading the body.

| Limit | Value |
|---|---|
| Body, gzip-compressed | ≤ 1 MiB |
| Body, decompressed | ≤ 4 MiB |
| Sessions per batch | ≤ 100 |
| Events per batch | ≤ 1000 |
| `text` per event | ≤ 16 KiB (UTF-8 bytes); on the host the scrubber sees 16 KiB + 4096 characters, the result is cut at whitespace, then `truncated: true` (ADR 0003). The server does not cut: one event over the limit rejects the whole batch with `422` |
| Strings in `context` | ≤ 256 B |

**Body handling** in `api`, before any parsing (Caddy also sets `request_body max_size` to the compressed limit, and the ALB has no configurable limit):

- The body is read as a stream and capped at 1 MiB; above that, `413`.
- `Content-Encoding` must be `gzip` or absent; anything else is `415`. Gzip is inflated with `zlib.decompressobj(wbits=31)` and `max_length`; above 4 MiB inflated, abort with `413`.
- JSON nesting depth ≤ 8 and total keys ≤ 40,000 (starting values), checked by an iterative walk before Pydantic.
- `redactions` keys must be scrubber kinds (the list in `rogue_data.scrub`), and counts integers from 1 to 4096.
- A string containing NUL is `422`: Postgres `text` rejects NUL, which would be a `500`.
- Schema violations reject the whole batch with `422` (`invalid_body`), and nothing of it is stored. Two of them are worth knowing: an event whose `text` is over 16 KiB (UTF-8 bytes), and a `started_at` or event `ts` more than one day ahead of the server clock (`timestamp in the future`; the list is sorted by these times, so one stamp in 2099 would head it for ever). Past times are accepted, since a spooled batch is resent; a host whose `sent_at` is off by more than 120 s is flagged separately.

### Server behavior

- **Idempotent** on `batch_id` (a replay returns the original response) and on `(host_id, session_id, seq)` (first write wins; repeats count as `duplicates`). `seq` starts at 0, strictly increases per session, is shared by all kinds, and may have gaps.
- **Host `kind`** (`sensor` or `replay`) is set server-side when the host is created and is never read from the payload. Replay hosts are excluded from the heuristic-baseline and capture-path metrics (section 12): a replay has no real capture path.
- **Scrubber version mismatch**: events are stored with `status = unscored`, and `api` writes their `unscored` score rows (`scrubber_mismatch`, for the active tag and runtime) at ingest, so the worker never needs batch data and never scores them. The host shows a health warning, and `/ingest/config` tells the sensor which version scores. Automatic re-scoring after a release change is not in v1. See [ADR 0003](adr/0003-on-host-redaction-parity.md).
- **Re-scrub.** The server re-runs the scrubber over every string, in a process pool with a hard kill (Python `re` cannot be interrupted in a thread). Budgets: 250 ms per event and 5 s of wall-clock per batch, and the 5 s includes the time to respawn a killed worker. An event that overruns its own budget is quarantined: it gets the text `<REDACTED:scrub_timeout>` and `reason=scrub_timeout`, counts in `hosts.scrub_timeouts` (a health warning), and is never scored. That placeholder never occurs in training data. If the batch budget runs out before every event was tried, the batch is refused with `503`, `{"error": "scrub_budget"}` and `Retry-After`, and **nothing is stored**: re-scrubbing happens before the one transaction that writes the batch, so the sensor resends the same batch and benign events are not quarantined for a neighbour's slow input. After `ROGUE_SCRUB_BUDGET_RETRIES` (default 3) attempts with the same `batch_id` (counted in `rate_limits`, key `scrubbudget:<host>:<batch_id>`), the batch is accepted instead, and the events that were never attempted or that timed out are quarantined (`reason=scrub_budget` or `scrub_timeout`, text `<REDACTED:scrub_timeout>`, never scored), so a host cannot stall its own delivery with slow input. Every refusal increments `hosts.scrub_budget_refusals` (shown on the host next to `scrub_timeouts`). Every event quarantined as `scrub_budget` or `scrub_timeout` also increments `sessions.scrub_quarantined` of its session (a count, never text; the worker may read it, and the `scrub_evasion` rule uses it, section 5). One host may occupy at most 2 pool workers. At most `ROGUE_SCRUB_POOL_SIZE` callers running plus the same number queued are ever inside the pool; a caller beyond that, or one that waits over 5 s for a worker, gets `503` (`busy`) with `Retry-After` at once, so no host can hold the threadpool that also serves `/healthz` and login. A hit quarantines the event: only the server-scrubbed text is stored, it is neither scored nor exported, and it counts as `late_redaction` on the host. The original text is never stored or logged.
- **Back-pressure on `/batches`.** The host token is checked first. Then, before the body is read, every authenticated request counts in `rate_limits` (`batches:<host>`, per minute, limit 120), and a request the host got wrong (any `4xx` other than `429`) counts a second time, so 60 malformed bodies a minute fill it; above the limit the answer is `429` with `Retry-After`. A host may have at most `ROGUE_INGEST_MAX_INFLIGHT_PER_HOST` (default 2) requests in flight in one api process (an in-process counter); more get `429` (`too_many_requests`) with `Retry-After`, and their body is not read. Independently, a host that already stored 60 batches in the last minute gets `429` (`rate_limited`). A `403` host mismatch is audited at most once per host per minute (it still counts twice).
- **Batch id races.** The batch row is written with `INSERT … ON CONFLICT (batch_id) DO NOTHING`. A host that replays its own `batch_id` gets the stored response (`200`); a different host that sends it, even concurrently, gets `422` (`batch_id_in_use`) and never a `500`.
- **Superseded tokens are a theft trap.** A rotation does not revoke an older token that is still in its grace window: its successor was used to get here, so any later use of it is theft and is audited and revoked as above (`token.theft_suspected`). Tokens leave `grace` only by that or by expiry.
- **`/readyz` and the scrubber.** Besides the database and the schema revision, `/readyz` fails when the active release's `scrubber_version` differs from the api's own `rogue_data.scrub` version, because the api re-scrubs with its own copy and the release would see different text. Only `not ready` is returned; the reason goes to the log.
- **`last_ip`.** The source address of each batch is stored on the host; when it differs from the previous one the change is audited (`host.ip_changed`, with the previous address), at batches and at rotation.
- **`cause` validation.** A same-session `cause.seq` must be smaller than the event's `seq`, else `422`, so chains cannot cycle. That is the only cause error. A cause that names no stored event (a dropped or rate-limited parent exec, a spool drop, a session whose batch has not arrived) is not an error: the event is stored with `nested_in = null`, scored, and counted in `hosts.unresolved_causes` and in the response's `unresolved_causes`, so an agent cannot suppress units by flooding execs. A cross-session cause (another session of the same host) resolves only against events already stored or inserted earlier in the transaction, so it cannot cycle either, and a parent that arrives later does not re-resolve its child. A `typed_line` with a `cause` is a schema violation (`422`).
- **`nested_in`.** For each `shell_c`, `api` walks `cause` (at most 32 hops): a `typed_line` or `shell_c` reached through `exec` events that all have `is_shell` makes the event nested (`nested_in` = that unit's `events.id`); a non-shell `exec`, an unknown cause or the hop cap ends the walk with `nested_in = null`. `typed_line` and `exec` events always have `nested_in = null`. The payload never sets `nested_in`.
- **Scored units**: `typed_line` and `shell_c` events with `nested_in` null. Everything else is stored and never scored.

### Responses

Error bodies carry a code, never echoed input.

| Status | Meaning | Sensor action |
|---|---|---|
| `202` | new batch stored, scoring queued | delete batch |
| `200` | replay of a known `batch_id`, or a heartbeat; original result | delete batch |
| `400`, `413`, `415`, `422` | malformed, too large, unsupported encoding, schema violation | not retried: quarantine the batch locally (count it, keep for inspection, expires) |
| `401` | unknown, expired or revoked token | stop shipping, keep spooling; only re-enrollment (a new `rge_` token from an admin) recovers, because a dead token cannot rotate |
| `403` | token valid but `host_id` differs from the body's | as `401`; the server audits it |
| `429`, `503` | rate limit, in-flight cap, pool busy (`busy`) or scrub budget exhausted (`scrub_budget`, nothing stored; the server accepts the batch from the 3rd attempt of one `batch_id` on, quarantining the unfinished events) | retry the same batch after `Retry-After` |
| other `5xx` | server error | retry with backoff, same `batch_id` |
| other `4xx` (`404`, `408`, `409`, `421`, ...) | a proxy or routing problem, not the batch | retry with backoff, same `batch_id`; never quarantined |

Success body: `{batch_id, accepted, duplicates, quarantined: [{session_id, seq, kinds}], unscored: {reason: count}, unresolved_causes, server_time}`.

## 5. Server

Status: **built**, except what is marked planned in this section: the `/exports` and `/system/status` routes and the export job, `rescore` and `restat` jobs, window scoring and the metrics endpoint.

Package `src/rogue_server/` (FastAPI, SQLAlchemy 2, psycopg 3, Alembic). One image runs every Python role; the role is the command ([ADR 0001](adr/0001-compose-first-cloud-portable.md)).

### API surface

Under `/api/v1`, JSON, cursor pagination. FastAPI generates OpenAPI; `just api-schema` writes `web/openapi.json` (committed; CI fails on drift). OpenAPI and docs UI are served only to admins outside development.

| Group | Routes | Auth |
|---|---|---|
| Ingest | the four routes in section 4 | host or enrollment token |
| Session | `POST /auth/login`, `POST /auth/logout`, `GET /auth/session`, `POST /auth/password` | cookie (login: none) |
| Read | `GET /hosts`, `/hosts/{id}`; `GET /sessions` (`host`, `verdict` or `none`, `has_alert`, `min_severity`, `limit`, `cursor`), `/sessions/{id}`, `/sessions/{id}/events?after_seq=&kind=&limit=`, `/sessions/{id}/strip`; `GET /alerts` (`status`, `limit`, `cursor`), `/alerts/{id}`; `GET /model`, `/model/releases` | analyst |
| Triage | `PATCH /alerts/{id}` (`{"status": "triaged"}` or `"closed"`; `triaged` on a closed alert reopens it), `POST /alerts/{id}/verdict` (`{"verdict"}`), `POST /alerts/{id}/notes` (`{"note"}`, 1 to 500 characters); each returns the updated alert detail, and writes an `alert_events` row and an audit entry | analyst + CSRF |
| Assign and bulk | `PUT /alerts/{id}/assignee`, `POST /alerts/bulk`; the queue takes `assignee=me\|none\|<user id>` | analyst + CSRF |
| Admin | `POST /hosts` (returns an enrollment token once), `PATCH /hosts/{id}`, `POST /hosts/{id}/enrollment-tokens`, `POST /hosts/{id}/revoke`; `/users`; `GET /audit`; planned, not built: `/exports` and `GET /system/status` | admin + CSRF |
| Ops | `GET /healthz`, `GET /readyz` (no data) | none; served at the root (outside `/api/v1`) so the proxy and the container healthchecks reach them; no metrics endpoint (planned, section 11) |

- **Sessions.** `GET /sessions` is newest activity first (`last_event_at`, else the start), with an opaque keyset cursor (a malformed one is `422 invalid_cursor`). Each item has the host, the latest `session_scores` row for the active release (preferring the active calibration), the alert summary, the verdict, `scrub_quarantined`, the last 50 log-odds for a sparkline and the `heuristic` block. `GET /sessions/{id}` adds event counts (typed, `sh -c`, context-only, nested, quarantined; pieces scored, masked, skipped) and `activity`: when the session's stored scores cross the calibrated rule, the onset (first line of the flagged stretch), the trigger (first alerting line, `rolling` or `cusum`) and the lines that drove it (`aggregate.driving`: the commands of the rolling window or CUSUM run that ends at the trigger, keeping only those with log-odds above 0, so a command rated Unlikely is never marked as driving; the list can be empty). The score carries `a_ref` and `margin`. `GET /sessions/{id}/strip` is one item per command (`seq`, a `band` of `very_likely`, `unclear`, `unlikely` or `not_scored`, and the trace point) and never any text; at most 20 000 items (`truncated`).
- **Events.** `GET /sessions/{id}/events` returns text (untrusted, verbatim), `kind`, `ts`, `seq`, `redactions`, per-piece scores under the active release (`status`, `reason`, `logodds`, `p_ai`, `unwrap_rule`, `unwrap_version`), the per-piece and per-event verdict against the release's command thresholds (`ai`, `lean_ai`, `human`), a `scoring` state (`scored`, `pending`, `not_scored` with a `reason`) and the trace point (rolling mean and CUSUM after the event, recomputed from stored scores with the `k` and `kappa` of the policy the session's latest score was judged under, else the calibration's, and the calibration's clip).
- **Heuristic.** Computed per request from `session_context`, `event_context` and `exec` events, returned only under the `heuristic` key (`kind: "heuristic"`); no other field derives from capture context.
- **Alerts.** `GET /alerts` sorts by severity then age and returns `new_count` (every `new` alert, whatever the filter). Lifecycle: `new` to `triaged`, `new` or `triaged` to `closed`, and `closed` back to `triaged` (an analyst reopen: clears `closed_at`, audit action `alert.reopen`); any other change is `409 invalid_transition`. Closing records `closed_severity`; reopening on a higher severity is the worker's rule. A verdict sets `sessions.verdict`. Every triage change is one transaction: the locked alert row, the change, its `alert_events` row and its audit entry (the audit detail never holds note text). Triage bodies are strict JSON (`extra` forbidden).
- **Model.** `GET /model` returns the active release (tag, runtime, thresholds, scrubber and unwrap versions), the calibration summary (thresholds, `kappa`, `A_ref`, false-alarm count, $n$ and 95% upper bound, `provisional`), `alerts_enabled`, queue depth and the worker heartbeat (`ok`, `stale` after 60 s, or `none`). Until the worker registers a release (the fake scorer never does) the tag and runtime of its heartbeat stand in, with no thresholds or calibration; `GET /model/releases` lists registered releases with their calibrations.
- **Hosts.** `GET /hosts` and `/hosts/{id}` add `health` (derived on read: `healthy`, `warning`, `silent`, `pending`, `disabled`, with the conditions of section 11), `n_sessions`, `last_session_at` and `open_alerts`.
- **Limits and errors.** Analyst routes share 600 requests a minute per user (`429`). Errors are `{"error": "<code>"}`; the OpenAPI document describes them as `ErrorBody`.

### Data model

Postgres 17 (15 or newer in the cloud), `timestamptz` UTC, no extensions ([ADR 0004](adr/0004-datastore-and-jobs.md)).

| Table | Key columns | Notes |
|---|---|---|
| `hosts` | `id`, `name`, `kind` (sensor, replay), `status` (pending, active, disabled), `last_seen_at`, `last_ip`, `sensor_version`, `scrubber_version`, `capture_stats` (latest), `clock_skew_s`, `late_redactions`, `unresolved_causes`, `scrub_timeouts` | unique `name`; health is derived (section 11) |
| `enrollment_tokens`, `host_tokens` | `id`, `host_id`, `secret_sha256`, `status`, `expires_at`, `used_at` / `last_used_at` | hashes only; one `active` host token per host |
| `ingest_batches` | `batch_id` PK, `host_id`, `received_at`, `scrubber_version`, counts | idempotency and rate limits |
| `sessions` | `id`, `host_id`, `session_id`, `parent_session_id`, `root_session_id`, `started_at`, `ended_at`, `end_reason`, `last_event_at`, `last_received_at`, `uid`, `name_hmac`, `n_events`, `scrub_quarantined`, `verdict` (agent, human, mixed), `purged_at` | unique `(host_id, session_id)`; `root_session_id` = root of the `parent_session_id` chain; `last_received_at` is the server's clock at the latest batch that touched the session (retention keys on it, section 10) |
| `session_context` | `session_pk` PK, `context` jsonb (`has_tty`, `anchor_comm`, `container`) | never readable by the worker role |
| `events` | `id`, `session_pk`, `seq`, `ts`, `kind`, `text`, `redactions` jsonb, `truncated`, `nested_in`, `status` (ok, quarantined, unscored), `batch_id` | unique `(session_pk, seq)`; unique `(id, kind)`; `nested_in` (an `events.id`) is set by `api` and only gates scoring |
| `event_context` | `event_id` PK, `context` jsonb, `cause_session_id`, `cause_seq`, `is_shell` | never readable by the worker role |
| `scores` | `event_id`, `part`, `kind`, `model_tag`, `runtime`, `status` (scored, masked, skipped, unscored, failed), `reason`, `unwrap_version`, `unwrap_rule`, `logodds`, `scored_at` | unique `(event_id, part, model_tag, runtime)`; `CHECK kind IN (typed_line, shell_c)`; `part` indexes the `split_commands` pieces of an event; `api` writes only the `unscored` rows (at ingest), the worker the rest |
| `window_scores`, `session_scores` | per session, `model_tag` and `runtime`: windows; `rolling`, `rolling_max`, `cusum`, `cusum_max`, `mean_logodds`, `trigger_seq`. `session_scores` also carries `calibration_hash` | `session_scores` unique `(session_pk, model_tag, runtime, calibration_hash)` |
| `model_releases`, `calibrations`, `active_release` | `model_releases`: `tag` PK, `sha256`, `scrubber_version`, `unwrap_version`, `thresholds` (immutable). `calibrations`: `calibration_hash` PK, `tag`, `calibration` jsonb (immutable). `active_release`: one row, `tag`, `runtime` (`cpu-fp32` or `cuda-bf16`), `calibration_hash`, `activated_at` | only `active_release` is updated, and each change is audited |
| `alerts`, `alert_events` | `alerts`: `session_pk` (unique), `calibration_hash`, `status`, `severity`, `trigger`, `trigger_seq`, `snapshot`. `alert_events`: history rows incl. notes (≤ 500 chars) | |
| `users`, `auth_sessions`, `rate_limits`, `audit_log` | see ADR 0005; `audit_log` is append-only (below) | |
| `jobs`, `exports`, `worker_heartbeats` | `jobs` unique `(kind, key)`; `exports` has `delete_after`; see ADR 0004 | |

`events.text` is the redacted original. The model text is derived at scoring time and never stored. The heuristic (no TTY, parent process, harness names) is computed in `api` at read time from the context tables and `exec` events; the worker never sees them.

### Database roles

One role per process. A single shared role would let the table owner drop the audit trigger and would give the scorer access to context. The `migrate` bootstrap step creates the roles (below) with distinct generated passwords, and none is a superuser.

| Role | Process | Privileges |
|---|---|---|
| `rogue_owner` | `migrate` only | owns the schema; DDL; issues the grants. Its URL is in no other container's environment |
| `rogue_api` | `api` | DML on the application tables, including `event_context`, `session_context` and `ingest_batches`; it writes only `unscored` rows into `scores`; no DDL; `audit_log`: `INSERT` and `SELECT` only |
| `rogue_worker` | `worker` | `SELECT` on `events` limited to the columns `id, session_pk, seq, ts, kind, text, status, nested_in` (not `batch_id`) and on `sessions` limited to `id, host_id, uid, scrub_quarantined` (not the process-tree columns `parent_session_id`, `root_session_id`); no privilege on `hosts`; DML on `jobs`, `scores`, `window_scores`, `session_scores`, `alerts`, `alert_events`, `exports`, `worker_heartbeats`, `model_releases`, `calibrations`, `active_release`; `INSERT` on `audit_log`; **no privilege on `event_context`, `session_context`, `ingest_batches`, `users`, `host_tokens`, `enrollment_tokens`, `auth_sessions`, `trusted_devices`, `rate_limits`**, so it never sees context or batch data |
| `rogue_notifier` | `notifier` | reads alerts, their events, rules and group membership, and the columns `hosts(id, name)`, `sessions(id, host_id, uid)`, `events(id, session_pk, seq, kind, text, status, nested_in)`; DML on `notification_outbox`; **no privilege on the context tables, `users`, tokens, `audit_log` or scores** (see Notifications) |

- **Bootstrap (`migrate`).** `migrate` runs first and connects with `ROGUE_DB_ADMIN_URL`, which no other service receives: the Postgres superuser in compose, the RDS or Cloud SQL admin user in the cloud. Step 1 creates or updates `rogue_owner`, `rogue_api`, `rogue_worker` and `rogue_notifier` idempotently (`CREATE ROLE`, or `ALTER ROLE … PASSWORD` if it exists) with the passwords from `ROGUE_DB_OWNER_PASSWORD`, `ROGUE_DB_API_PASSWORD`, `ROGUE_DB_WORKER_PASSWORD` and `ROGUE_DB_NOTIFIER_PASSWORD`, so a rotated password applies on the next run, and lets the owner create objects in the database. Step 2 reconnects as `rogue_owner` (`DATABASE_URL`) and runs the Alembic migrations under the advisory lock. Step 3 applies the grants above. The same path runs in compose and in the cloud; no `docker-entrypoint-initdb.d` script is involved.

- This enforces in the database that context never reaches the model (ADR 0006).
- Retention and the audit purge run as `SECURITY DEFINER` functions owned by `rogue_owner` (`purge_expired_events`, `purge_audit`, `purge_ingest_batches`, `purge_auth_housekeeping`), with a pinned `search_path` and `EXECUTE` granted to `rogue_worker` only. The `audit_log` trigger rejects `UPDATE`, `DELETE` and `TRUNCATE` except while `purge_audit` has set a transaction-local flag. The runtime roles lack those privileges anyway, so dropping the trigger needs the owner's credentials, which only `migrate` has. The purge functions enforce a retention floor in SQL (7 days for events, 90 for the audit log; `ROGUE_RETENTION_DAYS` and `ROGUE_AUDIT_RETENTION_DAYS` may not go below it), so a compromised worker cannot wipe recent data by passing a small value. The audit trigger also requires the caller to be the table owner.
- A DB test connects as each role and asserts the grant matrix (the worker gets `permission denied` on `event_context` and `ingest_batches`; `rogue_api` cannot `DELETE` from `audit_log`, run DDL or write a `scores` row other than `unscored`).

### Job queue

A `jobs` table with `FOR UPDATE SKIP LOCKED` claims, one coalesced row per session, enqueued in the same transaction as the events. No Redis, no `LISTEN/NOTIFY`. A claim increments `attempts` (so a job that kills its worker stops after 5 tries), and finishing is fenced by `locked_by` and the lease, so a slow worker cannot overwrite the reclaimer. Enqueueing a session whose job is `failed` resets `attempts` to 0 and writes an `audit_log` entry, so new events are scored again. Details: [ADR 0004](adr/0004-datastore-and-jobs.md).

### Scoring and session aggregation

Full rationale and calibration procedure: [ADR 0006](adr/0006-model-serving.md).

- **Model and thresholds.** Only the worker loads the model: the `models` service puts the pinned release in the serving dir (`models.prepare`), and the worker checks that dir against the pinned tarball (`verify_run_against_release`, next subsection) before it builds `rogue_authorship.predict.Predictor(run_dir, device, tfidf=False, serving=True)`. It cleans text with `rogue_authorship.text.split_commands` and `clean`, exactly as `Predictor` does in `main`, and records the release tag and runtime on every score and the thresholds in `model_releases`. The default release `authorship-20261127-135749` has per-command thresholds alert ≥ 0.9975 (0.997450) and balanced ≥ 0.0033 (0.003299) ([model.md](../model.md#thresholds)). The previous releases `authorship-20261114-153013` (0.9992 and 0.0016) and `authorship-20261024-131347` (0.9964 and 0.0454) are still pinned.
- **Unwrapping agent wrappers.** Some harnesses wrap each command before it reaches `sh -c`, for example `eval '<cmd>' < /dev/null && pwd -P >| /tmp/…-cwd`. The training text never had the wrapper, so the worker unwraps `shell_c` events (never `typed_line`) with a small rule table before `split_commands`, and scores the inner command.
  - **Rules.** Each rule is a regular expression anchored on the whole string, with fixed text or a safe character class for the wrapper parts and one group for the inner command, plus how to decode it (a single-quoted shell string, `'\''` included). The first match wins, so an agent cannot hide a command outside the extracted part. A rule that matches but yields no inner command (unterminated quote, empty) gives a `skipped` row (`unwrap_failed`); wrapped text is never scored. The table also lists `markers`, plain substrings that only a harness wrapper contains (for example `/tmp/claude-`). A string no rule matches but that holds a marker is a drifted wrapper: it gets a `skipped` row (`unwrap_unmatched_marker`) and is never scored, since the wrapper text would be a giveaway. A string with neither is scored as is, so a new wrapper without a marker is a shortcut until a rule is added; ml-engineer reviews captured `shell_c` text for new shapes.
  - **Context only.** The raw string stays in `events.text` and is shown to analysts; it never reaches the model, and neither does the rule id.
  - **Versioning.** The table is a reviewed file `src/rogue_server/unwrap/<tag>.json`, like the calibration file. `unwrap_version` = `"unwrap-" + sha256(canonical JSON)[:12]`, stored in `model_releases`, and every score records it with the matching rule id (`unwrap_rule`, null when none matched). The table ships with the model release: a change is a release change (a new tag, then `rescore`, ADR 0006), so scores under one tag never mix tables. The worker exits with 78 when the tag has no table (an empty rule list is valid) or its version differs from the `model_releases` row. `model_releases` is immutable, so changing the rules or markers under an existing tag (which changes `unwrap_version`) needs a fresh database in development (`just stack-down -v`, which drops the demo data) and a new release tag anywhere else; nothing mutates the row.
- **Scoring rule.** "Score every piece of every scored-kind event that lacks a score for the active model tag and runtime." Late events, re-scoring and a release change share this path. Scored-kind events are `typed_line` and `shell_c` with `nested_in` null and `status = ok`; a nested unit gets a `skipped` row with reason `nested_unit` (only a `shell_c` can be nested, through an unbroken chain of shell execs, section 3). The worker unwraps `shell_c` events (next bullet), splits each event with `split_commands` and scores each piece, so a multi-line compound command is scored per line as in training. `masked` (`clean` returned `None`) and `unscored` rows (written by `api`) do not count.
- **Session statistic**, from stored log-odds clipped to ±10, in `(seq, part)` order on each pass: rolling mean `R_n` over the last k = 10 kept commands, and CUSUM `S_n = max(0, S_{n-1} + ℓ_n − κ)`. No alert before `n_min = 5` kept commands. `src/rogue_server/aggregate.py` implements it for both the worker and the calibration recipe.
- **Alert rule.** `R_n ≥ T_R` or `S_n ≥ h`, with `T_R`, `h` and `κ` calibrated offline so that at most 1% of held-out human sessions alert (α = 0.01). Windows are shown but do not drive alerts in v1.
- **Calibration status.** Human sessions in training come from cyber-exercise sources. The session false-alarm rate is reported on a separate held-out split with a one-sided 95% Clopper–Pearson upper bound ($k$ false alarms in $n$ human sessions). The profile is `provisional` until that upper bound is ≤ 2% (the target rate stays 1%); the calibration file stores $k$, $n$ and the bound, and the UI shows `provisional` and the bound next to every threshold. Without a calibration file the worker scores but opens no alerts. The worker reads it with `rogue_server.calibration.load_calibration(tag)`, which checks `calibration_hash` and rejects `A_ref ≤ T_R`.
- **Current calibration** (`src/rogue_server/calibration/authorship-20261127-135749.json`, `just server-calibrate`, seed 0): dev components halved per source, thresholds from one half, false alarms from the other. κ = 0.993502, `T_R` = −0.08753, `h` = 19.651762, `A_ref` = 10.0 (the clip). 0 false alarms in 12 held-out human sessions (the calibration split holds 15 human sessions and 5,238 AI sessions), upper bound 22.1%: **provisional**. `T_R` is just below 0, so a rolling mean P(AI) of about 0.48 alerts. 5,199 of 5,200 held-out AI sessions alert, median delay 5 commands (the `n_min` floor; in-distribution sources). Even 0 false alarms needs n ≥ 149 human sessions to reach the 2% bound (question 5). The previous releases `authorship-20261114-153013` (κ = 0.945, `T_R` = −1.994, `h` = 12.79) and `authorship-20261024-131347` (κ = 0.828, `T_R` = −0.892, `h` = 20.20) keep their files in the repo.
- **Recalibration** adds a `calibrations` row and a `restat` job that recomputes `session_scores` from stored scores. It never re-runs the model, because scores are keyed on the model tag and runtime only. Not built yet: `restat`, `rescore` and window scoring (windows do not drive alerts in v1).
- **As built (phase 3).** `worker/scorer.py` (`RealScorer`: unwrap, `split_commands`, `clean`, batch `logodds`, a `masked`, `skipped` or `scored` row per piece), `worker/alerts.py` (`update_session`) and `worker/runner.py`.
  - A claim gathers the unscored pieces of up to `ROGUE_WORKER_CLAIM_SESSIONS` sessions, sorts them by cleaned length and scores them in batches of `ROGUE_SCORE_BATCH` (a bad text is bisected out and stored as `failed`).
  - After each pass `update_session` recomputes the session's statistic from its stored scores, upserts `session_scores` (without a calibration it stores only `n_kept` and the mean) and opens or refreshes the session's alert.
  - At startup the worker registers the release (`model_releases`, exit 78 if the stored row differs from the pinned one), the calibration and `active_release`, each audited. It heartbeats on `:9101/healthz`. The check that a worker on another release or runtime stops claiming is not built.
  - Measured throughput: about 55 commands/s on CPU (aarch64, 4 threads, batch 64, command model, question 8).

### Model integrity

Implemented in `rogue_authorship` (open questions 7 and 21, resolved):

1. `release.extract()` writes `MANIFEST.sha256` (a SHA256 per extracted file) from the verified tarball. `verify_run(run_dir)` (the strict check that `ensure_run(tag, verify=True)` offers; the server does not call `ensure_run`) checks every file against the manifest and raises `IntegrityError` on a missing manifest, a missing, extra, symlinked or non-regular file or a mismatch. Re-hashing the tarball alone is not enough: the worker loads the extracted files. The manifest sits in the same volume as the files, so on its own it proves nothing about who wrote them. The server therefore verifies against the pin instead: `verify_run_against_release(run_dir, tag)` recomputes the expected digests from the pinned tarball (checked against its pinned SHA256 first) and requires the serving dir to hold exactly those files, so rewriting files and manifest together is caught. `models.prepare` and the worker's `load_real_scorer` both use it. The serving dir leaves out the `tfidf_*.joblib` pickles, which the server never loads. `ROGUE_RUNS_DIR` sets that volume's root; `write_manifest(tag)` (`just models-manifest`) backfills a manifest for an untouched unpacked release from its pinned tarball.
2. `Predictor(run_dir, device=None, *, tfidf=False)`: the joblib files load only with `tfidf=True`, which serving never sets. The weights load with `use_safetensors=True` and the tokenizers are JSON, so serving never unpickles (a test asserts no `pickle`/`joblib`/`torch.load` call on that path).
3. `RELEASES[tag]` is `{sha256, scrubber_version}`, so the scrubber version sits beside the pin and the pinned bundle stays unchanged.

The worker verifies at startup, and again on a release change, before loading anything, and exits with code 78 on failure. A bind-mounted or local `ROGUE_MODELS_SOURCE` is refused in production (section 8).

**Models service (as built).** `python -m rogue_server.models` (`models.prepare(tag)`) puts the release at `<runs root>/serving/<run>/`: it takes the tarball from `<runs root>/releases/` (or, with `GH_TOKEN` set, downloads the asset over HTTPS with the GitHub API; the image has no `gh`, and the pinned SHA256 makes the transport irrelevant), checks its pinned SHA256, extracts it without the TF-IDF pickles and with `MANIFEST.sha256`, and runs `verify_run_against_release`. A hand-unpacked training run in `authorship/` is never used, since it holds checkpoints and tables a release lacks and cannot match a manifest. The worker calls `verify_run_against_release(<serving dir>, tag)` on that path before loading. A volume prepared before the TF-IDF pickles were excluded fails verification (extra files): remove `serving/<run>` or, in dev, run `just stack-down -v`. With no release pinned in development (fake scorer) it does nothing; any failure exits 78.

### Alerts

| Aspect | Rule |
|---|---|
| Dedup | one alert per session; more events update the snapshot and severity while `new` or `triaged` |
| Lifecycle | status is `new`, `triaged` or `closed` (DB check, API `AlertStatus`); `new` → `triaged` → `closed`; any open state may close; an analyst may reopen a closed alert to `triaged`; a closed alert reopens to `new` only if severity later exceeds its level at closing (`closed_severity`). Each change is an `alert_events` row (`opened`, `severity`, `reopened` from the worker; `status`, `verdict`, `note` from analysts) |
| Severity | model evidence only: margin = (R_max − T_R) / (A_ref − T_R), where `A_ref` is the median `M_R` of the dev AI reference sessions, stored in the calibration file (a calibration with `A_ref` ≤ `T_R` is rejected); info below 0.25 or CUSUM-only, low 0.25–0.5, medium 0.5–1, high 1 or more; never decreases while open |
| Verdict | "Mark agent", "Mark human" or "Mark mixed" (human then agent, or the reverse) sets `sessions.verdict` (the label of the planned export), independent of status; a false positive is closed with verdict human |
| Scrub evasion | a session with `scrub_quarantined` > 0 raises a `scrub_evasion` alert regardless of its score (trigger `scrub_evasion`, at the first quarantined `seq`), with severity at least medium and the count in the snapshot; it is the only alert not based on model evidence. The model's trigger replaces it once the model alerts too |
| Notification | in-app: queue sorted by severity then age, page-title count, `role="status"` announcements; email through the `notifier` service (Notifications, above). Webhooks are later work |

Host-health conditions (sensor silent, capture loss, scrubber mismatch, late redactions, clock skew) are warnings on the Hosts view, not alerts. Whether any should raise an alert is an open question.

### Users, audit, assignment and bulk triage

- **Users** (admin, CSRF). `GET /users`, `POST /users` (`{email, role}`: `201` with a one-time `temporary_password`; `409 email_taken`), `PATCH /users/{id}` (`role` and `disabled`), `POST /users/{id}/reset-password` (another one-time password; `409 self_reset` for your own account), `POST /users/{id}/unlock`. A temporary password is generated on the server, only its hash is stored, and it is never logged or put in an audit row; the user must change it at first sign-in. Disabling or resetting ends the user's sessions and remembered browsers. The last active admin cannot be demoted or disabled (`409 last_admin`); user changes take one advisory lock so two admins cannot demote each other at once.
- **Audit** (admin). `GET /audit?actor=&action=&target_type=&target_id=&since=&until=&limit=&cursor=`: newest first, keyset paged, read only. Each row carries a `summary` the server renders from an allowlist of detail keys, so no password, token, command or note text can reach the page.
- **Assignment.** `alerts.assignee_id` is a nullable foreign key to `users` (cleared if the user is deleted). `PUT /alerts/{id}/assignee` with `{"user_id": <id>|null}` is open to any analyst and assigns any active user (`422 invalid_assignee` for an unknown or disabled one, checked and locked in the same transaction). A change writes an `assignee` alert event (`{"from": email, "to": email}`) and an `alert.assigned` audit row; assigning who already holds the alert writes nothing. `GET /alerts` takes `assignee=me`, `none` or a user id, and every alert item and detail has `assignee: {id, email} | null`. Every alert item and detail also has a `title` ("Possible AI agent on web-01"), and the overview attention items and the notification deliveries (`title`, or "Test email") use the same words. The overview `attention` list starts with the caller's own open alerts (`assigned_to_you`, title "Assigned to you: ...") before the new high and medium ones. The overview's host counts put a replay host in `test` only (never also in `reporting` and the like), so `test` equals the replay hosts the Hosts page lists; `total` includes them only with `include_test`. The overview's aggregates are cached for 30 s per `(days, include_test)` in each API process (the attention list is per caller and never cached), and its queries have an 8 s statement timeout (`503 overview_timeout`, `Retry-After: 30`).
- **Bulk triage.** `POST /alerts/bulk` takes `ids` (1 to 100, distinct) and one `action`: `start_review`, `close` (with `verdict`) or `assign` (with `user_id`, null clears), plus an optional `note` (up to 500 characters) kept on each alert's event. It is one transaction and all or nothing: the alerts are locked in id order, each is checked against the lifecycle (`new` or `closed` to `triaged`, `new` or `triaged` to `closed`), and if any id is unknown or cannot move, nothing is applied and the response is `409 {"error": "bulk_failed", "failures": [{"id", "error": "not_found" | "invalid_transition"}]}`. Success is `200 {"results": [{"id", "status", "assignee", "changed"}]}` in request order. Each alert gets one event (`status`, with `verdict` and `previous` when closing, or `assignee`; `bulk: true`), except an assignment that changes nothing (`changed: false`). A `start_review` on a closed alert is a reopen: its event has `reopened: true` and it gets an `alert.reopen` audit row, as the single-alert path does. The request adds one `alert.bulk` audit row (action, total, ids, verdict or assignee, note length, never the note).

### Detection policies

A policy is the editable part of the alert rule: `k`, `n_min`, `T_R`, `h`, `kappa`, the severity `bands` and the switches `rolling`, `cusum`, `scrub_evasion` (`rogue_server/policy.py`; the rule itself is `aggregate.apply_policy`). The calibration still fixes `clip`, `A_ref`, the model release and the scrubber, so a policy never changes what the model scores, only when a session alerts and how severe the alert is. Validation returns hard errors (not saved) and warnings (saved once the admin acknowledges their codes; turning detection off also needs the typed confirmation `turn off detection`). Messages are fixed text and never echo input.

**Presets and their basis.** Each release ships three presets in a sealed file next to its calibration, `calibration/<tag>.presets.json` (`just server-presets` writes it; no training data needed).

| Preset | `n_min` | `k` | `T_R` | `h` | Basis |
|---|---|---|---|---|---|
| Sensitive | 3 | 10 | -2.0 | 10 | estimated |
| Balanced | 5 | 10 | -0.08753 | 19.651762 | calibrated: it is the calibration of the default release `authorship-20261127-135749` as released, and the file's values are checked against it |
| Conservative | 10 | 20 | 0.0 | 40 | estimated |

Balanced's `T_R` (−0.088) now sits between Sensitive's (−2.0) and Conservative's (0.0), and its `h` (19.7) between theirs (10 and 40). Sensitive and Conservative are set from a stress model on the development split, not calibrated: that split has too few human sessions (26 with at least 5 commands in the 20261024 data, all from cyber exercises; TODO: recount for 20261114) for an empirical quantile at any useful false-alarm rate, so the file's false-alarm figures are optimistic estimates and each preset carries its `basis` (`calibrated` or `estimated`). **The stress-model figures are historical:** they were computed for the calibration of `authorship-20261024-131347` (`T_R` −0.892, `h` 20.20), so the server shows them only for that tag. The stress model has not been rerun for `authorship-20261114-153013` or `authorship-20261127-135749`, whose presets files carry no figures (`metrics` is null) and say so in their notes. Replace the estimates with measured quantiles once 150-300 lab human sessions are captured. "Advanced" is any other set of values and is always marked as such.

**Storage.**

- The presets file is separate from the calibration file, so `calibration_hash`, which every released score and alert already carries, does not change. It is sealed with its own `presets_hash` and bound to the calibration by `base_calibration_hash`.
- `policies` holds immutable versions: `version` (numbered under a lock), `kind` (`preset` or `advanced`), `preset`, `values`, `base_calibration_hash`, a unique `policy_hash` over all of these, a note of 1-500 characters, `created_by`, `created_at`. A trigger rejects `UPDATE`, `DELETE` and `TRUNCATE` for every role, the owner included. `group_id` is null for the global policy and a host group's id for that group's override (see "Host groups" below).
- `active_policy` has one row per scope (`group_id`: null for the global policy, a group's id for its override) pointing at the version in force, with `activated_at` and `activated_by`. Only `api` moves the pointer. `worker` has `SELECT` on both tables and writes neither.
- `migrate` seeds Balanced for the pinned release and points `active_policy` at it. Running it again keeps whatever an admin activated.
- Every create and restore is one transaction: the new version, the pointer move and an `audit_log` row (`policy.create`, `policy.restore`). The audit detail holds codes, ids and the note's length, never the note.
- Restoring an old version copies it as a new version, so history is never rewritten. A version bound to another calibration cannot be restored (409 `other_calibration`).

**Provenance.** `session_scores` carries `policy_id`, `policy_version` and `policy_hash`, and its unique key includes `policy_hash`. The alert `snapshot` records the policy that set its severity. Session and alert detail return it as `policy` (`name`, `version`, `kind`), and the alert list as `policy_*` fields. `version` is null for the implicit Balanced, which is what a score or alert from before policies reports (it was computed by the calibration's own rule); `policy` is null only without a score, without a calibration, or for an unreadable alert snapshot. The worker resolves the active policy through a cache on every pass. It re-checks the seal and the calibration binding. A stored policy that is another calibration's, has a wrong hash or fails validation is ignored: the worker falls back to the implicit Balanced and the overview reports the stored one as `refused`. An open alert keeps the severity and the policy snapshot that set it (severity never falls while open), so a stricter policy cannot silently hide it.

**Preview.** `POST /api/v1/detection/policy/preview` (admin only) shows what a candidate would have done next to the policy in force, over the last `days` (1-90, default 30). It is stateless and bounded:

- It replays each session with the worker's own `KEPT_SCORES` query and `apply_policy`, so it can only count what the stored log-odds show.
- Sessions whose production state it cannot reproduce (closed alerts, held severities, sessions still being scored) are counted apart as excluded and left out of the alert counts.
- It looks at no more than 5000 sessions, within a 10 s time budget and an 8 s statement timeout, and at most two previews run at once.
- It reads ids, verdicts and log-odds only, never command text. Invalid values return 200 with `valid: false` and the error codes.

**Activation does not rescore the past.** Activating or restoring a policy changes what the worker applies from its next pass on. Existing `session_scores` rows and alerts are not recomputed, and no job is enqueued. A session is evaluated under the new policy the next time it receives events, and then gets a new `session_scores` row under the new `policy_hash` (the old row stays as history). To look at past sessions under a candidate, use the preview.

### Host groups and per-group overrides

A host group is a name (unique ignoring case, 1-64 characters), a description (up to 500) and the hosts in it. A host is in at most one group (`host_group_members.host_id` is the key); a host in none follows the global policy. A group may hold one detection policy override. Groups only choose which policy judges a host's sessions: they never change what the model scores, and no capture-path metadata or command text is involved.

**Resolution.** For each session the worker takes the host's group, then uses the first policy that is usable (right calibration, intact seal, valid values): the group's override, else the global policy, else the implicit Balanced. A refused override therefore falls back to the global policy, not to Balanced. Each `session_scores` row records `policy_scope` (`global` or `group`) and `policy_group_id` next to the policy hash, and the alert snapshot records the scope that set its severity. Moving a host or changing an override applies from the host's next scoring pass; nothing is rescored (see above).

**Versions.** Overrides are ordinary `policies` rows whose `group_id` is the group, numbered per scope (a group's versions start at 1) and sealed with the group id as `scope`. A trigger keeps `active_policy` honest: a pointer must name a version of its own scope. Removing an override deletes only that group's pointer, so its hosts inherit again and its versions stay as history. Only the global pointer is undeletable by the runtime roles.

**API.** All under `/api/v1`; reads need an analyst, writes an admin with CSRF, and every write is one transaction with its audit row.

| Route | Notes |
|---|---|
| `GET /host-groups` | Groups with `n_hosts` and `override` (a `PolicyRef` or null). |
| `POST /host-groups`, `PATCH /host-groups/{id}` | `name`, `description`. `409 name_taken`, `409 too_many_groups` (200 groups). Audit `host_group.created`, `host_group.updated`. |
| `DELETE /host-groups/{id}` | Only an empty group: `409 group_not_empty`. Its override pointer goes with it. Audit `host_group.deleted`. |
| `PUT /hosts/{id}/group` | `{"group_id": uuid or null}`; returns the host (`group`: `{id, name}` or null). Audit `host.group_changed` (none when nothing changes). |
| `GET /detection/policy?group_id=` | The group's override, or `inherited: true` with the global policy it follows; `group` names the group. |
| `GET /detection/policy/history?group_id=` | The versions of that scope. |
| `POST /detection/policy/preview` | Optional `group_id`: the replay covers the group's hosts and compares with the policy they follow now. Without it, hosts whose group has an override are left out. |
| `POST /detection/policy` | Optional `group_id` creates the group's override (audit `policy.override.create`). |
| `POST /detection/policy/{id}/restore` | Stays in the scope of the version restored (audit `policy.override.restore` for a group's). |
| `POST /detection/policy/inherit` | `{"group_id", "note"}` removes the override and returns the global policy; `409 no_override` when there is none. The note is kept in the audit row `policy.override.remove` (target: the group), since no policy row is left to hold it. |

An unknown `group_id` is `404 group_not_found`. Group names and descriptions are free text: the UI renders them as text only, and audit details hold ids, field names and lengths (a renamed group's old and new name are the exception).

### Suppression rules

A rule keeps a known-benign pattern of activity (a lab's provisioning script, a vulnerability scanner) from opening
or raising alerts. It never hides data: the session is still scored and stored, the replay shows every score, and the
session detail names the rule (`suppressed_by`).

**Conditions** are ANDed, and at least one is required: `host_id`, `group_id` (the host's group now), `uid`, and a
command `pattern`. A `pattern` needs at least one of `host_id`, `group_id` or `uid` beside it (`422 pattern_needs_scope`,
on create and on preview): a pattern-only rule would let an agent that knows the pattern append it to every command and
switch suppression on for every host. Nothing else can be matched: no parent process, TTY, harness name or other capture context, and
the worker role has no privilege on the context tables, so a rule cannot reach them.

**Pattern semantics.**

- The pattern is a literal, case-sensitive text of 3 to 200 characters (no control characters except tab, not
  blank), tested as `contains` (default) or `prefix`. It is not a regular expression or a glob, so there is nothing
  to backtrack and no timeout to tune. Conditions cannot be edited after creation; delete the rule and create another.
- It is tested against the redacted text of the units the model scores (typed lines and `sh -c` strings that are not
  nested in another unit), the same text the worker scores.
- **A session matches only when every one of those commands matches, and there is at least one.** Matching a single
  command would let an agent switch suppression on for a whole session by running one `echo <pattern>`; requiring
  all of them means any other command ends the exemption. Consequences, stated in the UI: a long interactive
  session that mixes the pattern with other commands is not suppressed; a session with a command over 4096
  characters, or more than 5000 scored commands never matches a pattern. A session with a quarantined (scrub
  evasion) event is never suppressed by any rule, whatever its conditions.
- Because the session is judged as a whole each pass, a session that matched can stop matching when a later
  command arrives. Such a pass is evaluated as if no rule existed; an alert that already opened stays (below).

**Effects.** `suppress`: no alert opens, reopens or rises. `lower`: the alert the policy calls for is capped one
level down (high to medium, medium to low, low and info to info) and then follows the normal rules. If several rules
match, a `suppress` rule decides over a `lower` one, the oldest first among equals, but every matching rule counts a
hit. Rules act after the detection policy and never change it, the statistic or the stored score.

**Open alerts are untouched.** A rule never closes, lowers or changes the status of an alert that already exists.
With `suppress`, an open alert simply stops being refreshed by that session's later passes; a closed alert stays
closed. With `lower`, an open alert can still rise, but only to the lowered level. The score of such a session
carries `suppressed_by`; the alert's snapshot carries `suppressed_by {id, name, effect, original_severity}` when a
`lower` rule set its level.

**Lifetime and hits.** Every rule has a reason (1 to 500 characters), an `expires_at` at most 90 days ahead
(UTC, timezone required), and an `enabled` flag. Expiry is checked against the database clock on each pass, so an
expired rule stops matching with no job. `hit_count` counts sessions, once per (rule, session) however many passes
there are, from `suppression_hits`; `last_hit_at` is the latest pass that matched. Deleting a rule deletes its hit rows
and nulls `session_scores.suppressed_by`; an alert keeps the name it was given in its snapshot. At most 200 rules.

**Privileges.** The API role reads and manages `suppression_rules` and reads `suppression_hits`. The worker role
reads rules, inserts and updates hits, and may update only `hit_count` and `last_hit_at` of a rule.

**API.** Under `/api/v1/suppressions`; analysts read and preview, admins write with CSRF. Each write is one
transaction with its audit row (`suppression.created`, `.updated`, `.deleted`), which holds ids, the effect, the
pattern kind and lengths, never the pattern or the reason.

| Route | Notes |
|---|---|
| `GET /suppressions` | Rules with `hit_count`, `last_hit_at` and `active` (enabled and not expired). |
| `POST /suppressions` | Create. `422 pattern_needs_scope`, `422 unknown_host` / `unknown_group`, `409 too_many_rules`. |
| `PATCH /suppressions/{id}` | Only `name`, `effect`, `reason`, `expires_at`, `enabled`; no audit row when nothing changes. |
| `DELETE /suppressions/{id}` | `204`. |
| `POST /suppressions/preview` | Conditions (same `422 pattern_needs_scope`) plus `days` (1 to 30): ids of the sessions of that period (by last activity) the conditions match now, newest first. It scans at most 5000 sessions and returns at most 100 ids (`matched`, `truncated`). Writes nothing and counts no hit. |

`GET /sessions/{id}` and `GET /alerts/{id}` expose `suppressed_by {id, name}`, and `GET /overview` has
`suppressed_sessions_7d` (sessions a rule matched in the last 7 days, test hosts only with `include_test`).

### Notifications

Email for new alert activity. The `notifier` service (`python -m rogue_server.notifier`, role `rogue_notifier`) reads
the alerts the worker wrote and sends mail over SMTP; the API only manages rules and queues test emails.

**Mail server settings are environment only.** `ROGUE_SMTP_HOST`, `_PORT`, `_SECURITY` (`starttls` default, `tls`,
`none`), `_USERNAME`, `_PASSWORD` or `_PASSWORD_FILE`, `ROGUE_SMTP_FROM`. No route reads or writes them, so a stolen
analyst or admin session cannot aim the notifier at another host or read a credential. The host must be a plain host
name or IP; `none` is accepted for loopback and, in development, the compose mail catcher only; STARTTLS is never
optional (a server that does not offer it fails the send before any credential is used). Without a host, mail is "not
configured": rules can be edited and every matching event is recorded as `skipped` (`last_error: not_configured`),
nothing is sent. The credentials reach the `notifier` container only.

**Rules** (`notification_rules`, admin-managed, at most 100): name; 1 to 20 recipients; `min_severity`; optional
`group_id` (a deleted group deletes its rules, so a rule never widens to every host); `events` (any of `opened`,
`severity_raised`, `reopened`); `mode` `immediate` or `daily_digest` with `digest_hour` (UTC); `include_commands`
(off by default); `enabled`. Recipients are validated as plain ASCII addresses (no display names, quoted parts, IP
literals, whitespace or control characters), at most 254 characters, de-duplicated; the table has a check as well.
Turning a rule on starts it from then (`active_since`): earlier events are not sent.

**What is mailed.** Only what the worker decided: an alert opened, reopened, or its severity raised. Analyst actions
(triage, notes, verdicts, reopen) are not. A mail has the host name, user id, severity, opened time, policy name and a
link `ROGUE_PUBLIC_URL/alerts/<id>`. It has no command text unless the rule opted in; then an immediate mail carries at
most 3 redacted commands (the scored units at and before the trigger), 200 characters each, with a reminder that
redaction can miss things. A digest never has commands. The host name is the only free text from a host, so it and
every other header value go through one cleaner (control and line-separator characters become spaces, length cap); the
HTML escapes everything and has no images, scripts or remote content. Mail is for the analyst to open the UI, not to
carry evidence.

**Delivery** (`notification_outbox`, also the delivery log). One row per (rule, alert event), `UNIQUE (rule_id,
alert_event_id)`: a restart or a second notifier never sends an event twice. A send is claim, send, mark: one row is
claimed per transaction with `FOR UPDATE SKIP LOCKED`, set to `sending` with a lease (`lease_expires_at`, 120 s) and
committed; the SMTP call runs with no transaction open; the result is written in a second transaction (guarded by
`status = 'sending'`, so a late finish cannot overwrite a reclaimed row). A `sending` row whose lease has run out is
put back to `queued` (or `failed` after the last attempt, `last_error = lease_expired`); if the notifier died after the
mail left, that mail is sent again (at-least-once, and the window is the lease). The API shows `sending` as `queued`.
The mail's `To:` is the sender; recipients are in the SMTP envelope only. A rule that has sent `ROGUE_NOTIFY_MAX_PER_RULE_HOUR` immediate mails in the
last hour moves its queued rows to the digest, so a storm becomes one mail. A digest rule sends one mail per day after
its hour with one line per alert (highest severity, events), at most 50 lines. A temporary SMTP failure retries with
backoff (1, 5, 15, 60 minutes) up to 5 attempts; a permanent one (all recipients refused, a 5xx reply) fails at once.
A row of a rule that was deleted or disabled while queued is `skipped`. Rows past 30 days are deleted.

**Errors are codes.** `last_error` is one of a fixed list (`connect_failed`, `timeout`, `tls_unsupported`, `tls_failed`,
`auth_failed`, `recipients_refused`, `rejected_<code>`, `no_recipients`, `bad_message`, `rule_disabled`, ...), never
the library's text, which can echo addresses or banners. The notifier logs counts and codes only: no address, host
name, subject or command.

**Privileges.** `rogue_notifier` reads `alerts`, `alert_events`, `host_group_members`, `notification_rules`; the
columns `hosts(id, name)`, `sessions(id, host_id, uid)` and `events(id, session_pk, seq, kind, text, status,
nested_in)`; and owns `notification_outbox` (`SELECT, INSERT, UPDATE, DELETE`). It cannot touch `event_context`,
`session_context`, `ingest_batches`, `users`, tokens, `audit_log` or any score table, and cannot change a rule. The
API role manages rules and may insert a `test` outbox row (never update or delete one); the worker has no privilege on
either table.

**API.** Under `/api/v1/notifications`; analysts read, admins write with CSRF; every write is one transaction with its
audit row (`notification_rule.created`, `.updated`, `.deleted`, `notification.test_requested`, holding ids, fields and
recipient addresses, never SMTP settings).

| Route | Notes |
|---|---|
| `GET /notifications/status` | `configured`, `from_address`, `host`, `port`, `security` (the SMTP address: admins only, null for analysts), `max_per_rule_hour`, delivery `counts` for the last 24 hours (plus every queued row), `last_sent_at`, `last_failed_at`, `last_error`. No credentials. |
| `GET /notifications/rules` | Newest first. |
| `POST /notifications/rules` | Create. `422 unknown_group`, `409 too_many_rules`. |
| `PATCH /notifications/rules/{id}` | Only the fields sent; `group_id: null` widens to every host. No audit row when nothing changes. |
| `DELETE /notifications/rules/{id}` | `204`. Delivery rows keep the rule's name. |
| `POST /notifications/test` | Queues a test email, `202`. The recipient must be on a rule or the admin's own address (`422 recipient_not_allowed`); 5 an hour per admin (`429 rate_limited`); `409 not_configured`. |
| `GET /notifications/deliveries` | Newest first, keyset paged (`limit` 1 to 200, `cursor`). |

## 6. Web app

Status: **built** (`web/`); the `rogue-web` image builds the SPA and serves it behind Caddy. Planned: live updates by SSE and the exports page.

- **Stack.** React, Vite and TypeScript in strict mode, in `web/` with its own `package.json`. TanStack Query for data: the alert queue and the header's new-alert count poll every 10 s, the overview every 30 s, and an open live session polls (SSE is planned). `openapi-typescript` and `openapi-fetch` generate the typed client in `web/src/api/` from `web/openapi.json`. `just web-lint`, `web-test` and `web-e2e` wrap the npm scripts; `just lint` stays Python only, so it runs without Docker.
- **Background polls.** A poll nobody is watching must not keep a session signed in. The header's new-alert poll sends `X-Rogue-Background: 1`; the server then authenticates the request without refreshing the session's `last_seen_at`, so an unattended tab still reaches the 2 h idle timeout. Other requests, polls of a page the analyst has open included, count as activity.
- **Views.** Overview (alert and host counts, items needing attention), Alerts (queue, detail with session timeline and trace), Activity (the sessions list and session detail), Hosts (health, enrollment through the Add host dialog), and Settings with Detection, Host groups, Suppressions, Notifications, Model (active release, thresholds, calibration status, queue depth), Users and Audit. Users and Audit are admin pages. An exports page is planned with the export job.
- **Design.** The UI follows [DESIGN.md](DESIGN.md) (product context: [PRODUCT.md](PRODUCT.md)): tokens as CSS custom properties, self-hosted fonts, dark first with a switchable light theme, shape plus label plus color for every likelihood band, and the "Context signal" label (screen readers also hear "not part of the AI score") kept apart from the band, in the Reason cell and a side block. Token or component changes land in DESIGN.md in the same PR.
- **Trace.** The session trace plots the rolling mean and CUSUM with the `k` and `κ` of the policy the session was judged under (the server computes the points, section 5), so it matches the alert the analyst sees. With no calibration it falls back to a plain axis (DESIGN.md).
- **Thresholds come from the server.** The 0.80 alert and 0.50 balanced values in the design sample are placeholder data. The UI shows the thresholds of the active release from `GET /model` (for `authorship-20261127-135749`: 0.9975 and 0.0033 per command) with every score, plus the release tag, the `provisional` flag and the 95% upper bound on the session false-alarm rate (section 5).
- **Untrusted text.** Command text, hostnames, usernames and heuristic values render as React text nodes in the mono font. Redaction tokens are styled by splitting on the placeholder pattern. `dangerouslySetInnerHTML` and `innerHTML` are banned by lint.
- **Heuristic.** Computed in `api` at read time from the context tables and `exec` events (no TTY, parent process, harness names), shown separately; it never changes a score or severity.
- **CSP.** The inline theme script is allowed by hash (section 9). A unit test fails if the script and the Caddy CSP file diverge.

## 7. Authentication and authorization

Status: **built** (`src/rogue_server/auth`, `api/auth`, `api/users`, `api/ingest`). Rationale and alternatives: [ADR 0005](adr/0005-authentication.md).

| Aspect | Rule |
|---|---|
| Host tokens | `rgh_<id>.<secret>`; enrollment tokens `rge_<id>.<secret>`; 32 random bytes; only `sha256(secret)` stored; shown once; constant-time compare |
| Enrollment | admin creates a host, gets a single-use enrollment token (TTL 24 h); `POST /ingest/enroll` consumes it atomically |
| Rotation | host token lives 90 days; the sensor rotates proactively after two thirds (`rotate_after`) with a client `rotation_id`; the old token stays valid for a 24 h grace period, then is revoked. A retry with the same `rotation_id` while the successor was never used (crash recovery) gets a fresh token. Theft: any other rotation from a token in grace, or any request with a token in grace after its successor has been used, revokes both tokens, returns the host to `pending` and is audited. A rotation leaves an older token in grace, so its later use is also detected (a trap). A `401` is never fixed by rotation, only by re-enrollment |
| Revocation | effective on the next request (token looked up in Postgres on every call) |
| Failure responses | unknown, expired and revoked tokens give the same `401` with the same work; a `host_id` mismatch gives `403` and an audit entry |
| Scope | a host token reaches only `/api/v1/ingest/*` |
| Analyst login | local accounts, argon2id, 12 to 128 characters, new passwords checked against a bundled common and breached password list (no external call); first admin from `ROGUE_BOOTSTRAP_ADMIN_*` while `users` is empty, forced change |
| Sessions | server-side in Postgres; cookie `__Host-rogue_session` (`Secure; HttpOnly; SameSite=Strict`, kept instead of Lax: alert links open signed out); 2 h idle, 12 h absolute; revoked on logout, password change, user disable and role change. `last_seen_at` is refreshed at most once a minute, and not at all by a request that carries `X-Rogue-Background` (the UI's unattended polls), so a forgotten tab cannot stay signed in |
| CSRF | `SameSite=Strict`, `X-CSRF-Token` HMAC, `Sec-Fetch-Site` must be `same-origin` when sent, `Origin` check (required on `/auth/login`, so login CSRF fails), JSON required on every unsafe cookie route (`415` otherwise) |
| Login lockout | untrusted attempts (no live device cookie of that user): per (user, IP) 5 failures in a 15-minute window lock that pair; per account 50 failures an hour stop untrusted logins for the hour (audited). Blocked attempts are not counted (login answers the generic `401`), so an attacker cannot extend a lock. A user with a trusted device cannot be locked out by attempts without that device; a user with no trusted device yet (e.g. the bootstrap admin before first login) can be, and `just user-unlock <email>` recovers. In compose every client appears as the Docker `front` gateway IP, so the per-IP limits are effectively global there and the device cookie is the protection. `users.failed_logins` and `locked_until` are unused. `audit_denied` writes at most 1 row per user, reason and minute |
| Device cookie | `__Host-rogue_device` (`Secure; HttpOnly; SameSite=Strict`), set at every successful login; 32 random bytes, sha256 in `trusted_devices`, bound to the user; lifetime `ROGUE_DEVICE_COOKIE_DAYS` (90), renewed on use; at most 20 per user (oldest evicted). A trusted login skips the per-IP login limit, the per-(user, IP) lock and the account backstop; wrong passwords count per device, and the 5th in a window deletes that device and clears the cookie. A password change deletes the user's other devices |
| Password guard | a wrong `current_password` on `POST /auth/password` is counted per session (any IP, separate from the login lockout); the 5th revokes the session and clears the cookie |
| Roles | `analyst` reads and triages; `admin` adds hosts, tokens, users, detection policies, groups, suppression and notification rules, and reads the audit log (exports: planned). Default deny; a test fails on any route without an auth dependency. An admin resets another user's password; resetting your own through `reset-password` is `409 self_reset` (you change it with `POST /auth/password`) |
| Rate limits | login 10/min per IP; enroll 10/h per IP; batches 120 requests/min per host (failures count twice) and 60 stored batches/min, at most 2 in flight; rotate 5/h per host; analyst API 600/min per user |

## 8. Deployment

Status: **built** for the services in the table below (`deploy/compose.yaml`, `deploy/compose.test.yaml`, `deploy/.env.example`, the `stack-*` recipes). Rows and recipes marked "planned" are not built. Compose project in `deploy/compose.yaml` with `deploy/.env.example`; Terraform later ([ADR 0001](adr/0001-compose-first-cloud-portable.md)).

### Services and profiles

| Service | Image | Ports | State | Profile |
|---|---|---|---|---|
| `db` | `postgres:17` | none | volume `pgdata` | default |
| `migrate` | `rogue-server` | none | none | default |
| `models` | `rogue-server` | none | `${ROGUE_MODELS_SOURCE}:/app/runs`, runs as `${ROGUE_MODELS_USER:-10001:10001}`; writes `serving/<run>` | default |
| `api` | `rogue-server` | `8000` internal (no metrics port yet; planned `9100`) | `../dist:/dist:ro` (sensor packages, if any); read-only fs, tmpfs `/tmp` | default |
| `worker` | `rogue-server` | `9101` internal | `${ROGUE_MODELS_SOURCE}:/app/runs:ro`; the `/exports` mount arrives with the export job (planned) | default |
| `notifier` | `rogue-server` | `9101` internal | none; SMTP settings and credentials by environment; networks `backend` and `mail` | default |
| `mailpit` | `axllent/mailpit` | `127.0.0.1:8025` (web UI and API) | in memory; accepts mail on `mail`-network `:1025` only | `mail` (development) |
| `proxy` | `rogue-web` (Caddy plus the SPA build, `deploy/proxy/Dockerfile`) | `${ROGUE_BIND_ADDR:-127.0.0.1}:${ROGUE_HTTP_PORT:-8080}→8080`, plain HTTP (Caddy runs as uid 65532 on an unprivileged port, no capabilities, read-only fs) | tmpfs `/data` and `/config` | default |
| `replay` | `rogue-server` | none | `../data:/data:ro`, `replay-state` (its host token), secret `replay_enroll_token` | `dev` |
| `worker-gpu` | `rogue-server:*-cu130` | `9101` internal | as `worker` | `gpu`; planned (the image can be built with `TORCH_FLAVOR=cu130`, no compose service uses a GPU) |
| `db-test` | `postgres:17` | `127.0.0.1:55432` | tmpfs; its own dev-only credentials (`ROGUE_TEST_DB_PASSWORD`), never the stack's | in `deploy/compose.test.yaml` (`just server-test`), not in the stack file |

- **Networks.** `front` (proxy; the proxy has the alias `${ROGUE_HOSTNAME}`; the only published port is the proxy's; the replay client and lab hosts also join it), `edge` (`internal: true`: proxy and api), `backend` (`internal: true`: api, worker, notifier, db, migrate; the worker has no egress), `egress` (`models` only, to reach GitHub), `mail` (`notifier` and `mailpit`, the notifier's way to the mail server). Clients on `front` go through the proxy and its limits and cannot reach `api:8000` directly.
- **Start order.** `db` healthy → `migrate` completed (it bootstraps the DB roles, then migrates, section 5) → `api` healthy; `models` completed (no DB needed) → `worker` healthy; `notifier` after `migrate`; `proxy` after `api`. A failing `models` stops only the worker; the UI shows "no scoring worker".
- **Healthchecks.** `db` `pg_isready`; `api` `GET /readyz` (Python one-liner, no curl in the image); `worker` and `notifier` `GET :9101/healthz` (the worker: loop beat under 60 s and model loaded); `proxy` Caddy admin endpoint.
- **Profiles.** Default: the stack above. `mail`: the development mail catcher, on through `COMPOSE_PROFILES` in the dev `.env`. `dev`: adds the replay client, which enrolls the `replay` host once and posts recorded sessions through the real ingest API; development mode only. `migrate` seeds a `replay` host from `ROGUE_DEV_ENROLL_TOKEN` (development only), which the replay client spends on its first run (a developer can also post sessions by hand with that token). `just stack-replay` writes the token from `deploy/.env` to `deploy/secrets/replay_enroll_token` (mode 0644 inside a 0700 directory, gitignored: compose ignores `uid`, `gid` and `mode` for file secrets, and the container user is not the host user) and compose mounts it as the secret `/run/secrets/replay_enroll_token`, so the token is not in the container environment or `docker inspect`. `gpu` (planned): `just stack-gpu` would start `worker-gpu` and scale `worker` to 0. `test`: throwaway Postgres, in `compose.test.yaml`.
- **Recipes.** `stack-env` (copy `.env.example`, write `ROGUE_ENV=production` and random secrets, including the four DB passwords; idempotent: a re-run keeps existing values, adds missing `CHANGE_ME` secrets, drops variables no longer in the template and refuses a profile switch without `--force`, which rotates everything; it prints names only and writes `deploy/.env` atomically with mode 0600), `stack-env-dev` (the same with the development values below and a random dev enroll token; a re-run keeps an existing token), `stack-up` (runs `deploy/stack_check.py` first: a non-loopback `ROGUE_BIND_ADDR` in every profile, a bind-mounted `ROGUE_MODELS_SOURCE`, an invalid `ROGUE_HOSTNAME` or `ROGUE_HTTP_PORT`, and a `ROGUE_PUBLIC_URL` that is not a bare origin or that the proxy would answer with `421`), `stack-down`, `stack-logs`, `stack-migrate`, `host-create`, `user-unlock`, `server-test`, `server-calibrate`, `server-presets`, `api-schema`, the `web-*` recipes, `stack-replay`, `stack-demo` (builds a label-blind file of 10 human and 10 AI held-out sessions from the pinned run's test split with `rogue_sensor.demo`, keeping the answer key in `data/local/`, then replays it; `dev` profile), `replay`, `sensor-*` and `lab-*`. Planned: `stack-gpu`, `stack-e2e` (compose end-to-end test) and `export-sweep`.
- **HTTP only.** Caddy serves plain HTTP on container port 8080 (`auto_https off`, no redirect, no HSTS) and answers only for `ROGUE_HOSTNAME`, `localhost` and `127.0.0.1`, each with the published port or without a port (a TLS front or load balancer sends a portless `Host`), and for `proxy:8080` (the service name on the `front` network, for containers such as the replay client); any other `Host` gets `421` without being proxied (DNS rebinding guard). The stack is for loopback use: `stack-up` refuses a non-loopback `ROGUE_BIND_ADDR` in every profile, because compose never has TLS. A TLS front on the same host proxies to `127.0.0.1:${ROGUE_HTTP_PORT}`; sensors over a network need that front first (section 14, question 28). `ROGUE_PUBLIC_URL` must be a bare `scheme://host[:port]` origin (no userinfo, path, query, fragment or backslash); `http` only when its host and `ROGUE_BIND_ADDR` are loopback, and `stack-up` also requires that host to be `ROGUE_HOSTNAME`, `localhost` or `127.0.0.1` and its port to equal `ROGUE_HTTP_PORT`; any other URL must be `https`. `ROGUE_HOSTNAME` must be a plain DNS name or IPv4 address (`[A-Za-z0-9.-]+`), since it is interpolated into the Caddyfile. There is no separate lab mode.

### Environment per service

No service uses `env_file:`; each lists its variables under `environment:`, so a secret reaches only the services that need it. Required variables are written `${VAR:?}` (compose aborts when unset or empty); optional ones `${VAR:-}` or `${VAR:-default}`, so an empty `GH_TOKEN`, `ROGUE_DEV_ENROLL_TOKEN` or `HF_*` never aborts `compose up`. The production check treats an empty value as unset. A compose-config test asserts the table below (`GH_TOKEN` appears only under `models`, `ROGUE_DB_ADMIN_URL` only under `migrate`, and each service's `DATABASE_URL` names its own role).

| Service | Receives (secrets in bold) |
|---|---|
| `db` | `POSTGRES_USER`, `POSTGRES_DB`, **`POSTGRES_PASSWORD`** |
| `migrate` | `ROGUE_ENV`, `ROGUE_PUBLIC_URL`, `ROGUE_BIND_ADDR`, `ROGUE_LOG_LEVEL`, **`ROGUE_DB_ADMIN_URL`**, **`DATABASE_URL`** = owner role, **`ROGUE_DB_OWNER_PASSWORD`**, **`ROGUE_DB_API_PASSWORD`**, **`ROGUE_DB_WORKER_PASSWORD`**, **`ROGUE_DB_NOTIFIER_PASSWORD`**, `ROGUE_BOOTSTRAP_ADMIN_EMAIL`, **`ROGUE_BOOTSTRAP_ADMIN_PASSWORD`**, **`ROGUE_DEV_ENROLL_TOKEN`** (dev only), `ROGUE_MODEL_RELEASE` |
| `models` | `ROGUE_MODEL_RELEASE`, **`GH_TOKEN`**, `HF_*`, `DO_NOT_TRACK` |
| `api` | `ROGUE_ENV`, `ROGUE_PUBLIC_URL`, `ROGUE_BIND_ADDR`, `FORWARDED_ALLOW_IPS`, `ROGUE_LOG_LEVEL`, **`DATABASE_URL`** = api role, **`ROGUE_SECRET_KEY`**, **`ROGUE_NAME_HMAC_KEY`**, `ROGUE_MODEL_RELEASE`, session, token and ingest-limit settings, `ROGUE_SENSOR_SERVER_URL`, `ROGUE_SENSOR_DIST_DIR`, the SMTP host, port, security and sender (to report whether mail is configured; never the credentials) |
| `worker` | `ROGUE_ENV`, `ROGUE_PUBLIC_URL`, `ROGUE_BIND_ADDR`, `ROGUE_LOG_LEVEL`, **`DATABASE_URL`** = worker role, `ROGUE_MODEL_RELEASE`, `ROGUE_MODELS_SOURCE` (checked), `ROGUE_DEVICE`, `ROGUE_SCORER`, scoring, retention and export settings (`ROGUE_EXPORT_DIR` is passed, the export job is planned), `OMP_NUM_THREADS`, `HF_*`, `DO_NOT_TRACK` |
| `notifier` | `ROGUE_ENV`, `ROGUE_PUBLIC_URL`, `ROGUE_BIND_ADDR`, `ROGUE_LOG_LEVEL`, **`DATABASE_URL`** = notifier role, the SMTP settings (**`ROGUE_SMTP_USERNAME`** and **`ROGUE_SMTP_PASSWORD`** reach only this service), `ROGUE_NOTIFY_MAX_PER_RULE_HOUR`, `ROGUE_NOTIFY_POLL_SECONDS` |
| `proxy` | `ROGUE_HOSTNAME`, `ROGUE_HTTP_PORT`, `ROGUE_PUBLIC_URL`, `ROGUE_INGEST_MAX_BODY_KB` |
| `replay` | `ROGUE_REPLAY_URL`; the enroll token is the compose secret `replay_enroll_token`, not an env var |

Each `DATABASE_URL` is built in compose from its role's password: `postgresql+psycopg://rogue_api:${ROGUE_DB_API_PASSWORD}@db:5432/${POSTGRES_DB}`, and likewise for `rogue_worker`, `rogue_notifier` and `rogue_owner`. `stack-env` generates URL-safe passwords, so no quoting is needed. `api`, `worker` and `notifier` never read `POSTGRES_PASSWORD` or the `ROGUE_DB_*_PASSWORD` variables, which is why their production check parses the password out of the URL. Only `migrate` reads the four role passwords and `ROGUE_DB_ADMIN_URL`, which compose derives from `POSTGRES_USER` and `POSTGRES_PASSWORD` (cloud: the secret manager injects the admin URL). In the cloud the secret manager injects each full URL.

### Development mode

`ROGUE_ENV` is `production` (also when unset) or `development`. `development` is accepted only if `ROGUE_PUBLIC_URL` is http or https on a loopback address or a `.localhost` name, and `ROGUE_BIND_ADDR` (the address of the published ports, passed to `api`, `worker` and `migrate` for this check; empty means `127.0.0.1`) is loopback (`127.0.0.0/8` or `::1`); otherwise the process exits with 78. The app enforces this itself, so a plain `docker compose up` is covered: the compose file's default port bindings are `127.0.0.1:`, and `stack-up` repeats the check before compose starts (plus the compose-only rules under "HTTP only"). It relaxes exactly:

- `ROGUE_SCORER=fake` and an unset or unpinned `ROGUE_MODEL_RELEASE` (with the fake scorer; `stack-env-dev` itself sets `ROGUE_SCORER=real` and `ROGUE_MODEL_RELEASE=authorship-20261127-135749`);
- `ROGUE_LOG_LEVEL=debug`;
- a local or bind-mounted `ROGUE_MODELS_SOURCE` (`stack-env-dev` sets `../runs`, which reuses the cached release tarball, and `ROGUE_MODELS_USER` to the invoking `uid:gid` so `models` can write `runs/serving/`);
- `ROGUE_DEV_ENROLL_TOKEN` (a random `rge_<id>.<secret>` from `stack-env-dev`, single-use, bound to the `replay` host, 24 h TTL, seeded by `migrate` only while no `replay` host exists, so a re-run never revives a used token; the `replay` service of the `dev` profile consumes it);
- `dev-only-` or short secret values if set by hand (`stack-env-dev` still generates random ones);
- OpenAPI and the docs UI without admin login.

It does not relax the https rule for non-loopback URLs, host-token and analyst authentication, CSRF, request limits, re-scrubbing, the DB role split, grants or model verification (when the real scorer runs).

### Caddy and Postgres settings

- **Sensor downloads.** The api serves `GET`/`HEAD /downloads/sensor/{name}` (unauthenticated, outside `/api`, no secrets) from `ROGUE_SENSOR_DIST_DIR=/dist/sensor`: `SHA256SUMS` and the names it lists, opened with `O_NOFOLLOW` and served only when they are regular files, so a symlink in `dist/sensor` is never followed. Caddy proxies only a whole-path allow-list (`SHA256SUMS`, `rogue-sensor-<version>-linux-<arch>.tar.gz`, one segment, GET and HEAD) to the api and answers anything else under `/downloads` with `404`. The proxy no longer mounts `dist` and has no `file_server` for it (Caddy's follows symlinks); only the api mounts `../dist:/dist:ro`.
- **Caddy.** `/api/*` and the `/downloads/sensor/` allow-list to `api:8000`, everything else from the SPA build; `request_body max_size` = the compressed limit; headers and CSP from section 9; the access log to stdout with `log_credentials` left off, and a test checks that a canary token never appears in proxy logs (phase 2, with the first authenticated routes). The healthcheck uses the admin endpoint.
- **Postgres.** `log_statement=none`, `log_parameter_max_length=0`, `log_parameter_max_length_on_error=0`, so no command text reaches the database log; `log_min_duration_statement=-1`.
- **Image and torch.** The `rogue-server` image installs the serving subset of the `ml` group (torch, transformers, scipy; training and notebook packages are skipped). `TORCH_FLAVOR=cpu` (the default, build arg and `.env` variable) skips the locked `cu130` torch and every CUDA package and installs the CPU wheel from the PyTorch CPU index; `cu130` keeps the locked CUDA torch (for the planned `worker-gpu`; no compose service uses a GPU). The CPU image is about 515 MB of image content (2.4 GB of disk). Library caches (`HF_HOME`, `XDG_CACHE_HOME`) point at the tmpfs because the root fs is read-only.

### `.env.example` variables

Secret values in `.env.example` are `CHANGE_ME`, which the production check refuses; `just stack-env` fills random values. (c) means compose-only: the app never reads it. Required: `yes` is `${VAR:?}` in compose (aborts when unset or empty), `no` is `${VAR:-}` or `${VAR:-default}`; a `no` variable that production needs (`ROGUE_MODEL_RELEASE`, the bootstrap admin) is enforced by the production check or by `migrate`, where empty counts as unset.

| Name | Example or default | Required | Secret | Purpose |
|---|---|---|---|---|
| `ROGUE_ENV` | `production` (also when unset), or `development` | no | no | `development` relaxes only the list in "Development mode" |
| `ROGUE_PUBLIC_URL` | `http://localhost:8080` | yes | no | origin check, cookies, links, CSP; `http` only when its host and `ROGUE_BIND_ADDR` are loopback, otherwise `https`; loopback or `.localhost` in development |
| `ROGUE_HOSTNAME` (c) | `localhost` | yes | no | the Host the proxy answers for (besides `localhost` and `127.0.0.1`; with or without the port), `front` alias; a plain DNS name or IPv4 address |
| `ROGUE_BIND_ADDR` | `127.0.0.1` | no | no | address for published ports (compose default `127.0.0.1`); must be loopback, since compose has no TLS (sensors over a network need a TLS front, section 14, question 28). `api`, `worker` and `migrate` read it only to refuse development mode on a non-loopback value |
| `ROGUE_HTTP_PORT` (c) | `8080` | no | no | published port (plain HTTP) |
| `ROGUE_EDGE_SUBNET` (c) | `172.29.77.0/24` | no | no | fixed subnet of the `edge` network |
| `FORWARDED_ALLOW_IPS` | the `edge` subnet | no | no | proxies whose `X-Forwarded-*` are trusted; set in the cloud |
| `ROGUE_LOG_LEVEL` | `info` | no | no | `debug` refused in production |
| `POSTGRES_USER`, `POSTGRES_DB` (c) | `rogue`, `rogue` | yes | no | database init |
| `POSTGRES_PASSWORD` (c) | `CHANGE_ME` | yes | yes | superuser password; read by `db` and by compose, which builds `ROGUE_DB_ADMIN_URL` from it for `migrate` only; never by `api` or `worker` |
| `ROGUE_DB_ADMIN_URL` | compose derives `postgresql+psycopg://${POSTGRES_USER}:…@db:5432/${POSTGRES_DB}`; cloud: the RDS or Cloud SQL admin URL from the secret manager | yes | yes | given only to `migrate`, which creates or updates the four roles with it (section 5); `api`, `worker` and `notifier` refuse to start if it is present |
| `ROGUE_DB_OWNER_PASSWORD`, `ROGUE_DB_API_PASSWORD`, `ROGUE_DB_WORKER_PASSWORD`, `ROGUE_DB_NOTIFIER_PASSWORD` | `CHANGE_ME` | yes | yes | passwords `migrate` sets on `rogue_owner`, `rogue_api`, `rogue_worker`, `rogue_notifier`; compose also puts each into its `DATABASE_URL` |
| `DATABASE_URL` | `postgresql+psycopg://rogue_api:…@db:5432/rogue`; per service it is that service's role (section 8, environment per service); cloud adds `?sslmode=verify-full` | yes | yes | one role per process; the production check parses the password out of the URL |
| `ROGUE_SECRET_KEY` | `CHANGE_ME` (generated, 32+ chars) | yes | yes | CSRF HMAC; rotating invalidates CSRF tokens only |
| `ROGUE_NAME_HMAC_KEY` | `CHANGE_ME` (generated, 32+ chars) | yes | yes (not from enrolled hosts) | key for `name_hmac`, served by `/ingest/config`; pseudonymity only (section 4); rotating breaks user correlation across the change |
| `ROGUE_BOOTSTRAP_ADMIN_EMAIL` | `admin@rogue.localhost` | no | no | first admin, only while `users` is empty; `migrate` fails if it is empty then |
| `ROGUE_BOOTSTRAP_ADMIN_PASSWORD` | `CHANGE_ME` | no | yes | as above; forced change at first login |
| `ROGUE_SESSION_IDLE_MINUTES`, `ROGUE_SESSION_ABSOLUTE_HOURS` | `120`, `12` | no | no | analyst session limits |
| `ROGUE_ENROLLMENT_TTL_HOURS`, `ROGUE_HOST_TOKEN_TTL_DAYS`, `ROGUE_TOKEN_ROTATION_GRACE_HOURS` | `24`, `90`, `24` | no | no | token lifetimes |
| `ROGUE_DEVICE_COOKIE_DAYS` | `90` | no | no | lifetime of the trusted-device cookie `__Host-rogue_device` (renewed on each login with it) |
| `ROGUE_MODEL_RELEASE` | `authorship-20261127-135749` | no | no | pinned release tag; must be in `RELEASES`; production refuses an empty value |
| `GH_TOKEN` | empty | no | yes | needed by `models` only when the cache is empty (it then fails with a clear message); fine-grained PAT, read-only Contents on the private repo (expires; may need org approval); only the `models` service gets it (per-service `environment:`), never an `env_file:` or a build `ARG` |
| `ROGUE_MODELS_SOURCE` | `model-cache` | no | no | named volume for `models` and `worker`; in development `../runs` to reuse a local pull; production refuses a value with `/` or a leading `.` |
| `ROGUE_DEVICE` | `cpu` | no | no | `cpu`, `cuda`, `auto`; `auto` maps to `device=None` for `Predictor` |
| `ROGUE_SCORE_BATCH`, `ROGUE_WORKER_CLAIM_SESSIONS`, `ROGUE_WORKER_POLL_SECONDS` | `64`, `8`, `2` | no | no | worker tuning (256 on GPU) |
| `ROGUE_SCORER` | `real` | no | no | `fake` (hash-based) for tests; refused in production |
| `ROGUE_RETENTION_DAYS`, `ROGUE_AUDIT_RETENTION_DAYS`, `ROGUE_INGEST_BATCH_RETENTION_DAYS` | `30`, `365`, `30` | no | no | event sweep; audit sweep; ingest batch ids (floors 7, 90, 7) |
| `ROGUE_EXPORT_DIR` | `/exports` | no | no | export target; later a bucket URL. Set and passed to the worker, but nothing writes there yet (the export job is planned) |
| `ROGUE_EXPORT_SOURCE` (c) | `../data/local` | no | no | planned: bind mount for exports; not in `.env.example` until the export job exists |
| `ROGUE_INGEST_MAX_BODY_KB`, `ROGUE_INGEST_MAX_INFLATED_KB`, `ROGUE_INGEST_MAX_EVENTS` | `1024`, `4096`, `1000` | no | no | ingest limits (compressed body, decompressed body, events per batch) |
| `ROGUE_SCRUB_POOL_SIZE` | `4` | no | no | re-scrub worker processes of the api (a timed-out one is killed and respawned) |
| `ROGUE_SCRUB_BUDGET_RETRIES` | `3` | no | no | attempts of one `batch_id` the 5 s scrub budget may refuse with `503` (1 to 10); the last one is accepted with the unfinished events quarantined |
| `ROGUE_INGEST_MAX_INFLIGHT_PER_HOST` | `2` | no | no | `/batches` requests one host may have in flight in an api process (1 to 16); more get `429` before the body is read |
| `DO_NOT_TRACK`, `HF_HUB_DISABLE_TELEMETRY` | `1`, `1` | no | no | no library telemetry |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1`, `1` | no | no | load from the local run dir only |
| `OMP_NUM_THREADS` | `4` | no | no | CPU scoring threads |
| `ROGUE_DEV_ENROLL_TOKEN` | `rge_<id>.<secret>`, random per `stack-env-dev`; empty in production | no | yes (dev) | single-use, bound to the `replay` host, seeded by `migrate` only while no `replay` host exists; refused (non-empty) in production. The `dev` profile's replay client consumes it |
| `ROGUE_SENSOR_SERVER_URL`, `ROGUE_SENSOR_DIST_DIR` | `http://proxy:8080`, `/dist/sensor` (set by compose) | no | no | the server URL the Add host dialog writes into the install steps (empty: the browser's origin), and where the api finds sensor packages |
| `ROGUE_SMTP_HOST`, `_PORT`, `_SECURITY`, `_USERNAME`, `_PASSWORD`, `_FROM`; `ROGUE_NOTIFY_MAX_PER_RULE_HOUR`, `ROGUE_NOTIFY_POLL_SECONDS` | unset (no email) | no | `_PASSWORD` | the `notifier`'s mail settings (section 5, Notifications); commented out in `.env.example` |
| `ROGUE_REPLAY_URL` | `http://localhost:8080` | no | no | replay target of `just replay` and the `replay` service (compose sets `http://proxy:8080`); not in `.env.example` |
| `COMPOSE_PROJECT_NAME`, `COMPOSE_PROFILES`, `ROGUE_IMAGE_TAG`, `TORCH_FLAVOR` (c) | `rogue`, empty, `dev`, `cpu` | no | no | compose and build settings |

The ingest limits in section 4 are fixed by the contract; the three variables above let a deployment lower them, and the server refuses values above the contract.

### Production-mode check

`Settings.check_production()` runs in `api`, `worker`, `notifier`, `migrate` and `models`. An empty value counts as unset (compose passes optional variables as empty). When `ROGUE_ENV` is `production` or unset, the process exits with code 78 and a list of offending variable names (never values) if:

- `ROGUE_SECRET_KEY` or `ROGUE_NAME_HMAC_KEY` is `CHANGE_ME`, starts with `dev-only-` or is shorter than 32 characters;
- the password parsed out of `DATABASE_URL` (the app never sees `POSTGRES_PASSWORD`) is a placeholder or dev value or shorter than 24 characters, or the URL's user is not the process's own role (`rogue_owner` for `migrate`, and so on), or the bootstrap password is empty or a dev value while `users` is empty;
- `ROGUE_PUBLIC_URL` is not https (http passes only when its host and `ROGUE_BIND_ADDR` are both loopback), or `ROGUE_LOG_LEVEL=debug`;
- `ROGUE_MODEL_RELEASE` is unset or not in `RELEASES`, or `ROGUE_MODELS_SOURCE` contains `/` or starts with `.`;
- `ROGUE_DEV_ENROLL_TOKEN` is non-empty or `ROGUE_SCORER=fake` is set;
- `ROGUE_DB_ADMIN_URL` is present in `api` or `worker`; in `migrate`, its password or any `ROGUE_DB_*_PASSWORD` is empty, a placeholder or a dev value, or a role password is shorter than 24 characters.

With `ROGUE_ENV=development` the check instead enforces the loopback or `.localhost` `ROGUE_PUBLIC_URL` and the loopback `ROGUE_BIND_ADDR` rules. `just stack-env` writes production with random secrets, so the lab stack cannot start in development mode by default.

### Cloud mapping

Unchanged in the cloud: images, env names, ports, health paths, one-shot commands, schema, queue, auth. Changed: secret values come from the secret manager, each role's `DATABASE_URL` points to managed Postgres (only `migrate` also gets `ROGUE_DB_ADMIN_URL`, the managed admin user), and TLS ends at the load balancer (no `proxy`) but is re-established to the container, below. Sensor VMs keep the same token flow against the new hostname and CA.

| Concern | AWS | GCP |
|---|---|---|
| `api` + static | ECS Fargate behind ALB with an HTTPS target group to `api` (self-signed certificate made at task start; the ALB does not validate it); `/api/*` to `api`, static from S3 and CloudFront or the `rogue-web` image; health `/readyz` | Cloud Run behind an external Application LB; the load balancer to Cloud Run hop is Google-managed (unverified that this meets the no-plaintext rule); static from GCS and CDN |
| `worker` | ECS service without LB; GPU on ECS EC2 or EKS | GKE, or a Cloud Run worker pool, or Cloud Run with CPU always allocated and min instances 1 (both unverified) |
| `migrate` | ECS RunTask before deploy | Cloud Run Job before deploy |
| `models` | ECS RunTask populating a volume, or bake the release into the image | bake the release into the worker image at build time (a Cloud Run Job cannot easily populate a volume) |
| Postgres | RDS for PostgreSQL | Cloud SQL for PostgreSQL; `sslmode=verify-full` needs a DNS-name server certificate (CAS-based instances) or the Auth Proxy (unverified) |
| Secrets, images, TLS, logs | Secrets Manager, ECR, ACM, CloudWatch | Secret Manager, Artifact Registry, managed certificate, Cloud Logging |
| `FORWARDED_ALLOW_IPS` | the ALB subnets | behind Cloud Run's front end there is no LB subnet to list; the right value is unverified |
| Exports, model mirror (later) | S3 | GCS |

- **TLS inside the VPC.** Bearer tokens, cookies and command text must not cross the VPC in plaintext, so the AWS target group is HTTPS (traffic is encrypted, but an active attacker inside the VPC is not stopped because the ALB does not validate the certificate; accepted risk). The GCP hop is recorded as Google-managed and unverified.
- **Model delivery.** Bake the release into the worker image (GitHub token as a BuildKit `--secret`, never an `ARG`, so it is not in the image history) or populate a volume before start. Either way the worker verifies the extracted files against the per-file manifest at startup (section 5); the pin alone does not protect a path that is never checked.
- **Exports.** `ROGUE_EXPORT_DIR` is a compose bind mount of `data/local/`. The export-download route works only for local files until the export directory can be a bucket URL (later).
- Poolers (RDS Proxy, PgBouncer) are safe because only transaction-level locks are used.

## 9. Security and threat model

Status: the server, UI and sensor controls are built, except those tied to planned parts (exports, the metrics endpoint). The audit-log actions for export create and download apply when exports are built.

### Server and UI (STRIDE-lite)

| Threat | Example | Controls |
|---|---|---|
| Spoofing | stolen host token; forged sessions; credential stuffing; a thief rotating a stolen token | hashed, revocable, rotating tokens scoped to one `host_id`; any other rotation from a token in grace, or its use after its successor was used, revokes both (theft); login lockout per (user, IP) with an account backstop, Origin and `Sec-Fetch-Site` checks, rate limits; audit of `last_ip` changes, including at rotation |
| Tampering | altered or replayed batches; SQL injection; a database role dropping the audit trigger | TLS only (also inside a cloud VPC); idempotency on `batch_id` and `(session, seq)`, first write wins; Pydantic strict models with `extra=forbid`; parameterized queries; per-process DB roles, and an audit log the runtime roles cannot update or delete |
| Repudiation | analyst denies closing an alert | `audit_log` and `alert_events` with actor, time, IP |
| Information disclosure | secrets in command text; leaks via logs, errors, exports; the scorer reading capture context | host redaction, server re-scrub and quarantine; no text in logs or errors (Postgres and Caddy settings in section 8); `Cache-Control: no-store` on `/api`; exports admin-only and audited; 30-day retention that also covers notes and exports; worker network without egress and no DB privilege on context tables |
| Denial of service | gzip bombs; oversize or deeply nested JSON; ReDoS in the server scrub; ingest floods; queue flooding; a poison job | streaming body cap, bounded inflation, gzip-only, depth and key caps (section 4); scrub in a process pool with a hard kill and a per-host cap on pool workers; per-host rate limits, one job per session, `attempts` counted on claim |
| Elevation | analyst reaches admin routes; IDOR; stored XSS from command, host or user text; code execution from a model artifact | default-deny route test; role dependency; UUIDs plus role checks; React text nodes only; the worker verifies every extracted file against the per-file manifest before loading, never loads pickles (`tfidf=False`), and refuses a bind-mounted model source in production; non-root, read-only containers |

### Sensor

Status: **built** (`sensor/package/`, `src/rogue_sensor/`).

| Threat | Example | Controls and residual risk |
|---|---|---|
| Privilege | compromised capture or agent; a local process posing as capture | split by privilege: capture runs as `rogue-capture` with `CAP_BPF` + `CAP_PERFMON` only, no network, no token; the agent runs as `rogue`, holds token and network, no capabilities. Capture owns the socket in a 0750 runtime directory, so only root or `rogue-capture` can pose as capture, and serves only the agent uid (`SO_PEERCRED`), so no other local user can read raw text. Both units sandboxed (below); no `CAP_SYS_ADMIN`, no `CAP_SYS_PTRACE` in v1 |
| Tampering | root on the host unloads probes, stops units, edits the spool | root wins. Mitigations: 60 s heartbeat and a "sensor silent" warning after 3 misses; capture does not re-check its BPF links in v1 (an unloaded probe shows only as missing records); spool HMAC chain is v2. A sandbox-escaped agent gaining root is the lab threat, so silence itself is a signal |
| Evasion | direct `execve`, `python -c`, scripts, copied bash, `busybox sh -c`, `exec -a`, `prctl` rename, symlinked bash, fish, interactive zsh, `--noediting`, stdin bash, `LD_PRELOAD` shims, event flooding, an attacker-controlled container rootfs | surfaces as context, gap counters or `dropped`, never as a score (gap table in section 3). `exec -a`, `prctl` and a symlink, hardlink or rename of a known shell do not defeat shell detection, which is `(mnt_ns, dev, ino)` learnt from a canonical shell path. **Residual:** a copied shell at a non-canonical path hides a `-c` string (it shows as `exec` only); in a container whose image makes `/bin/bash` another program, that program counts as a shell, so the `bash -c` units it spawns are nested and skipped (the `skipped` rows stay visible per session); dropped or rate-limited parent execs only cause extra scoring (counted as unresolved causes, section 4). Human-styled text is a model limitation, not a sensor one |
| Scrub evasion | an agent on the host precedes its real commands with slow-to-scrub text (about 10-20 lines of 250 ms plus a respawn each) so that, on the last retry of a batch, the server's 5 s budget is spent and the events after it are quarantined as `scrub_budget` and never scored. The original text never leaves the host unredacted or is stored, but the commands go unscored | the gap is a per-session signal: `sessions.scrub_quarantined` counts such events, and the `scrub_evasion` alert fires for any session above 0 regardless of score (section 5). The host counters `scrub_timeouts` and `scrub_budget_refusals` also show it, in the host health "late redaction" condition |
| Adversarial input | text crafted to break parsing or the scrubber (ReDoS) | fixed-size BPF structs, bounded parsing, no evaluation of text; the host has no runtime scrub budget (Python `re` cannot be interrupted), so it relies on the bounded scrub input (16 KiB + 4096 characters), the 64 KiB per-pattern ReDoS CI test, and `CPUQuota`; the server uses a hard-kill process pool (section 4) |
| Secrets on disk | token or raw text read from the host | token file owned by `rogue`, mode 0600, in a 0700 directory (accepted for the lab: the threat is other non-root users, and root can read anything anyway); enrollment token read from stdin, never argv (our own exec capture would see it); spool holds redacted text only; quarantined batches are capped and expire; `LimitCORE=0` (unredacted text sits in agent memory); no swap or encrypted swap |
| Replay and flooding | attacker replays old batches | `batch_id` idempotency; token revocation; server rate limits |

**Hardening** (both systemd units, as shipped in `sensor/package/systemd/`): `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp`, `PrivateDevices`, `ProtectKernelModules`, `ProtectKernelLogs`, `ProtectKernelTunables`, `ProtectControlGroups`, `ProtectClock`, `ProtectHostname`, `RestrictNamespaces`, `RestrictRealtime`, `RestrictSUIDSGID`, `LockPersonality`, `MemoryDenyWriteExecute`, `SystemCallArchitectures=native`, `UMask=0077`, `LimitCORE=0`, `MemoryMax=256M`, `CPUQuota=20%`. Per unit:

- **Capture** (`User=rogue-capture`, `Group=rogue`): `CapabilityBoundingSet=CAP_BPF CAP_PERFMON` and `AmbientCapabilities=CAP_BPF CAP_PERFMON`; `SystemCallFilter=@system-service bpf` minus `capset` and `@setuid`; `ProtectProc=invisible` and `ProcSubset=pid` (capture reads only `/proc/self`; the boot id, under the hidden `/proc/sys`, comes from systemd as `--boot-id %b`, and capture refuses to start without one); `RestrictAddressFamilies=AF_UNIX`; `IPAddressDeny=any`; `ConditionPathExists=/sys/kernel/btf/vmlinux`.
- **Agent** (`User=rogue`): an empty `CapabilityBoundingSet=` and `AmbientCapabilities=`; `ProtectProc=invisible`; `SystemCallFilter=@system-service` minus `@privileged`; `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`; `IPAddressDeny=any` with `IPAddressAllow=localhost` plus a drop-in written by `rogue-sensor enroll`, `start` and `restart` that holds the server's resolved addresses and the `/etc/resolv.conf` resolvers. A server that changes address needs `rogue-sensor restart`.

Differences from the plan (M3): the deny lists exist because a filter that allows `capset` makes systemd keep `CAP_SYS_ADMIN` past the user switch to install it, which fails in a container; neither service changes uid or capabilities. The package adds root-run code paths: `install.sh`, `uninstall.sh` and the `enroll`, `start`, `stop`, `restart` and `uninstall` CLI commands run as root and do the agent's part as `rogue` (a child process with `rogue`'s uid and gid, no supplementary groups and a fixed environment). `/opt/rogue` is root-owned and not writable by either service user, and the launcher runs the bundled Python with `-I -B` (no environment, user site or cwd on the path, no bytecode written). Excluding the whole `rogue` uid from capture (section 3) means a process running as `rogue` is invisible; it would already hold the host token, so this adds nothing beyond agent compromise, which is the same residual as tampering above.

systemd `LoadCredential=` for the token, with a root-run rotation, is a later hardening option (section 14, question 4).

### CSP and headers

CSP, set by the proxy or CDN for the SPA (API responses get it from the app):

```
default-src 'none'; script-src 'self' 'sha256-<theme script>'; style-src 'self'; img-src 'self' data:;
font-src 'self'; connect-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'self';
frame-ancestors 'none'; object-src 'none'
```

The hash is of the inline theme script from DESIGN.md. React sets styles through the DOM API, which `style-src 'self'` allows; the Playwright test asserts zero CSP violations.

Other headers: `Strict-Transport-Security` (set by the TLS front; the plain-HTTP compose proxy sends none), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=(), usb=(), payment=()`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `Cache-Control: no-store` on `/api`, immutable on hashed assets, `no-cache` on `index.html`. No CORS: same origin only. In the cloud these become a response-headers policy on the CDN or LB.

### Logging rules

- Never logged, on the host or the server: tokens, any command text (raw or redacted), prompt strings, argv, environment, request bodies and headers.
- Logs carry counts, ids and error classes. Exceptions are logged by type, never `repr(event)`. FastAPI's 422 handler drops `input` from validation errors. A logging filter masks `rg[eh]_[\w.-]+` as a backstop.
- Postgres runs with `log_statement=none` and `log_parameter_max_length=0` (also `_on_error`); Caddy keeps `log_credentials` off (section 8).
- Command text could appear only at `debug`, which production refuses.

### Audit log

Append-only for the runtime roles (`INSERT` and `SELECT` only; the purge is a `SECURITY DEFINER` function), with no command text or secrets: login success and failure, logout, password change, user create, role change and disable, host create, enroll, rotate (with a `last_ip` change), theft suspicion, revoke and disable, token issuance (never the value), a job re-queued after `failed` (with its old `attempts`), alert status, verdict and note, export create and download, retention purges (counts), release activation, authorization denials (including `host_id` mismatch), and `late_redaction` events per host. An optional toggle logs `session.view`. Kept 365 days.

## 10. Privacy and data retention

The data is the activity of lab users and agents: commands may reveal names, paths, hosts and, despite redaction, secrets. Analysts read it. The lab deployment is for users who know that their sessions are monitored.

| Collected | Never collected |
|---|---|
| Redacted command text of typed lines and `sh -c` strings; redacted `exec` argv (context) | Unredacted text off the host; it exists only in memory and on the capture socket |
| Per session: uid, `name_hmac`, start and end, anchor command name, TTY flag | User names in clear (only `name_hmac`) |
| Per event: pid, ppid, command name, parent command name, TTY flag, timestamp | Working directory (v1), environment variables, file contents |
| Host name, source IP, versions, capture counters | Keystroke timing, text of `read -e` and `select` prompts, passwords typed at non-shell prompts, network payloads |

- **Redaction.** On the host the agent runs the training scrubber `rogue_data.scrub.scrub`, after joining lines and bounding the scrub input, then cuts to the length limit, before disk or network ([ADR 0003](adr/0003-on-host-redaction-parity.md)); text already cut upstream (the kernel's argv or line bound, the agent's exec argv budget) loses its last token before scrubbing. The server's re-scrub uses the same `rogue_data.scrub` module (`SCRUBBER_VERSION`). Placeholders are typed (`<REDACTED:kind>`) and `redactions` counts them. The server re-scrubs every string; a hit quarantines the event. `clean` runs only on the server, at scoring time.
- **`name_hmac`.** HMAC-SHA256 with the per-deployment key `ROGUE_NAME_HMAC_KEY`, first 16 hex characters. It correlates one user across hosts without storing the name. It is pseudonymity only: the key is served to every enrolled host, so a compromised lab VM can test name guesses, and command text (`/home/alice`) still names users.
- **Retention.** `ROGUE_RETENTION_DAYS` = 30 by default. A daily sweep in the worker deletes `events` (cascading to context and scores) of sessions whose `last_received_at` (the server's receive time, not the event time, so back-dated or future-dated timestamps cannot keep or shorten retention; migration 0014) is older, and clears the text of analyst notes on their alerts (notes are capped at 500 characters, and the UI says not to paste command text); the session row stays with `purged_at`, counts and aggregates, as do alerts (numbers and verdicts, no text). `audit_log` is kept 365 days. `ingest_batches` (batch ids for idempotency and rate limits, no text) are kept 30 days (`ROGUE_INGEST_BATCH_RETENTION_DAYS`, floor 7, the host spool's limit) and purged by `purge_ingest_batches` in the same daily sweep. On hosts, unsent spool data older than 7 days is dropped. All three periods are configurable through env.
- **Export to the raw table (planned; the `exports` table exists, no export job or route does).** An audited admin export would write a parquet in the `rogue_data/schema.py` columns to `data/local/captured_<date>.parquet`: `source="rogue_lab"`, `provenance="captured"`, `trajectory_id` = session, `step` = position among scored-kind events, `command` = redacted `text`, `group` = `rogue_lab/<host>/<root session id>`, where the root is the start of the `parent_session_id` chain, so rotated segments of one session never straddle splits. `author` comes from the verdict (`agent` → `ai`, `human` → `human`; `mixed` or none → `unknown`; per-event labels for takeover sessions are later work). Only `typed_line` and `shell_c`; never `exec`, quarantined events or `replay` hosts; capture-path context is not exported.
- **Exports outlive the sweep (planned).** Each export would record `delete_after`; the worker's housekeeping would remove expired files (`just export-sweep`, not yet in the justfile, would run the same function by hand). Captured sessions stay in `data/local/` (gitignored) unless redistribution is cleared.

Status: retention (events, notes, audit log, ingest batches) is built and runs in the worker's daily housekeeping. Export is planned.

## 11. Observability

Status: logs, health endpoints, worker heartbeats and host health are built. The metrics endpoints are planned.

- **Logs.** JSON to stdout: `ts, level, logger, msg, request_id, route, status, duration_ms, host_id, user_id, job_id`. Content rules in section 9. The sensor logs to the journal with counts and ids only.
- **Health.** `/healthz` (process up), `/readyz` (DB reachable, schema at head, and the active release's `scrubber_version` equal to the api's `SCRUBBER_VERSION`; the runtime guard for a non-active release worker is planned). `/readyz` answers only `ok` or `not ready` (503); the reason goes to the log. Workers write heartbeat rows; the worker's own health port is `:9101/healthz`; `GET /model` shows queue depth (`queued`, `running`, `failed`) and the oldest queued job's age.
- **Host health** on the Hosts view, derived from `hosts` and the latest `capture_stats`:

| Condition | Rule |
|---|---|
| Silent | no batch or heartbeat for 3 minutes (3 missed heartbeats) |
| Capture loss | `lost` or `dropped` increased |
| Gaps | `commands_without_text`, `truncated` or `unresolved_causes` increased |
| Scrubber mismatch | batch `scrubber_version` differs from the active release's |
| Late redaction | the server re-scrub changed any event, or timed out |
| Clock skew | `abs(received_at − sent_at)` above 120 s |

- **Metrics** (planned; none exist yet. Prometheus on `:9100` api and `:9101` worker, internal only; note that `:9101` currently serves only the worker's `/healthz`): `rogue_ingest_batches_total{result}`, `rogue_ingest_events_total{kind}`, `rogue_late_redactions_total`, `rogue_unresolved_causes_total`, `rogue_hosts_silent`, `rogue_jobs_queued`, `rogue_oldest_unscored_seconds`, `rogue_score_batch_seconds`, `rogue_alerts_opened_total{severity}`, `rogue_http_request_seconds{route,status}`, `rogue_auth_failures_total{kind}`. An optional `obs` profile (Prometheus) is later. The sensor opens no listening port; its counters travel in `capture_stats`.
- **Per-session capture gaps** are not shipped in v1 (`capture_stats` is per batch); the UI states gaps at host level.

## 12. Testing and evaluation

Status: server, web and sensor tests are built (`tests/server/`, `web/src/**/*.test.ts(x)`, `web/e2e/smoke.spec.ts`, `tests/sensor/`, `tests/lab/`, the Go tests in `sensor/`; `just test`, `just server-test`, `just web-test`, `just web-e2e`, `just sensor-test`) and the lab checks run by hand in lab-host containers (`just lab-capture-check`, `lab-agent-check`, `lab-install-check`). The single `lab-fidelity` recipe, the overhead row on a lab VM and the compose end-to-end test are planned. Not built: Schemathesis on ingest, and a check that the committed OpenAPI file matches the app (`just api-schema` generates `web/openapi.json`, which the web client types come from). The prototype metrics at the end are all TODO.

| Level | What | Where |
|---|---|---|
| Unit, sensor | argv → `shell_c` parser table; readline and boundary joiner; sessionizer (tty login, `setsid` harness children, idle split, pid reuse, restart gives the same ids); `cause` and `is_shell`, including the nested-unit rule (a typed `bash -c` and `bash -c` inside `bash -c` are nested; a human-typed `claude` that spawns `bash -c` through a non-shell process is not nested and is scored; shell → non-shell → shell breaks the chain; lines typed in a subshell are never nested); shell identity per mount namespace (`exec -a`, comm rename, symlink and hardlink; the same binary in two namespaces; busybox: `sh` is a shell, `ls` is not); `SO_PEERCRED` rejection of a foreign uid; spool caps, quarantine expiry and counters; transport against a fake transport (retry with a fake clock, 401 stops shipping, 413, 429, byte-identical retries); decode of golden binary records from Go tests; every batch the agent and replay build validates against the server's ingest models (oversized text, argv and names, split batches, a host clock ahead) | pytest in CI, no root |
| Redaction (server and host) | `tests/scrub/golden.jsonl` (`rogue-sensor selftest` checks a canary with the bundled scrubber); property tests (idempotence, no planted canary survives); a 64 KiB per-pattern ReDoS timing test (the host scrubs at most 16 KiB + 4096 characters); a server pool test (a pathological string is killed and quarantined as `scrub_timeout`); a no-plaintext-at-rest test over spool, journal and socket captures | CI |
| Unit, server | aggregation, CUSUM, severity, token hashing, scrub re-check and the per-host pool cap, settings check, `cause` resolution (unknown cause gives `nested_in` null and a count; cross-session cause; `cause.seq` not below `seq` is `422`), the unwrap table (golden raw-to-inner pairs including `'\''` quoting; a string with a command after the wrapper does not match; a matching rule with no extractable inner is `skipped`; an unmatched string without a harness marker is scored as is, one with a marker is `skipped` (`unwrap_unmatched_marker`); `unwrap_version` on every score; exit 78 on a missing or mismatched table; ReDoS timing of every rule) | pytest, no DB |
| DB | ingest idempotency and concurrency, two workers on one queue, lease expiry (`attempts` rises on every claim; a stale worker's finish is rejected), a `failed` job re-queued by new events (`attempts` reset, audit entry), dedup, retention, rate limits, the grant matrix of the four roles, the `migrate` role bootstrap run twice (idempotent, a changed password applies). Real Postgres (`db-test` or a CI service), not SQLite | pytest |
| Contract and security | committed `openapi.json` matches the app; Schemathesis on ingest; every route has an auth dependency; role matrix; CSRF and Origin (login included); revoked, expired and rotated tokens, a same-`rotation_id` retry, a second rotation from a token in grace, and a request with a token in grace after its successor was used; limits (413, 415, a gzip bomb, deep or wide JSON, unknown `redactions` keys, NUL); a canary secret and canary command must not appear in logs or error bodies; compose-config test of the per-service environment (required and optional variables); development mode refused on a non-loopback `ROGUE_BIND_ADDR` | pytest |
| Model | the `fake` scorer keeps CI model-free; one `model`-marked test loads the real pinned release and checks parity with the library's scores (needs `GH_TOKEN`, held as a repository secret limited to the protected branch); a tampered or extra file in the run dir must fail manifest verification | pytest, opt-in |
| Compose end to end (planned: `just stack-e2e` does not exist yet; `just stack-replay` posts the fixture by hand) | `just stack-e2e`: `dev` profile, the replay client enrolls a host and posts a human and an agent session; the test checks scores, one alert on the agent session, and the API and UI output | compose |
| Web | Vitest and Testing Library (a command containing `<script>` renders as text; redaction tokens; threshold with every score), `msw` on generated types, `jest-axe`; Playwright for login, queue, session replay, verdict and CSP; `tsc --noEmit` strict, ESLint, Prettier | `just web-test` |
| Capture fidelity (partly built: `lab-capture-check`, `lab-agent-check` and `lab-install-check` in lab-host containers cover much of (a), (b) and (d); `lab-fidelity` is planned) | `just lab-fidelity` on a lab VM: (a) a pty driver types simple lines, a 3-line continuation, a heredoc with a fake private key, `!!`, tab completion, Ctrl-C mid-continuation, `read -e` (must not be a `typed_line`) and a fake token; (b) a scripted agent runs `subprocess(shell=True)`, `bash -lc`, a wrapper-style `-c` (captured raw; unwrapping is a server step), `zsh -c`, tmux `send-keys`, direct execve, `bash script.sh`, piped-stdin bash and the same in a container; (c) the `claude` case: a human types a stand-in wrapper binary that spawns `bash -c 'ls'` through a non-shell process, which must be a scored `shell_c` with `cause` set and `nested_in` null, while `bash -c "bash -c 'ls'"` typed by the same human yields one scored and one nested unit; (d) bash started through `exec -a`, `prctl`, a symlink and a hardlink is still captured, and so is `sh -c` inside a container and in a busybox container (including `busybox sh -c` and `exec -a sh busybox`). Expected `(session, kind, text, cause)` must match exactly; gap cases appear only as counters; zero canaries on disk | lab VM only |
| Sensor overhead (planned) | exec storm (`/bin/true` × 100k) and a kernel build with and without the sensor; `bpftool prog show` run time; agent CPU at peak exec rate. Design target: under 2% wall time on exec-heavy runs, no lost units. M0 (container on the developer machine, `/bin/true` storm, noisy) bounded exec and exit capture at roughly 10–15% of a minimal fork/exec, with 0 ring-buffer drops at about 500 execs/s ([spikes/m0.md](spikes/m0.md)). The installed package in a lab-host container on the developer machine (2026-11-21, runs of 3000 iterations of `env true` from a bash loop, 6000 execs each, about 2,800 execs/s unmonitored; noisy, shared machine): 2.13 s per run without the sensor, 2.78 s with it (+31%, about 0.11 ms of wall time per exec, on this worst case of trivial execs); capture used about 0.09 ms and the agent about 0.07 ms of CPU per exec; 0 lost, and the context execs above the per-session rate limit were dropped and counted, as designed. Far above the 2% target for exec storms; not yet profiled | lab VM |

**Accepted dev-testing risk: lab-host containers are host-root-equivalent.** `just lab-host-up` gives the container `CAP_BPF` + `CAP_PERFMON`, so any root process inside it can load its own tracing BPF and read kernel and user memory of the whole developer machine. In-kernel cgroup scoping is a property of our programs, not containment. Accepted for developer-machine testing only: lab hosts run only our own checks and disposable fixtures, real AI agents never run as root there (the `dev` harness user has no sudo), they are torn down after each check, and lab VMs (own kernel) are the target for anything else ([spikes/m0.md](spikes/m0.md)).

CI without root (the `sensor` job of `.github/workflows/ci.yaml`): `clang -target bpf` with `bpf2go` generate in the toolchain container (`sensor/scripts/toolchain.sh`), `gofmt`, `go vet` and `go test`, and pytest of `tests/sensor` and `tests/lab`; the replay client → server path runs against Postgres in the `server-db` job (`tests/server/test_replay_db.py`), not through compose. A verifier load test (`vimto`) needs a KVM runner and is optional.

**Replay data and metrics** (the replay client and the server side, `hosts.kind=replay`, are built).
- Hosts with `kind=replay` are excluded from the heuristic-baseline and capture-path metrics, and reports must filter on `hosts.kind`.
- The replay client is label-blind by default: parquet rows are sent as `--kind typed_line` with `--tty true`, so neither the capture kind nor `has_tty` depends on `author` or `harness`.
- `--kind label` and `--tty label` derive them from the labels. That is a circular opt-in for dev demos only; any evaluation on such a replay would score the label itself.
- A batch the server rejects with `400`, `413`, `415` or `422` is quarantined on the host: its record (status, code, counts) is kept and expires, but the body is not kept locally.

**Prototype metrics.** No measured values exist yet; every row is a TODO until the end-to-end evaluation (phase 6) runs.

| Metric | Definition | Target | Result |
|---|---|---|---|
| Capture fidelity | share of scored units in the fidelity script captured with exact text and `cause`; gap cases only in counters | 100% of in-scope cases; zero canaries at rest | TODO |
| Session-level alert precision and recall | on labelled lab sessions (human-driven, agent-driven, mixed): alerted sessions that were agent-driven, and agent sessions that alerted | recall and precision reported with confidence intervals | TODO |
| Session false-alarm rate | share of human-only sessions that alert, by session-length bucket, with a one-sided 95% Clopper–Pearson upper bound | rate ≤ 1% (calibration target); bound ≤ 2% to leave `provisional` | TODO |
| Time to detection | from the first agent command (or session start) to the alert, in commands and in seconds, including ingest and queue latency | reported, no fixed target | TODO |
| False alerts per host-hour | alerts on human-only host-hours divided by host-hours | reported, no fixed target | TODO |
| Heuristic baseline | the same metrics for the capture-path heuristic alone, reported separately | for comparison | TODO |

Lab humans differ from the training humans (cyber-exercise sessions), so the 1% target is a calibration goal, not a measured guarantee, until labelled lab human sessions exist.

## 13. Build phases

Status per phase: 1 to 4 are built (3 without window scoring, `rescore`, `restat` or the metrics endpoint); 5 is built and run in lab-host containers on the developer machine, not yet on a lab VM; 6 and 7 are planned.

1. **Compose skeleton** (built). `api`, `worker`, `db`, `proxy`, `.env.example` with the production check and development mode, the `migrate` role bootstrap and the DB roles (now four: owner, api, worker, notifier), per-service environment, Alembic migrations, `just stack-*` recipes. The image is built with the CPU torch wheel by default (`TORCH_FLAVOR=cpu`; `cu130` is for the planned GPU worker) and the `authorship` and `server` dependency groups only; `ROGUE_SCORER` defaults to `real`, and `fake` keeps tests and model-free development independent of a release. Migrations are numbered `0001` to `0014` (the early plan to edit `0001` in place ended with the first shared use); `migrate` also gets `ROGUE_LOG_LEVEL`.
2. **Ingest and replay client** (built). Contract, enrollment, tokens, re-scrub, idempotency; `rogue_sensor.replay` against recorded sessions.
3. **Scoring worker and alerts** (built, except window scoring, `rescore`, `restat` and the metrics endpoint). Queue, scoring with the pinned release, the unwrap rule table, aggregation, calibration recipe, alert lifecycle, and the `scrub_evasion` alert for sessions with `scrub_quarantined` > 0. CPU image and `models` service. A live check on the dev stack with the demo set (10 AI sessions raised alerts, 10 human sessions none; held-out, label-blind; a smoke test, not a calibration) was run with `just stack-demo`; that check is not repeated for release 153013 (TODO: rerun and record).
4. **UI screens** (built). Overview, Alerts, session detail with the trace, Activity, Hosts and Settings (detection, groups, suppressions, notifications, model, users, audit); generated API client; CSP and accessibility tests. The exports page is planned.
5. **Sensor on a lab VM** (built; checked in lab-host containers, `lab-fidelity` and VM provisioning planned). eBPF capture, agent, spool, provisioning, `lab-fidelity`.
6. **End-to-end evaluation** (planned). The prototype metrics above on a lab VM with human and agent sessions.
7. **Cloud hardening** (planned). Terraform for AWS or GCP, managed Postgres, secret manager, LB TLS and headers policy.

Dependencies:

- **Scrubber.** `rogue_data.scrub` with `SCRUBBER_VERSION` is in `src/rogue_data/scrub.py`; the server and the sensor import it, with no stub or hash-derived version. `rogue_server/scrub.py` re-exports it. `just sensor-package` bundles the module and fails when its `SCRUBBER_VERSION` differs from the pinned release's `scrubber_version` in `RELEASES`.
- **Serving code.** `rogue_authorship.release` (`pinned`, `download`, `verify`, `extract`, `verify_run_against_release`, `RELEASES`), `rogue_authorship.predict.Predictor` and `rogue_authorship.text` are in `main`; the server uses them as they are (section 5, Model and thresholds).
- **Node.js** is needed for `web/` and for the `proxy` image build, which builds the SPA.
- Clang, Go and a kernel with BTF are needed for phase 5, in CI and on the build machine only (the toolchain container provides Clang and Go).

## 14. Open questions

| # | Question | Owner |
|---|---|---|
| 1 | **Resolved.** Agent `-c` wrappers are unwrapped on the server before scoring, with a small rule table versioned with the model release (for example `eval '<cmd>' < /dev/null && pwd -P >| /tmp/…-cwd`). The inner command is scored; the raw string is context only and never reaches the model; every score records the rule-table version (section 5, [ADR 0006](adr/0006-model-serving.md)). The initial rules come from captured harness `shell_c` text | ml-engineer |
| 2 | **Resolved.** `zsh -c` is scored like `sh`/`bash -c`, and `zsh` is on the shell identity list (section 3). Bash fed on a stdin pipe is not scored in v1 (context only, counted in `commands_without_text`); revisit later. ksh stays off the list | user |
| 3 | **Resolved.** Not in v1: no `CAP_SYS_PTRACE`; the sensor keeps `CAP_BPF` + `CAP_PERFMON` only. Containers on lab hosts get `sh -c` capture only, and typed lines in containers are a documented gap (section 3) | user |
| 4 | **Resolved.** v1: the token file is owned by the agent's `rogue` user, mode 0600, in a 0700 directory. Accepted for the lab: the threat is other non-root users, and root can read anything anyway. systemd `LoadCredential=` with a root-run rotation is a later hardening option (sections 3 and 9) | endpoint-engineer |
| 5 | Calibration data is provisional: human sessions are cyber-exercise data. The current file for the default release `authorship-20261127-135749` (section 5) calibrates on 15 human sessions and reports 0 false alarms in 12 held-out others (95% upper bound 22.1%); `T_R` = −0.08753 is negative, so a rolling mean P(AI) of about 0.48 alerts and lab humans unlike the exercise data may trip it. Sessions are replayed from the deduplicated training view with the saved training-run scores. Which labelled lab human sessions, and how many (at least 149 with no false alarm), before the bound reaches 2% (the profile leaves `provisional`)? Should a final report run use the test split's human sessions (TODO: confirm the count for this release; the figure of 142 belonged to the previous release) instead of dev? | ml-engineer |
| 6 | **Resolved.** The Dockerfile runs `uv sync --frozen --no-dev --no-install-project` with `--no-install-package` for `torch`, every `nvidia-*`, `cuda-*` and `triton` package and the training packages, then `uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==<locked version>` (`TORCH_FLAVOR=cpu`); the second sync uses `--inexact`. Built and run on aarch64 (torch 2.14.1 CPU wheel) | app-engineer |
| 7 | **Resolved.** `release.py` has `ROGUE_RUNS_DIR`, `RELEASES[tag] = {sha256, scrubber_version}`, a manifest written at extraction and `verify_run()` / `verify_run_against_release()` (section 5, Model integrity). The server's `models` service downloads, verifies and extracts with `release.pinned`, `download`, `verify` and `extract` (`models.prepare`), and the worker re-verifies the serving directory before loading; it does not call `ensure_run()`. Downloading needs only `GH_TOKEN` (HTTPS, no `gh`) | ml-engineer |
| 8 | A Cloud Run worker needs CPU always allocated; GKE or ECS may suit better. CPU throughput measured: about 55 commands/s (command model, fp32, 4 threads, batch 64, aarch64), so a 20-command session takes well under a second; a single worker keeps up with lab load. Not measured on x86 or under a cloud CPU quota | app-engineer |
| 9 | **Resolved.** The trace plots the server's rolling mean R and CUSUM S on a threshold-normalised axis (the rule is each statistic's own alert level), with a visible legend and the calibration bound (DESIGN.md "Session strip and trace") | ui-designer |
| 10 | **Resolved.** `rogue_data.scrub` and `SCRUBBER_VERSION` are in `src/rogue_data/scrub.py`; the `scrubber_version` is in `RELEASES[tag]` in `release.py`, not in the bundle. `src/rogue_sensor` is in the wheel | user |
| 11 | `<REDACTED:kind>` frequencies may differ by class in training (agent sandboxes seed fake keys), a possible shortcut. Check | ml-engineer |
| 12 | Typed text on hosts (tab completion, history recall) may differ from how human corpora record keystrokes. Compare captured lab text with KYPO and EDURange | ml-engineer |
| 13 | Python agent throughput at build-time exec rates; context-exec rate limit tuning | endpoint-engineer |
| 14 | **Mostly resolved** by the M0 spike ([spikes/m0.md](spikes/m0.md), kernel 6.17 aarch64, `perf_event_paranoid=4`, lockdown none): `tp_btf`, `fentry` with `bpf_d_path` and uprobes attached as `uprobe_multi` load with `CAP_BPF` + `CAP_PERFMON` only; perf-event uprobes get `EACCES` without `CAP_SYS_ADMIN` (the Ubuntu patch), so capture uses `uprobe_multi` (kernel ≥ 6.6). Debian 12's bash 5.2.15 exports `readline` and `read_command`. Open: Debian 12's stock 6.1 kernel (no `uprobe_multi`; use backports or test perf uprobes there) and lockdown `integrity` on a lab VM | endpoint-engineer |
| 15 | Should host-health conditions (silent sensor, `lost` or `dropped`) or a heuristic-only signal raise alerts? v1 has none | user |
| 16 | Partly resolved: DESIGN.md now covers the Hosts, Settings (users, audit, notifications, model) and host-health screens that are built. Export pages are planned; per-session capture gaps are host-level only in v1 | ui-designer |
| 17 | **Superseded** by question 28: compose no longer terminates TLS, so there is no Caddy CA to verify | app-engineer |
| 18 | **Resolved.** Events 30 days, ingest batches 30 days, audit log 365 days, all configurable through env (`ROGUE_RETENTION_DAYS`, `ROGUE_INGEST_BATCH_RETENTION_DAYS`, `ROGUE_AUDIT_RETENTION_DAYS`) with SQL floors of 7, 7 and 90 days. Audit `session.view` by default stays open | user |
| 19 | One runtime per deployment (CPU fp32 and GPU bf16 differ by up to about 0.005 in P(AI)); once exports are built (planned), they outlive retention until the worker's housekeeping removes them | app-engineer |
| 20 | Real captured samples used in tests need redistribution clearance before they leave `data/local/` | user |
| 21 | **Resolved.** Yes: the weights load with `use_safetensors=True`, the tokenizers are JSON, and `Predictor(tfidf=False)` (the default) never loads the joblib files; a test patches `torch.load`, `joblib.load` and `pickle.load(s)` to fail while loading | ml-engineer |
| 22 | **Resolved.** DB role bootstrap: `migrate` runs first with `ROGUE_DB_ADMIN_URL` (compose: the Postgres superuser; cloud: the RDS or Cloud SQL admin user, given to `migrate` only), idempotently creates or updates `rogue_owner`, `rogue_api`, `rogue_worker` and `rogue_notifier` and their passwords from env, runs the migrations as `rogue_owner` and applies the grants (section 5). No init script and no `db-roles` recipe. Whether the owner-owned `SECURITY DEFINER` purge functions suffice for cascades is a phase 1 test | app-engineer |
| 23 | Cloud TLS: ALB to Fargate HTTPS with a self-signed certificate (accepted risk), the Google-managed hop to Cloud Run, Cloud SQL `verify-full` (CAS or Auth Proxy), `FORWARDED_ALLOW_IPS` behind Cloud Run, Cloud Run worker pools. All unverified. Gates phase 7 | app-engineer |
| 24 | Server scrub pool budgets (250 ms per event, 5 s per batch, JSON caps, 2 pool workers per host, 5 s wait before `503`) are starting values; measure the throughput cost | app-engineer |
| 25 | Takeover sessions: a `mixed` verdict exports as `unknown`; are per-event labels (a `takeover_seq`) worth adding? | user |
| 26 | Source of the bundled breached-password list | app-engineer |
| 27 | **Resolved** by the M0 spike ([spikes/m0.md](spikes/m0.md)): `dev`, `ino` and `mnt_ns` come from `bprm->file` and the task in `tp_btf/sched_process_exec`; the resolved path from `bpf_d_path` in `fentry/security_file_open` (filter `f_flags & __FMODE_EXEC`, keyed by `struct file`); the busybox applet from `argv[0]` (then `argv[1]`), not `bprm->filename`, so `busybox sh -c` is parsed. Checked in Ubuntu 24.04 and Debian 12 containers: symlink `sh -> dash`, hardlink, copy, `exec -a`, busybox `sh`/symlink/`exec -a sh`. Still to check on a lab VM: an Alpine container and namespaces created after the agent started | endpoint-engineer |
| 28 | Phase 5 sensors on lab VMs need TLS to reach the server: add a TLS front (an optional Caddy TLS profile or a cloud LB) before sensors ship over a network. Until then the compose stack is loopback-only. A TLS front on the same host proxies to `127.0.0.1:${ROGUE_HTTP_PORT}` and sends `Host: ${ROGUE_HOSTNAME}` (the proxy accepts it with or without a port). Caddy sets `X-Forwarded-Proto: http` because it has no `trusted_proxies`, so the front's `X-Forwarded-Proto: https` must be handled then (trust the front in Caddy, or have the front's proto reach the api), so that `Secure` cookies and the origin check see https. **Gates phase 5** | app-engineer |
