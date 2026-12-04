# CS230 Project


Classify terminal commands as written by human or AI. 
This is useful to figure out whether a human is using a shell or a rogue AI agent took over. 


## Installation

1. Install [uv](https://docs.astral.sh/uv/)
2. Install [just](https://just.systems/man/en/introduction.html) and [git-lfs](https://git-lfs.com/) (`git lfs install` once)
3. Install [gh](https://cli.github.com/). Log in and verify you can see our releases:
   ```bash
   cd cs230-project
   gh auth login
   gh release list
   ```

## Quickstart

This will download our pre-trained char-cnn model so you can try it out. 
Type shell commands, one per line, then press Ctrl+D to see how the classifier scores them. 
```bash
just authorship-predict --run authorship-char_cnn-20261128-s0
```

Example:
```
Paste shell commands, then press Ctrl-D on an empty line:
ls -lt
echo 'hello world'
python3 -c "import sys; print(sys.version)"
^D
run /tmp/cs230-project/runs/authorship/char_cnn-20261128-s0 | char_cnn | mps | fp32
                        pasted                           seen  P(AI) verdict
                        ls -lt                         ls -lt 0.0117   human
            echo 'hello world'             echo 'hello world' 0.0098   human
python3 -c "import sys; print… python0 -c "import sys; print… 1.0000      AI
```
`pasted` is your command, `seen` is what the model sees after preprocessing. 

## Viewing results

When you want to see where the figures in our report/poster come from:
```bash
just marimo notebooks/figures.py
```

To get a quick look at our models:
``` bash
just marimo notebooks/view_nets.py
```

## Tests

Format, lint, and test with
```bash
just format
just lint
just test
```


## Data

Third-party datasets are normalized to one row per command typed into the terminal and committed as parquet files under
`data/processed/` (through Git LFS, so run `git lfs pull` after cloning). [data/SCHEMA.md](data/SCHEMA.md) describes
the table: its columns, what the labels mean, and the roles and provenance each source declares.
[data/SOURCES.md](data/SOURCES.md) lists every source with its license, size, labels and caveats.

Each source is a module in `src/rogue_data/sources/` that pins exact files and turns them into rows:

```bash
just data-fetch <source>   # download its pinned raw files into data/raw/ (never committed)
just data-build <source>   # normalize, write data/processed/<source>.parquet
just data-table            # regenerate data/SOURCES.md
just data                  # all three, for every source
just data-snapshot <source>  # freeze the live API a source reads into data/snapshots/<source>/, to commit and pin
```

Sources whose license does not allow redistribution build into `data/local/` instead, which stays on your machine.
The recipes run from the repository root, where `data/` lives. The pipeline adds no redaction: commands and task text
are kept as the source published them.

To try it end to end, `just data-fetch nl2bash && just data-build nl2bash && just data-table` downloads NL2Bash
(about 1.6 MB from GitHub), builds `data/processed/nl2bash.parquet` and regenerates `data/SOURCES.md`.

## Authorship models

See [docs/](docs/README.md) for the model, training, releases and usage.

## Demo server

This imitates a deployment, with a sensor and web dashboard so you can see the classification happen on a real shell.

### Lab server and web app

The lab prototype's server (`src/rogue_server/`, FastAPI) scores sessions with the pinned release and raises alerts;
the analyst UI is in `web/`. The design is in [docs/design/architecture.md](docs/design/architecture.md).

```bash
just stack-env-dev   # once: deploy/.env with random secrets and the dev profile (loopback, http)
just models-pull     # once: the pinned release into runs/ (the stack's `models` service reuses it)
just stack-up        # build and start db, api, worker, notifier and the proxy; UI at http://localhost:8080
just host-create NAME  # a host record and its enrollment token (printed once, stdout only)
just stack-down
```

The first analyst is the bootstrap admin from `deploy/.env`, who must change the password on first login.
`just user-unlock EMAIL` clears the login lockout of a user (for instance the bootstrap admin before the first login).
In compose every client reaches the api from the Docker `front` gateway IP, so the per-IP limit is effectively global;
a signed-in browser keeps working through its `__Host-rogue_device` cookie. `just server-test` runs the server's
database tests against a throwaway Postgres; `just web-test` runs the UI's tests.

### Lab sensor

The endpoint sensor is a privileged Go and eBPF capture binary (`sensor/`, `rogue-capture`) and an unprivileged Python
agent (`src/rogue_sensor/`, `rogue-sensor`) that groups commands into sessions, redacts them and ships them to the
server. Run it only on lab hosts. On the developer machine it runs only inside disposable lab-host containers, with
capture scoped in the kernel to the container's cgroup:

```bash
just sensor-lint sensor-test  # go vet and go test in the sensor's Docker toolchain
just sensor-package           # dist/sensor/rogue-sensor-<version>-linux-arm64.tar.gz (the server lists it)
just lab-install ubuntu       # with the stack up: a lab-host container, install, enroll, status
just lab-install-check ubuntu # typed and bash -c units, a redaction canary, restart, uninstall
just lab-host-down            # remove the lab-host containers
just stack-replay             # replay tests/fixtures/replay_sessions.jsonl through the ingest API, no kernel needed
```

On-host redaction: the agent runs the training scrubber (`rogue_data.scrub.scrub`, the same patterns and
`SCRUBBER_VERSION` the model's data was built with) on every string it ships: typed lines, `sh -c` / `bash -c`
strings, context `exec` argv and the process names in context. It scrubs before the text reaches the agent's spool
on disk or the network, and the server scrubs again and quarantines any event that still had a hit. What it does not
cover:

- secrets that no pattern matches (a bare password typed as an argument, a token in an unknown format) are shipped
  as typed;
- before the agent scrubs, raw text exists in memory: the kernel ring buffers, the capture binary's send queue
  (up to 16 MiB) and the local Unix socket between capture and agent. Neither writes it to disk;
- the units' journal logs hold counters and errors only, never command text, but nothing stops another process on
  the host from seeing the same commands (shell history files, `/proc/<pid>/cmdline`).

See [docs/design/architecture.md](docs/design/architecture.md) section 3,
[ADR 0003](docs/design/adr/0003-on-host-redaction-parity.md) and
[capture-proto.md](docs/design/capture-proto.md).
