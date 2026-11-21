# ADR 0003: On-host redaction with train/serve parity

Status: Proposed (2026-10-25, endpoint-engineer). Related: 0002, 0006; ingest contract in `architecture.md` section 4.

Implementation status: built, with these differences from the text below. `SCRUBBER_VERSION` in `scrub.py` is a hand-kept constant, not a computed hash, and there is no `SCRUB_LOGIC`: `tests/test_scrub.py` fails when the rules change without a new version. `RELEASES` records it per tag. The package bundles `rogue_data/{__init__,scrub}.py` and `rogue_sensor` as a plain package directory, not a wheel (ADR 0002, M3); `just sensor-package` smoke-tests the bundled scrubber on a canary and refuses to build when its version is not the pinned release's. There are no golden vectors (`tests/scrub/golden.jsonl` does not exist): `rogue-sensor selftest` checks that a canary is redacted, `enroll` fails when the server expects another scrubber version (the server shows its version only to an enrolled host, through `/ingest/config`, so the token is spent by then: `enroll` deletes the saved host token and config and tells the operator to revoke the host on the server), and the agent logs a mismatch at start but runs (the server then stores the events as unscored). The ReDoS timing test is `tests/test_scrub_redos.py`. The agent's text path is `prepare_text` in `src/rogue_sensor/build.py`, used by `pipeline.py`; the server's re-scrub and quarantine are in `src/rogue_server/api/ingest/`.

## Context

- Training text is `clean(scrub(command))`:
  - `rogue_data/build.py` runs `rogue_data.scrub.scrub` on every row's `command`, `task` and `extra` when it builds the raw table;
  - the notebooks then apply `rogue_authorship.text.clean(command, config)` with the run's `config.json`.
- `scrub.py` is stdlib-only (`re`, `Counter`). It writes typed `<REDACTED:kind>` placeholders, keeps a group prefix (e.g. `--password=`) and is idempotent: a placeholder never matches again. It relies on lookarounds and backreferences, so it can't be ported to RE2/Rust `regex` (ADR 0002).
  - It isn't on `main` yet. It lives in PRs #17–#40, and is byte-identical on `origin/{data-sources,data-browser,data-viz,replication-notebook}`, all from commit `1348920`, the only commit that has touched it.
- `clean` is **model-specific**. The release `authorship-20261024-131347` has:
  - `masks`: sandbox paths become `<SANDBOX>`, and lines with submit sentinels or bare key chords are dropped (`None`);
  - `MAX_CMD_CHARS = 300` and digit runs become `0`.

  A future release may change these.
- Lead's rule: redact on the host before anything leaves it, with train/serve parity.

## Decision

1. **The host agent imports `rogue_data.scrub` itself**, with no rules file and no port.
   - `rogue-agent` (Python, ADR 0002) is built from the same repo wheel, installed on hosts with `--no-deps`. It imports only `rogue_data.scrub` (no pandas, duckdb or torch).
   - Hosts run the same Python minor version as training (3.13), so `re` semantics match.
2. **Order on the host:** raw capture → join continuation lines into one command → bound the length → `scrub()` → spool/ship.
   - **Joining first:** readline returns one physical line per call, and the `private_key` pattern needs the multi-line body.
   - **Bounding:** bound, scrub, then cut. The scrubber sees only the first 16 KiB + 4096 characters (`SCRUB_SLACK`), so a secret that straddles the 16 KiB limit is still matched whole; when that window cut the text, its last token (perhaps a fragment that no longer matches) is dropped. The scrubbed text is then cut to at most 16 KiB (UTF-8) at the last whitespace, which falls on redacted text. Set `truncated: true` on the event.
   - Every captured string goes through `scrub` before it touches disk or the socket out: `typed_line`, `shell_c` and `exec` text (`exec` argv joined with `shlex.join`, scrubbed as one string). `cwd` is not shipped in v1; if added, it is scrubbed too.
   - `redactions` is the `Counter` that `scrub` returns.
   - The host has no scrub time budget, because Python `re` can't be interrupted in a thread. It relies on the bounded scrub input (about 20 K characters, whatever the raw length), a 64 KiB per-pattern ReDoS timing test in CI (`tests/test_scrub_redos.py`) and the unit's `CPUQuota`. Invalid UTF-8 bytes become U+FFFD before scrubbing.
3. **`clean` runs on the server, at scoring time**, with the pinned release's `config.json` (`ensure_run()`). The host ships `scrub(raw)` only. Reasons:
   - the masks and length belong to the model release; running `clean` on the host would tie sensor upgrades to model releases;
   - `clean` destroys analyst-relevant text (digits become `0`, truncated to 300, whole lines dropped). Analysts need the redacted original, and the model needs the cleaned text;
   - `clean` handles no secrets, so moving it to the server doesn't weaken host redaction.

   Unwrapping agent harness wrappers from `sh -c` strings (ADR 0006) follows the same rule: it shapes text for a model release, so it runs on the server before `clean`, with a rule table versioned with the release. The host ships the redacted string as captured.

   The server stores `text` (redacted) and derives `model_text = clean(text, release.config)`, recording the release tag beside every score.
4. **Versioning.** `rogue_data.scrub.SCRUBBER_VERSION` (added in a follow-up PR to `scrub.py`) is `"scrub-" + sha256(canonical JSON of [(kind, pattern, flags) …], replacement template, SCRUB_LOGIC)[:12]`.
   - It's computed at import, so a pattern change can't forget a bump. `SCRUB_LOGIC` is an integer bumped by hand when `scrub()`'s body changes.
   - Each batch carries `scrubber_version`. The version that built a release's training data is stored beside its pin in `rogue_authorship/release.py`, `RELEASES[tag] = {sha256, scrubber_version}`, not in `config.json`, so the pinned tarball and its SHA256 stay unchanged. The current release gets its value in `RELEASES`, which is unambiguous because only one `scrub.py` has ever existed.
5. **Server check:**
   - If a batch's `scrubber_version` is not the pinned release's, the server **stores the events with `status = unscored`**, and `api` writes their `unscored` score rows (`scrubber_mismatch`) at ingest, counted in the `unscored` map of the response, so the worker never needs batch data. It raises a host-health warning in the UI. Data is kept; automatic re-scoring after an upgrade is not in v1.
   - The server also re-runs `scrub` as defense in depth, in a process pool with a hard kill and a per-host cap on pool workers (budgets in `architecture.md` section 4); it's idempotent, so already-redacted text is unchanged. Any new hit **quarantines the event**: only the server-scrubbed text is kept, the event is neither scored nor exported, and it counts as a `late_redaction` host-health event. A timeout also quarantines it, with the placeholder `<REDACTED:scrub_timeout>`, which training data never had: the event is marked unscored and never reaches the model. Original text is never stored or logged.
6. **Golden vectors:** `tests/scrub/golden.jsonl` holds `{"in", "out", "counts"}` per line, plus a header with `scrubber_version`. All inputs are synthetic fake secrets.
   - It runs in the training CI, in the sensor CI and as `rogue-sensor selftest` at every agent start.
   - If the selftest fails, the agent spools nothing and exits non-zero.
   - A logic change shows up as a golden diff, which forces regenerating the vectors and bumping `SCRUB_LOGIC`.

## Alternatives considered

- **Shared rules file (YAML/JSON) read by a Go/Rust sensor and by Python.** Not chosen: the patterns need PCRE-style features (RE2 lacks them), so Go/Rust would need a different engine with subtly different semantics, and the replacement logic (group prefix, order, idempotence) would be written twice. Golden vectors would catch the differences, but only after the fact.
- **Redact on the server only.** Not chosen: violates the lead's rule, and unredacted secrets would cross the network and sit in the server's spool.
- **`clean` on the host.** Not chosen: it couples the sensor to model releases and loses analyst text (see decision 3).
- **Hash of `scrub.py` file bytes as the version.** Simpler, but comment-only edits would mark every host as mismatched.

## Consequences

- Hosts need Python 3.13. The sensor package bundles a pinned python-build-standalone CPython 3.13 under `/opt/rogue/python` (ADR 0002, M3), so the distro's Python does not matter.
- Small upstream changes in follow-up PRs:
  - add `SCRUBBER_VERSION` and `SCRUB_LOGIC` to `scrub.py`;
  - record `scrubber_version` per tag in `RELEASES` (`release.py`);
  - add `src/rogue_sensor` to the wheel;
  - optionally make `rogue_authorship/__init__.py`'s pandas import lazy, so hosts could later reuse `text.split_commands` without pandas. Until then, the agent's line joiner reuses no `rogue_authorship` code: it uses bash's own command boundary, a uretprobe on `read_command` (see the architecture doc).
- Changing a scrubber pattern now needs a model release (or an explicit "compatible" allowlist on the server) before new sensors score. That friction is intended.
- Any `<REDACTED:kind>` distribution shift between training sources and live hosts is a modeling risk, not a redaction one. It goes to the evaluator.
