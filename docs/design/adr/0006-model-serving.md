# ADR 0006: Model serving, session aggregation and calibration

Status: Proposed (2026-10-25). Owner: app-engineer. Related: [0003](0003-on-host-redaction-parity.md) (redaction parity), [0004](0004-datastore-and-jobs.md) (queue); `docs/model.md`; session semantics in `architecture.md` section 5.

Implementation status: loading and verification, unwrapping, splitting, batch scoring, session aggregation, alerts and the calibration recipe are built (see "Implementation status" at the end). Window scoring, the `rescore` and `restat` jobs and the active-release runtime guard are planned. The text below keeps the figures of the release current when the ADR was written, `authorship-20261024-131347`; the default release is now `authorship-20261114-153013` (thresholds and calibration in `docs/model.md` and `architecture.md` section 5). Where the text says `ensure_run(<serving dir>, verify=True)`, the code calls `verify_run_against_release()` instead (see the notes under "Loading and hardware").

## Context

The release pinned when this ADR was written, `authorship-20261024-131347`, has two DistilBERT models (commands, windows of 20) and dev thresholds `alert` and `balanced` per unit; the default release is now `authorship-20261114-153013` with the same structure. `docs/model.md` says three things that shape serving: the probabilities are not calibrated (the thresholds sit near 1 and near 0, although the fine-tuning was class-balanced), so only the thresholds mean anything; the session row (mean log-odds judged by command thresholds) was never calibrated and its error rates are unmeasured; and the human data is narrow (cyber-security exercises and one-liners). The server has to alert on sessions at a stated false-alarm rate, so it needs its own, measured, session-level rule.

## Decision

### Loading and hardware

- Only the `worker` loads the model. At startup it **verifies the release, then loads it**: it calls `verify_run_against_release(<serving dir>, tag)` (the decision said `ensure_run(<serving dir>, verify=True)`; the code uses the stricter pin-based check described below; the path is `runs/serving/<run>` that `models` extracted from the pinned tarball; production refuses a bind-mounted or local `ROGUE_MODELS_SOURCE`), builds `Predictor(run, device=<device>, tfidf=False, serving=True)`, reads `config.json` and `read_thresholds()` and loads the release's unwrap table (below; exit 78 if it is missing or its version differs from the `model_releases` row).
- **Integrity (implemented in `rogue_authorship.release`).** A pull verifies the tarball SHA256, and `extract()` writes `MANIFEST.sha256` (a SHA256 per extracted file) from that verified tarball. Before loading anything the worker checks the extracted files: `verify_run()` (offered by `ensure_run(tag, verify=True)`) checks every file against the manifest and raises `IntegrityError` on missing, extra, symlinked or non-regular files and a missing manifest; re-hashing the tarball alone would leave the loaded files unchecked. Because the manifest sits next to the files, the server uses `verify_run_against_release(run_dir, tag)`, which recomputes the expected digests from the pinned tarball and requires the serving dir to hold exactly those files; `models.prepare` and the worker's `load_real_scorer` both call it. The serving dir leaves out the `tfidf_*.joblib` pickles. The volume is written only by `models` (the worker mounts it `:ro`; `ROGUE_RUNS_DIR` points at it). Failure exits with 78. The pin is `RELEASES[tag] = {sha256, scrubber_version}`.
- **Serving never unpickles (implemented).** `Predictor(run_dir, device=None, *, tfidf=False)` loads the `tfidf_*.joblib` pickles only with `tfidf=True` (CLI and notebooks), which the worker never sets. The weights load with `use_safetensors=True` and the tokenizers are JSON, so nothing on the serving path unpickles; a test makes `torch.load`, `joblib.load` and `pickle.load(s)` fail while loading.
- `ROGUE_DEVICE=cpu` by default (fp32); `cuda` or `auto` with the `gpu` profile (bf16 autocast where supported). `auto` is not a valid `torch.device`, so it maps to `device=None` for `Predictor`.
- Memory budget about 1.5 GiB per worker (two 263 MB models plus activations). Measured CPU throughput: about 55 commands/s (fp32, 4 threads, batch 64, aarch64); scoring is batch, so queue latency is tolerated.
- Each score records `runtime` (`cpu-fp32` or `cuda-bf16`). Scores differ by up to about 0.005 in P(AI) between them, so v1 runs one runtime per deployment: `active_release.runtime` records it, and a worker with another runtime stops claiming jobs (readiness false), like one on another release. Mixed CPU and GPU fleets are later work.

### What is scored

- Only `typed_line` and `shell_c` events whose `events.nested_in` is null and whose `status` is `ok`. Only a `shell_c` can be nested; a `typed_line` never is, so lines typed in a subshell are scored. A `shell_c` is nested if its `cause` chain reaches a scored unit through shell execs only (`is_shell`: per mount namespace, by the binary's `(mnt_ns, dev, ino)` learnt from a canonical shell path (`bash`, `dash`, `sh` or `zsh`), and for busybox only the `sh`, `ash` and `bash` applets; never `argv[0]` or `comm`); any non-shell process in between breaks the chain. So a `bash -c` that `claude`, typed by a human, spawns is scored, while a typed `bash -c` or `bash -c` inside `bash -c` is nested and gets a `skipped` score row (`nested_unit`). An unknown `cause` (a dropped or rate-limited parent) never nests: the unit is scored and counted. `api` resolves this at ingest from `cause` and `is_shell` (`architecture.md` sections 3 and 4).
- `exec` events and all context never reach the model. This is enforced in the database: `rogue_worker` has a column grant on `events` (`id, session_pk, seq, ts, kind, text, status, nested_in`) and no privilege on `event_context`, `session_context` or `ingest_batches` (0004), and `scores` has a composite foreign key `(event_id, kind)` with a `CHECK (kind IN ('typed_line','shell_c'))`. `nested_in` only gates scoring and is never model input. A DB test asserts the worker gets `permission denied` on the context tables. The heuristic is computed in `api`.
- `zsh -c` strings are scored like `sh -c`. Bash fed on a stdin pipe is not scored in v1 (context only, counted in `commands_without_text`); revisit later.
- **Agent wrappers are unwrapped before scoring (decided 2026-10-25).** Some harnesses wrap each command before it reaches `sh -c`, for example `eval '<cmd>' < /dev/null && pwd -P >| /tmp/…-cwd`; the training text never had that, and it would be a shortcut. For `shell_c` events only (never `typed_line`) the worker applies a small rule table and scores the inner command:
  - A rule is a regular expression anchored on the whole string, with fixed text or a safe character class for the wrapper parts and one group for the inner command, plus the decoding (a single-quoted shell string, `'\''` included). The first match wins; nothing can hide outside the extracted part.
  - A matching rule that yields no inner command gives a `skipped` score row (`unwrap_failed`); wrapped text is never scored. A string no rule matches is scored as is, so a new wrapper is a shortcut until a rule is added.
  - The raw string stays in `events.text` as context for analysts and never reaches the model; neither does the rule id.
  - The table is a reviewed file `src/rogue_server/unwrap/<tag>.json` (like the calibration file) with `unwrap_version` = `"unwrap-" + sha256(canonical JSON)[:12]`, stored in `model_releases`. Every score records `unwrap_version` and `unwrap_rule` (null when none matched). It ships with the model release: a change is a new release tag, then the `rescore` below, so scores under one tag never mix tables. Every rule gets a golden test and a ReDoS timing test.
- Model input is `clean(piece, run_config)` for each piece of `split_commands(unwrapped)` on the server-stored redacted text (ADR 0003), where `unwrapped` is the inner command of a matched `shell_c` and the stored text otherwise. The host's `read_command` boundary returns a multi-line compound (`for`, `if`, a function) as one `typed_line`, which `split_commands` splits by line, so the server splits again to match the training units; `scores` has a `part` column. If `clean` returns `None` (an agent-marker mask), the piece gets a `masked` score row and does not count. If a batch's `scrubber_version` differs from `RELEASES[tag].scrubber_version`, `api` stores its events with `status = unscored` and writes their `unscored` score rows (`scrubber_mismatch`) at ingest, so the worker never needs batch data; they are not re-scored automatically in v1. Quarantined events (late redaction, `scrub_timeout`) are never scored.
- The worker calls the lower-level `rogue_authorship` API (`clean`, `Predictor.logodds`, `windows_of`), not `Predictor.predict()` (which builds display tables and the session row).

### Batching

- A worker claims up to 8 session jobs (`ROGUE_WORKER_CLAIM_SESSIONS`), gathers the pieces lacking a score for the active `model_tag` and runtime, sorts them by cleaned length and scores in batches (`ROGUE_SCORE_BATCH`: 64 on CPU, 256 on GPU) with `logodds("commands", …, batch_size)`. Each batch is one transaction (`INSERT … ON CONFLICT DO NOTHING`); the lease is extended between batches and the fenced write from 0004 applies.
- If a batch raises, the worker bisects to isolate the bad text, records it as `failed` for that event and continues.

### Windows (secondary evidence)

For each session the worker runs `windows_of` over the kept cleaned commands in `seq` order and scores the windows with the window model (`window_scores`; only the trailing, still-growing window is re-scored). Windows are shown in the UI and exported to the evaluator but do **not** drive alerts in v1: their thresholds rest on about one human dev window, and their near-perfect metrics come largely from source and topic.

### Session aggregation

The statistic is recomputed from stored command scores in `seq` order on every pass (order-independent, handles late and out-of-order batches), after clipping each log-odds to ±`clip` (default 10), with `rogue_server.aggregate` (shared with the calibration recipe):

- The statistic is computed over the pieces of kept events in `(seq, part)` order. Events from quarantined, nested, masked or unscored rows do not count.
- **Rolling mean:** `R_n` = mean of the last `k` kept commands (`k = 10`).
- **CUSUM:** `S_n = max(0, S_{n-1} + ℓ_n − κ)`, with `κ` a reference log-odds between the human and AI per-command medians (calibrated).
- Evidence floor: no alert before `n_min` kept commands (default 5), since short commands (`ls`, `cd ..`) are weak evidence.
- **Alert when `R_n ≥ T_R` or `S_n ≥ h`.** The first `seq` where this holds is stored as the trigger. The classic session row (mean log-odds, command thresholds) is stored as `mean_logodds` for comparison with the notebooks and CLI, but never alerts.

### Calibration (offline, `just server-calibrate <tag>`)

- Replay held-out human sessions command by command through the pinned command model. Human sessions come from `dev` groups of the human session sources (`kypo`, `muni_kypo`, `edurange`) and, as soon as they exist, analyst-labelled human lab sessions. Never use a source in the `eval_only` list. AI reference sessions come from `dev` AI trajectories.
- Per session take `M_R = max_n R_n` and `M_S = max_n S_n`. Set `T_R` to the `1 − α/2` quantile of `M_R` over human sessions and `h` likewise for `M_S`, with `α = 0.01` as the target session-level false-alarm rate (the split is a union bound, so the combined rule stays at or below `α`). The empirical $0.995$ quantile is only meaningful with enough sessions: with fewer than 200 human sessions in the calibration split it is the sample maximum, and the report says so. `A_ref` is the median `M_R` of the `dev` AI reference sessions, stored in the calibration file; a calibration with `A_ref ≤ T_R` is rejected (it feeds the severity margin). `k` is fixed at 10 in v1; `κ` is chosen on dev, and a `k` grid (5, 10, 20) is a later option. Seeds are recorded.
- Report on a separate held-out split, not the one used to pick thresholds: human false-alarm rate with an exact 95% upper bound, AI detection rate, median detection delay in commands, all broken down by source and by session-length bucket (longer sessions get more chances to cross).
- **Implementation (`just server-calibrate [tag]`, `python -m rogue_server.calibration`).** It replays sessions from the run's training view (`commands.parquet`, not in the release bundle, so it needs the local run dir) with the saved per-command P(AI) of the command model, in step order; no model is run (CPU, under a second). Human session sources are `edurange_fie2024`, `kypo_process_mining` and `muni_kypo_commands`; the one-command references (`nl2bash`, `nl2sh_alfa`) are not sessions. Sessions shorter than `n_min` are skipped (they cannot alert). With `--report dev-half` (the default) the dev components of each source and label are shuffled with the seed and halved: thresholds and κ come from one half, `A_ref` from that half's AI sessions, and the report from the other half. `--report test` (dev for thresholds, test for the report) is for the final report only. κ is the midpoint of the median clipped human and AI command log-odds. A threshold is rounded up to 6 decimals strictly above the $(n - m)$-th smallest value with $m = \lfloor n \alpha / 2 \rfloor$, so at most $m$ calibration sessions reach it.
- **First calibration (2026-10-25, seed 0; historical, release `authorship-20261024-131347`).** κ = 0.828125, `T_R` = −0.892191, `h` = 20.203121, `A_ref` = 10.0. 14 human and 1,730 AI sessions for thresholds; 0 false alarms in 12 held-out human sessions (upper bound 22.1%), 2,044 of 2,045 held-out AI sessions detected, median delay 5 commands. `provisional`: with 33 dev human sessions (26 with ≥ 5 commands) the bound cannot reach 2%, which needs at least 149 human sessions even with no false alarm. Caveats recorded in the file: the view dropped held-out commands whose text is in train and duplicates within a split (sessions are thinner than at serving), the scores are the training run's saved float32 P(AI), AI detection is in-distribution, and `T_R` < 0 means a rolling mean P(AI) of about 0.29 alerts. The calibration of the default release `authorship-20261114-153013` (15 human and 5,212 AI sessions, κ = 0.945312, `T_R` = −1.994155, `h` = 12.789109, 0 false alarms in 12 held-out human sessions, upper bound 22.1%, still `provisional`) is in `src/rogue_server/calibration/authorship-20261114-153013.json` and `architecture.md` section 5.
- The session false-alarm rate on the reporting split ($k$ false alarms in $n$ human sessions) is reported with a one-sided 95% Clopper–Pearson upper bound. The profile is `provisional` until that bound is ≤ 2% (the target rate stays 1%); with $\alpha = 1\%$ a few human sessions alert by design, so zero false alarms is not the condition. The calibration JSON stores $k$, $n$ and the bound, and the UI shows `provisional` and the bound next to every alert threshold. Until captured human sessions exist, the profile is provisional by construction.

### Storage and thresholds

- `model_releases` holds one immutable row per release tag: tag, SHA256 and `scrubber_version` from `RELEASES`, `unwrap_version`, and `thresholds` (`commands` and `windows`, each `alert` and `balanced`, as read by `read_thresholds()`). `calibrations` holds one immutable row per `calibration_hash` for a tag: the `calibration` JSON (`schema, tag, k, n_min, clip, kappa, T_R, h, A_ref, alpha, fa_count, fa_n, fa_upper95, provisional, seed, calibration_hash`, plus `data` provenance, `metrics` and `notes`). `active_release` is a single row (`tag`, `runtime`, `calibration_hash`); it is the only mutable table of the three.
- The calibration JSON is a small reviewed file, `src/rogue_server/calibration/<tag>.json`, produced by the recipe and loaded at worker startup with `rogue_server.calibration.load_calibration(tag)` (None without a file; `ValueError` if the keys, tag or `calibration_hash` do not check out or `A_ref` ≤ `T_R`). `calibration_hash` is the SHA256 of the canonical JSON (sorted keys, no whitespace) of every other key. It has numbers only, so it is not part of the pinned release bundle (which must stay unchanged).
- Without a calibration file the worker still scores, but opens no alerts and the UI says so.
- Command scores are keyed on `(event_id, part, model_tag, runtime)`: they depend on the model, not on the calibration, so recalibrating never re-runs the model. Session aggregates (`session_scores`) and alerts also carry `calibration_hash`. Every alert stores a snapshot (`R`, `S`, `k`, `T_R`, `h`, `α`, tag, calibration hash, `provisional`). The API returns `verdict` per score from `rogue_authorship.verdict(p, thresholds)`; thresholds are never hardcoded in the UI.

### Release change and re-scoring

- Changing `ROGUE_MODEL_RELEASE` (or the runtime, for example a switch to the GPU worker) and redeploying makes the new worker verify and register the release, then update `active_release` (audited) and enqueue a low-priority `rescore` job in batches, newest sessions first. Workers whose release or runtime is not the active one stop claiming jobs (readiness false), so a rolling deploy cannot mix them.
- "Score everything missing for the active `model_tag` and runtime" is the only scoring rule, so re-scoring, late events and a release change share one code path. Old scores stay for comparison; session aggregates and alerts use the active release only.
- Recalibration (a new `calibrations` row for the same tag) enqueues a `restat` job that recomputes `session_scores` from stored scores and never re-runs the model.
- Re-scoring and `restat` never open or close alerts for sessions with no new events. They are comparison tools on the Model view.

## Implementation status (2026-10-25)

Built: loading and verification, unwrapping, splitting, batch scoring, session aggregation, alerts (including `scrub_evasion`) and the calibration recipe. Differences from the text above:

- The worker verifies with `verify_run_against_release()`, not `ensure_run(..., verify=True)` (see "Loading and hardware").
- `Predictor` is built with `serving=True`.
- `models` unpacks the pinned tarball into `runs/serving/<run>` and the worker verifies that directory; a hand-unpacked training run cannot match a manifest.
- Not built yet: window scoring, `rescore` and `restat` jobs, and the `active_release` runtime guard on a rolling deploy.
- The model-parity and tamper tests are marked `model` and skipped by default (`pytest -m model`).

## Alternatives considered

- **Use `Predictor.predict()` per session:** includes TF-IDF and display tables, and its session row is uncalibrated.
- **Alert on the window model:** better apparent metrics, but confounded by topic and calibrated on about one human window.
- **Mean log-odds over the whole session:** slow to react and diluted by a human preamble; the rolling mean and CUSUM detect takeover.
- **Fixed P(AI) threshold such as 0.5:** meaningless given the class skew.
- **Fine-tune a session-level model:** out of scope for the prototype; the aggregation sits on the released models.
- **Leave harness wrappers in, or unwrap on the host:** a wrapper left in is a shortcut the training text never had; host-side unwrapping couples sensor upgrades to model releases, as `clean` would (ADR 0003).
- **Load the model inside the API:** couples API latency to torch and GPU memory.

## Consequences

- Alerts are only as honest as the calibration data; provisional profiles are labelled until real human lab sessions are captured.
- Calibration needs the training data and the `ml` group, so it runs on a developer machine, not in the stack.
- The false-alarm rate depends on session length and on how well lab humans match the training humans; both are reported, not hidden.
- Every model release needs a calibration file and an unwrap table (possibly with no rules) before it can alert.
