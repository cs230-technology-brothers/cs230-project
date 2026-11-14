# Training a run

Training lives in the `rogue_authorship` package and is driven by a TOML config. `just authorship-train <config>` builds the training views, fits the baselines, fine-tunes the transformers, scores everything and runs the shortcut audit. Each run writes one directory, `runs/authorship/<run>/`. The notebooks write no run dir: `02_train_authorship.ipynb` walks through how the commands model is trained (the same package code, smoke-size by default), and `03_test_authorship.ipynb` tests a run or release and scores your own commands. To only *use* trained models, see [usage.md](usage.md). To share a run, see [releases.md](releases.md).

## From a fresh clone

```bash
git clone git@github.com:cs230-technology-brothers/cs230-project.git && cd cs230-project
git lfs pull                       # data/processed/*.parquet
uv sync                            # on Linux, torch from the CUDA 13 index
just data-fetch && just data-build # data/local/: the sources we may not redistribute (see data/SOURCES.md)
git diff --stat data/index         # empty: your builds match the committed hashes
just authorship-train configs/authorship/smoke.toml        # every stage in a few minutes; metrics mean nothing
# no GPU? the same smoke with the CPU models only:
#   CUDA_VISIBLE_DEVICES= just authorship-train configs/authorship/smoke.toml --set 'models.kinds=["probes", "tfidf"]' --set models.serve=none
just authorship-train configs/authorship/distilbert.toml   # the released model (GPU, about an hour)
just models-pack <run>             # then see releases.md
```

- `data/index/<source>.json` pins each raw table's sha256. If `git diff data/index` shows a change, an upstream download moved and your run will not match ours; check the source's notes in `data/SOURCES.md`. A missing source (for example a gated download) is skipped and printed; the run is still valid, but its `data_sha256` differs from ours.
- **Hardware.** Views, probes, TF-IDF and the audit run on the CPU. `hf_classifier` and `setfit` need a CUDA GPU with bf16 (Ampere or newer). Building the views loads about 3.6M rows (`max_ai_trajectories` = 20k per AI source) and peaks at about 12 GB RSS; don't run several builds or runs in parallel.

## Commands

All are `uv run python -m rogue_authorship <command>` wrapped by just recipes (`--help` on each):

| Recipe | What |
|---|---|
| `just authorship-train <config.toml> [--smoke] [--run <name>] [--stages a,b] [--set section.key=value ...]` | Train a config into `runs/authorship/<timestamp>/` (or `--run <name>`) |
| `just authorship-audit <run> [--sections masking,length] [--force]` | Run (or redo) the shortcut audit of a run, old notebook runs included |
| `just authorship-compare <runA> <runB>` | Two runs' metrics side by side; refused unless both read the same data and built the same views |
| `just authorship-views [<run>]` | Rebuild a run's (or a release's) training views from your raw tables ([below](#rebuilding-views-for-an-existing-run)) |
| `just liu-buford-train <config.toml> [same flags]` | The Liu & Buford replication ([below](#the-liu--buford-replication)) |
| `just models-pack <run>`, `just models-publish <tag>`, `just predict` | Releases and scoring ([releases.md](releases.md), [usage.md](usage.md)) |

- `--smoke` applies the pipeline's smoke config (`configs/authorship/smoke.toml`: 2% of each source's trajectories, 1 epoch of at most 20 steps, `setfit.n = [16]`, 100 bootstrap resamples) to any config, and appends `-smoke` to its name.
- The config path comes first: `just authorship-train --smoke` is refused with a usage line.
- `--set` overrides one value, parsed as TOML: `--set finetune.lr=3e-5`, `--set setfit.n=[16,64]`, `--set encoder.base_model=none`, `--set data.smoke=true` (lowercase). Every value must have the type of the same key in `distilbert.toml` (`liu_buford.toml` for the replication), so `--set data.smoke=False` (a string, not a TOML boolean) is refused.
- `--run <name>` resumes a run dir (a name under `runs/authorship/` or a path). The resolved config must equal the one it was run with (only `name` and `description` may differ), and so must its data hashes, scrubber version and masks; otherwise the run is refused. Start a new run instead. A pulled release (it has `MANIFEST.sha256`) is read-only: `--run` and `authorship-audit` refuse it.

## Configs

`configs/authorship/*.toml`, read with `tomllib` (conventions of the `rogue_eval` lab framework): top-level `name`, `description`, `pipeline` (`authorship` or `liu_buford`) and `seed`, then one table per concern. `extends = "other.toml"` merges another config under this one (tables merge, values replace).

| Config | What |
|---|---|
| `distilbert.toml` | The released model; values identical to run `20261114-153013` |
| `smoke.toml` | `extends = "distilbert.toml"` with the smoke settings |
| `liu_buford.toml`, `liu_buford_smoke.toml` | The Liu & Buford replication |

The tables of `distilbert.toml`; each key is commented there:

| Table | Keys |
|---|---|
| `[data]` | `smoke`, `smoke_frac`, `window`, `max_cmd_chars`, `max_window_chars`, `mask`, `scrub`, `salt`, `max_ai_trajectories`, `eval_only`, `baseline`; `[data.fractions]`, `[data.namespaces]` |
| `[models]` | `kinds` (the model kinds to train, in `rogue_authorship.models.KINDS`), `serve` (the kind `Predictor` and releases use) |
| `[eval]` | `max_fpr` (the alert threshold flags at most this share of dev's human rows) |
| `[tfidf]` | `ngrams`, `hash_features` |
| `[encoder]` | `base_model` (a hub id, or `"none"`: WordPiece tokenizer and DistilBERT pretrained from scratch), `vocab_size`, `max_len` |
| `[pretrain]` | MLM pretraining, only when `base_model = "none"`: `eval_frac`, `epochs`, `batch_size`, `lr`, `mlm_probability`, `warmup` |
| `[finetune]` | `epochs` (the epoch with the best dev AUROC is kept), `batch_size`, `lr`, `warmup` |
| `[train]` | `weight_decay`, `ai_per_human` (fine-tuning keeps every human train row and at most this many AI rows each), `max_steps` |
| `[setfit]` | `n` (windows per class), `batch_size`, `body_lr`, `iterations` |
| `[audit]` | `n_boot`, `k` (session prefix lengths) |

> **The served model name.** `rogue_authorship.MODEL` is `"distilbert_distilbert-base-cased"`, the name of `hf_classifier` on that hub model. Releases record their served models (`SERVE_NAMES`, `SERVE_FILES` in `config.json`) and `Predictor` loads those, but the server's calibration still looks up `MODEL`; a run with another encoder or `serve` kind can be packed and used with `just predict`, not yet served. `serve` must name a kind with one model per unit that has files to ship (`hf_classifier` or `tfidf`, not `probes` or `setfit`), and the server (`Predictor(serving=True)`) loads only pickle-free kinds (`Model.pickle_free`: `hf_classifier`), never joblib or SetFit pickles.

## Stages

`rogue_authorship.pipeline`. A plain run does every stage and skips work whose output exists, so rerunning a run dir resumes it. `evaluate` saves each model's fingerprint (sha256 of its files) in `predictions/fingerprints.json` and re-scores a model whose files changed since. Naming stages (`--stages evaluate,audit`) redoes just those: the views are rebuilt (and must equal the saved ones), CPU models are refit, every model is re-scored and every audit table rewritten. Any stage builds missing views first. Trained transformers are never refit, and a fit resumes from its `_checkpoints/` dir (a finished one restores the same model); to retrain one, delete both `<unit>__<name>/` and `<unit>__<name>_checkpoints/`, then rerun (or `--stages models,evaluate`). Reusing saved views built by other code (`code_sha256`) prints a warning; audit sections that read the raw tables (`masking`, and `session_length` for runs without `sequences.parquet`) first check them against the run's `data_sha256` and refuse changed ones.

| Stage | Code | What |
|---|---|---|
| `views` | `views.py` | Load every built source with `author` human or ai (no `baseline` sources, unrun keystrokes, canaries, program input or key presses); scrub, mask, normalize (`text.clean`, see [model.md § Cleaning](model.md#cleaning)); split linked trajectories (shared group, task, one-command text, SWE instance) by a hash of `salt` into train/dev/test, `eval_only` sources into their own split; build `commands` and `windows` and deduplicate them. Writes `commands.parquet`, `windows.parquet`, `sequences.parquet` (held-out commands in order, for the audit) and `pretrain_corpus.parquet`. |
| `baselines` | `models/probes.py`, `models/tfidf.py` | One-feature probes with no fitting (`length`, `sandbox`, `heredoc`, `comment`, `lines`) and hashed character n-gram TF-IDF + class-balanced logistic regression (`tfidf_<unit>.joblib`) |
| `models` | `models/hf_classifier.py`, `models/setfit.py` | Per unit, `AutoModelForSequenceClassification` on `encoder.base_model` (or a scratch tokenizer and MLM), class-weighted loss, best dev-AUROC epoch (`<unit>__distilbert_<tag>/`); SetFit on windows (`windows__setfit<n>_<tag>/`) |
| `evaluate` | `metrics.py` | Dev thresholds (alert = at most `max_fpr` of dev's humans, balanced = best dev macro F1; [model.md § Thresholds](model.md#thresholds)), then every model on dev, test, matched test, eval-only and each held-out source → `predictions/`, `results.csv`, `results_long.csv` |
| `audit` | `audit.py` | The shortcut audit (CPU), below |

The audit's sections (`--sections`), each written to `audit/`:

| Section | Output | Question |
|---|---|---|
| `bootstrap` | `bootstrap.csv` | 95% intervals for TF-IDF and length from a grouped bootstrap over components |
| `length` | `length.csv` | TF-IDF AUROC within length quintiles and on a length-matched test subset |
| `masking` | `masking.csv` | TF-IDF retrained with masks, with `<SANDBOX>` deleted, and with no masks |
| `leave_one_out` | `leave_one_out.csv` | Each human source, and each large AI harness, removed from train and dev |
| `session_length` | `session_length.csv`, `plots/session_length.png` | Session score (mean TF-IDF log-odds of the first k commands) against k |
| `top_features` | `top_features.csv`, `errors.csv` | Top TF-IDF n-grams per class and the most confident test errors |

### Adding a model

One module, one registry entry, one config: subclass `models.base.Model` (`names`, `fit(train, dev, run_dir)`, `load(run_dir)`, `score(texts)` → log-odds of AI, `files()`), add `"<kind>": "rogue_authorship.models.<module>:<Class>"` to `models.KINDS`, put the kind in a config's `[models] kinds` with its own `[<kind>]` table, and run it. Its rows appear in `results.csv` (`metrics.report(run_dir)` tabulates them).

## Run dir layout

`runs/authorship/<run>/` (`runs/` is gitignored). `<tag>` is the hub name with `/` → `_`, or `scratch`.

| Path | What | In a release? |
|---|---|---|
| `config.resolved.toml` | The config as run (extends, `--smoke` and `--set` applied) | no |
| `config.json` | Its flat UPPER_CASE keys (as the old notebook 02 wrote them; releases, `Predictor` and the server read them), plus `git` and `code_sha256` (of the session that created the run; resuming keeps them), `SCRUBBER_VERSION`, `sources`, `data_sha256`, `masks`, `SERVE_NAMES`, `SERVE_FILES` | yes |
| `meta.json` | git sha, code and data hashes (the first session's), the views' hash, seed, host, and every session's argv, stages, start and end time, git sha, dirty flag and code hash | no |
| `commands.parquet`, `windows.parquet`, `sequences.parquet`, `pretrain_corpus.parquet` | Training views | no (text from sources we may not redistribute) |
| `results.csv` | One row per (unit, model, subset): metrics and the dev thresholds `t_f1`, `t_fpr` | yes |
| `results_long.csv` | The same in long format: one row per (run, unit, test set, model, metric) | no |
| `predictions/<unit>__<model>.parquet` | Held-out scores: `id, split, source, label, score` | yes |
| `predictions/fingerprints.json` | Each scored model's fingerprint, so a refit model is re-scored | no |
| `<unit>__distilbert_<tag>/` | Fine-tuned model and tokenizer | yes, without `training_args.bin` |
| `<unit>__distilbert_<tag>_checkpoints/`, `_log.csv` | Trainer checkpoints and log history | no |
| `tokenizer/`, `mlm/`, `mlm_checkpoints/`, `mlm_log.csv` | Scratch tokenizer and MLM (`base_model = "none"` only) | no |
| `windows__setfit<n>_<tag>/` | SetFit models | no |
| `tfidf_commands.joblib`, `tfidf_windows.joblib` | Fitted TF-IDF pipelines | yes |
| `audit/`, `plots/` | Shortcut audit tables and plots | no |

Runs trained by the old notebook 02 have `config.json` but no `config.resolved.toml` or `meta.json`; they still load, pack, audit and resume (`--run` compares their flat keys). If one lacks the TF-IDF joblibs, `just authorship-train <its config> --run <run> --stages baselines` fits them, building the views first if the run dir lacks them (`configs/authorship/distilbert.toml` matches run 20261114-153013; for other runs `--set` the values that differ from its `config.json`); the next plain resume re-scores them. A pulled release cannot be refit (it is read-only); both pinned releases ship their TF-IDF baselines.

## Seeds and reproducibility

- `seed` seeds Python, NumPy and PyTorch at the start of every stage and right before every transformer fit, and is the `random_state` of the smoke subsample, the AI downsampling of fine-tuning, the logistic regressions, the Trainer, SetFit and the bootstrap.
- The split does not depend on `seed`: it is a hash of `salt` and each linked component's first member, so it is stable across seeds and machines as long as the raw tables are the same.
- `config.json` and `meta.json` record `data_sha256` (every raw table read), `code_sha256` (views, cleaning and scrubbing code) and `SCRUBBER_VERSION`; two machines build the same views exactly when all three match. `config.json`'s `git` (`git describe --always --dirty`) is the commit that created the run; `meta.json` records every session's.
- The views, probes and TF-IDF reproduce exactly. GPU training (fine-tuning, SetFit, MLM) in bf16 is close but not bit for bit, even on one machine (scores within about 1e-3 in our smoke reruns).

## Rebuilding views for an existing run

Releases don't ship the views. To browse a pulled run's held-out rows (or calibrate the server, which reads `commands.parquet`), rebuild them from your raw tables:

```bash
just data                                    # raw tables for every source in config["sources"]
just authorship-views                        # the default release
just authorship-views authorship-<run>       # or a release tag, or a run dir
```

`views.write_views` replays the views stage with the run's `config.json`. It fails with a `just data` hint if a source the run used is missing, checks that the rebuilt held-out `(id, split, label)` rows equal those of every file in `predictions/` (a mismatch lists the differing sources), and writes the views into the run dir, refusing to overwrite a different file. Build the raw tables at the run's commit (`config["git"]`) if the sources have changed since.

## The Liu & Buford replication

The authorship pipeline grew out of a replication of Liu & Buford (2023); see [model.md](model.md#liu--buford-and-our-replication). `rogue_authorship.replication.liu_buford` trains it (`pipeline = "liu_buford"`) into `runs/replication/<run>/`, and `notebooks/01_replicate_liu_buford.ipynb` shows a run's results (the newest, or `LIU_BUFORD_RUN`).

```bash
just liu-buford-train configs/authorship/liu_buford_smoke.toml   # ~1% of trajectories, about 5 minutes
just liu-buford-train configs/authorship/liu_buford.toml         # full run (GPU)
just liu-buford-train configs/authorship/liu_buford.toml --run <name> --set "few_shot.seeds=[0,1,2,3,4,5]"  # add seeds
```

Stages: `data` (keyword labels on 20-command windows, a grouped 90:10 split; `all_windows.parquet`, `windows.parquet`), `pretrain` (a WordPiece tokenizer and DistilBERT MLM from scratch; `tokenizer/`, `mlm/`, `mlm_log.csv`), `few_shot` (logistic regression on frozen embeddings, fine-tuning and SetFit on 16–2048 samples per class, seeds 0–4; `metrics.csv`, `preds/`) and `sanity` (the length-only baseline; `length_metrics.csv`). On resume the data stage rebuilds and checks the split, and only `few_shot.seeds` and `few_shot.samples_per_class` may change. The `tokenizers` WordPiece trainer is not deterministic across processes, so two runs of one config can differ by a few vocabulary entries. Like the authorship views, the replication reads only sources it may train on: it applies `views.check_restrictions`, drops canary rows, and keeps the restricted benchmarks (`lastraj_v3`, `terminalbench2_trajectories`, `terminalbench_oracles`) in `eval_only`. Its numbers therefore differ from runs of the old notebook 01, which trained on them.

`quickstart.ipynb` (workspace root, not in the repo; setup in `quickstart.md`) is a short version that trains one SetFit classifier end to end into `runs/quickstart/<timestamp>/`.
