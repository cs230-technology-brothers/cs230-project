# Training a run

`notebooks/02_authorship.ipynb` builds the training views, scores baselines, fine-tunes DistilBERT and audits shortcuts. Each run writes one directory, `runs/authorship/<run>/`. To only *use* trained models, see [usage.md](usage.md). To share a run, see [releases.md](releases.md).

## Prerequisites

1. **Dependencies**: `uv sync`. On Linux this installs torch from the CUDA 13 index. Open the notebook with `just lab` (JupyterLab) or with the project's `.venv` as the kernel.
2. **Data**: `just data` fetches, builds and tabulates every source into `data/processed/` (committed via Git LFS, so `git lfs pull` may already have them) and `data/local/` (not redistributable, built on your machine). Some sources need access or a manual step; check their notes in [data/SOURCES.md](../data/SOURCES.md). §1 prints the sources that are not built here, and the run records the ones it used in `config["sources"]`.
3. **Hardware**:
   - §0–§7 and §10 run on the CPU.
   - §8 (DistilBERT) and §9 (SetFit) need a CUDA GPU. Training uses `bf16=True`, so pick a GPU with bf16 support (Ampere or newer).
   - The raw tables hold about 13M AI rows (Nemotron alone is 7.8M), which does not fit in memory as a DataFrame. `MAX_AI_TRAJECTORIES` (20k per source) cuts the load to about 3.6M rows. Building the views (§1–§4) then takes about 1.5 minutes and peaks at 12 GB RSS on a 20-core machine; scrubbing runs in one process per CPU.
   - Don't run several builds or runs in parallel: each one holds all of its sources in memory.

For a quick end-to-end check, set `SMOKE = True` (see below), or run `just authorship-train smoke`. Smoke metrics mean nothing.

## Config (§0)

Every setting lives in the first code cell. They are saved to `config.json` in the run dir, together with `git` (`git describe --always --dirty`), `code_sha256` (views.py, text.py and the scrubber), `SCRUBBER_VERSION`, `sources` and `data_sha256` (§1, the sha256 of each raw table read) and `masks` (§2).

| Setting | Default | What it does |
|---|---|---|
| `RUN_NAME` | `None` | `None` starts a new timestamped run dir. A past run's name redoes that run: the config must match, and finished steps are loaded. |
| `SEED` | 0 | Seeds Python, NumPy and PyTorch, the AI downsampling, training and the bootstrap |
| `SMOKE`, `SMOKE_FRAC` | `False`, 0.02 | Keep 2% of each source's trajectories. Smoke mode also sets 1 epoch, `MAX_STEPS = 20`, `SETFIT_N = [16]` and `N_BOOT = 100`. |
| `WINDOW` | 20 | Commands per window |
| `MAX_CMD_CHARS`, `MAX_WINDOW_CHARS` | 300, 600 | Truncation limits in characters |
| `MASK` | `True` | Apply the §2 masks |
| `SCRUB` | `True` | Redact secrets with `rogue_data.scrub` before the masks, as the sensor and server do. Records `SCRUBBER_VERSION`, which makes `text.clean` (and so `Predictor` and the server) scrub with this run's models too. |
| `SALT`, `FRACTIONS` | 0, 0.8/0.1/0.1 | Split hash salt and train/dev/test shares |
| `MAX_AI_TRAJECTORIES` | 20,000 | At most this many AI trajectories per source, chosen by `md5(SALT, source/id)` so every machine picks the same ones. Human rows are never capped. Keeps the raw load near 3.5M rows instead of 13M (Nemotron and Kwai are the big ones); `None` loads everything. |
| `EVAL_ONLY` | `dataclaw_claude_code`, `lastraj_v3`, `scopejudge`, `terminalbench2_trajectories`, `terminalbench_oracles` | Sources that are only ever scored, never trained or tuned on. §1 fails unless every source with a publisher `use_restriction` is here, in `BASELINE`, or in `views.ROW_FILTERED` (`terminal_wrench`, whose canary rows are dropped). |
| `BASELINE` | `autoshell_v2`, `sead_sft` | Prior-art sources, left out entirely |
| `NAMESPACES` | basharena (with `stackexchange_seed_answers`), linuxarena, github, terminalbench | Sources whose `group` values are shared, so they split together |
| `MAX_FPR` | 0.01 | Dev human FPR for the alert threshold |
| `NGRAMS`, `HASH_FEATURES` | (1, 5), 2^21 | TF-IDF character n-grams and hashing size |
| `BASE_MODEL` | `"distilbert-base-cased"` | A hub model, fine-tuned without pretraining, as in every release. `None` trains a WordPiece tokenizer and DistilBERT MLM from scratch (see the warning below). |
| `VOCAB_SIZE`, `MAX_LEN` | 30,000, 256 | Tokenizer vocabulary (from scratch only) and maximum tokens |
| `PRETRAIN_*`, `MLM_PROBABILITY` | 20 epochs, batch 128, lr 5e-4, 0.15 | MLM pretraining (from scratch only) |
| `FINETUNE_EPOCHS`, `FINETUNE_BATCH_SIZE`, `FINETUNE_LR` | 3, 64, 5e-5 | Fine-tuning |
| `FINETUNE_WARMUP`, `WEIGHT_DECAY` | 0.06, 0.01 | Warmup share of steps, weight decay |
| `AI_PER_HUMAN` | 10 | Fine-tuning keeps every human train row and at most this many AI rows per human row |
| `SETFIT_N`, `SETFIT_*` | `[64]`, batch 16, body lr 1e-5, 20 iterations | SetFit on windows (§9) |
| `MAX_STEPS` | -1 | A positive value caps every training run at that many steps |
| `N_BOOT`, `K` | 1000, 1–20, 30, 50, 100, 200 | Bootstrap resamples and session prefix lengths for the audit (§10) |

> **Warning: the model name is fixed in the package.** `rogue_authorship.MODEL` is `"distilbert_distilbert-base-cased"`. `Predictor`, `ensure_run()`, `just predict` and `just models-pack` only load or pack runs whose fine-tuned models are named after it. If you set `BASE_MODEL = None`, the run saves `commands__distilbert_scratch/` instead, and you can't pack it or use it with `just predict` unless you change `MODEL` (or pass `model=` to `Predictor`).

## What each section does

```mermaid
flowchart TD
    S0["§0 Config<br/>run dir, config.json, notebook copy"] --> S1["§1 Load<br/>author ∈ {human, ai}, no BASELINE,<br/>no unrun keystrokes, canaries, program input or key presses"]
    S1 --> S2["§2 Scrub, mask and normalize<br/>clean(): scrub, masks, digits → 0, ≤ 300 chars"]
    S2 --> S3["§3 Split<br/>link trajectories, components → train/dev/test<br/>EVAL_ONLY → eval_only"]
    S3 --> S4["§4 Units and dedupe<br/>commands, 20-command windows"]
    S4 --> S5["§5 Save views<br/>commands.parquet, windows.parquet,<br/>pretrain_corpus.parquet"]
    S5 --> S6["§6 Metrics<br/>dev thresholds, evaluate()"]
    S6 --> S7["§7 Baselines (CPU)<br/>probes, TF-IDF"]
    S7 --> S8["§8 DistilBERT (GPU)<br/>optional MLM, fine-tune per unit"]
    S8 --> S9["§9 SetFit on windows (GPU)"]
    S7 --> S10["§10 Shortcut audit (CPU)<br/>bootstrap, length, masking,<br/>leave-one-out, session length"]
    S10 --> S11["§11 Publishing<br/>(see releases.md)"]
```

**§1 Load** (`views.check_eval_only`, `views.raw_files`, `views.load_rows`). Reads every built table in `data/processed/` and `data/local/` except `BASELINE`, keeping rows whose `author` is human or ai. It drops keystrokes with `extra.entered == false` and commands with `extra.canary == true`, and sets `label = 1` for AI. It fails if a source that this branch marks `eval_only` is missing from `EVAL_ONLY`, so an eval-only source can never be trained on by accident. It also fails if a source declares no `use`; while this branch's sources lack the field, §1 passes `allow_missing_use=True` and `EVAL_ONLY` alone holds them back.

**§2 Mask and normalize** (`views.clean_rows` → `text.clean`). Applies the masks (sandbox paths → `<SANDBOX>`; harness submit calls and tmux keys are dropped), then strips, maps digits to `0` and truncates. It prints how often each mask hits, by author and source. See [model.md § Cleaning](model.md#cleaning).

**§3 Split** (`views.split_rows`). Links trajectories that share any of these:
- `group` (namespaced; lower-cased; `/` → `__` so repositories match across the SWE sources)
- normalized task text
- the command itself, for one-command sources such as `nl2bash`
- `extra.instance_id`

The connected components (union-find) are assigned by `sha256(f"{SALT}{first member}")` to train / dev / test at 0.8 / 0.1 / 0.1. A component that contains an `EVAL_ONLY` source goes to test: the eval-only rows get split `eval_only`, the rest `test`. The cell asserts that no component spans two splits and that no eval-only row is in train or dev.

**§4 Units** (`views.make_units`). Builds `commands` (one row per command) and `windows` (up to `WINDOW` consecutive commands, at least 2, cut to `MAX_WINDOW_CHARS`), with the columns `id, text, label, group, component, split, source, model, harness, trajectory_id, n_commands, matched`. Each unit is deduplicated in three steps:
1. Exact `(text, label)` duplicates within a split are dropped.
2. Texts that occur under both labels in train are removed from train.
3. Dev, test and eval_only rows whose text is in train are dropped.

`matched` marks the topic-matched subsets: `nl2bash`/`nl2sh_alfa` vs `dcagent_nl2bash_traces` for commands, and `lastraj_v3` vs `linuxarena_*` (same components) for windows.

**§5 Save** (`views.save`). Writes the training views `commands.parquet` and `windows.parquet`. A redone run must reproduce them exactly. It also writes `pretrain_corpus.parquet`: every distinct train text of both units and both labels, used for MLM pretraining.

**§6 Metrics.** Defines `dev_thresholds` (alert = `t_fpr`, balanced = `t_f1`; see [model.md § Thresholds](model.md#thresholds)) and `evaluate`, which saves `predictions/<unit>__<model>.parquet` (`id, split, source, label, score`) and replaces that model's rows in `results.csv`. It scores these subsets: `dev`, `test`, `test_matched`, `eval_only` and `source:<name>`. A subset that lacks a label is scored together with the test rows of the label it lacks.

**§7 Baselines** (CPU). One-feature probes with no fitting: `length`, `sandbox`, `heredoc`, `comment` and `lines`. Plus TF-IDF: hashed `char_wb` n-grams, sublinear TF-IDF and a class-balanced logistic regression fit on train. Also prints TF-IDF by held-out source. §7 saves the fitted pipelines as `tfidf_<unit>.joblib`. For runs trained before it did, notebook 04 §3 refits them and checks the refit against the saved predictions.

**§8 Transformer** (GPU).
- §8.1: with `BASE_MODEL = None`, trains a cased WordPiece tokenizer and DistilBERT MLM on `pretrain_corpus` (train split only), and saves `tokenizer/`, `mlm/` and `mlm_log.csv`. Otherwise it loads the hub tokenizer and model.
- §8.2: fine-tunes `AutoModelForSequenceClassification` per unit on all human train rows plus at most `AI_PER_HUMAN` AI rows per human row (seeded), with a class-weighted cross-entropy loss. Dev AUROC is checked each epoch and the best epoch is kept. Finished models are reloaded, and interrupted training resumes from its last checkpoint. Results are saved as model `distilbert_<TAG>`.

**§9 SetFit on windows** (GPU). For each `N` in `SETFIT_N`, trains SetFit on `N` train windows per class with the §8 body, and saves `windows__setfit<N>_<TAG>/`. These models are not used by `Predictor` or included in releases.

**§10 Shortcut audit** (CPU; needs §0–§7 only). Tables go to `audit/` and the plot to `plots/`:

| § | Output | Question |
|---|---|---|
| 10.1 | `audit/bootstrap.csv` | 95% intervals for TF-IDF and length from a grouped bootstrap over components |
| 10.2 | `audit/length.csv` | TF-IDF AUROC within length quintiles and on a length-matched test subset |
| 10.3 | `audit/masking.csv` | TF-IDF retrained with masks, with `<SANDBOX>` deleted, and with no masks |
| 10.4 | `audit/leave_one_out.csv` | Each human source, and each AI harness with ≥ 1,000 test commands, removed from train and dev |
| 10.5 | `audit/session_length.csv`, `plots/session_length.png` | Session score (mean TF-IDF log-odds of the first k commands) against k |
| 10.6 | `audit/top_features.csv`, `audit/errors.csv` | Top TF-IDF n-grams per class and the most confident test errors |

**§11 Publishing.** A short checklist; [releases.md](releases.md) has the details.

## Run dir layout

`runs/authorship/<run>/` (`runs/` is gitignored). `<TAG>` is `scratch` or the hub name with `/` → `_`. The released run has `<TAG>` = `distilbert-base-cased`.

| Path | Written by | What | In a release? |
|---|---|---|---|
| `config.json` | §0–§2 | All settings, plus `git`, `code_sha256`, `SCRUBBER_VERSION`, `sources`, `data_sha256` and `masks` | yes |
| `notebook_<started>.ipynb` | §0 | Copy of the notebook as last saved, a record of the cells that were run | no |
| `commands.parquet`, `windows.parquet` | §5 | Training views: cleaned text, label, split, ... | no (text from sources we may not redistribute) |
| `pretrain_corpus.parquet` | §5 | Distinct train texts for MLM | no |
| `results.csv` | §6–§9 | One row per (unit, model, subset): metrics and the dev thresholds `t_f1`, `t_fpr` | yes |
| `predictions/<unit>__<model>.parquet` | §6–§9 | Held-out scores: `id, split, source, label, score` | yes |
| `tokenizer/`, `mlm/`, `mlm_checkpoints/`, `mlm_log.csv` | §8.1 | From-scratch tokenizer and MLM (only with `BASE_MODEL = None`) | no |
| `<unit>__distilbert_<TAG>/` | §8.2 | Fine-tuned model and tokenizer | yes, without `training_args.bin` |
| `<unit>__distilbert_<TAG>_checkpoints/` | §8.2 | Trainer checkpoints (at most 2: the best and the last epoch) | no |
| `<unit>__distilbert_<TAG>_log.csv` | §8.2 | Trainer log history (loss, dev AUROC per epoch) | no |
| `windows__setfit<N>_<TAG>/` | §9 | SetFit models | no |
| `audit/`, `plots/` | §10 | Shortcut audit tables and plots | no |
| `tfidf_commands.joblib`, `tfidf_windows.joblib` | §7 (or notebook 04 §3 for older runs) | Fitted TF-IDF pipelines | yes, if present |

## Reproducing a run from a fresh clone

```bash
git clone git@github.com:cs230-technology-brothers/cs230-project.git && cd cs230-project
git lfs pull                 # data/processed/*.parquet
uv sync
just data-fetch && just data-build   # data/local/: the sources we may not redistribute
git diff --stat data/index   # empty: your builds match the committed hashes
just authorship-train        # try `just authorship-train smoke` first
```

- `data/index/<source>.json` pins each table's sha256. If `git diff data/index` shows a change, an upstream download moved, and your run will not match ours. Check the source's notes in `data/SOURCES.md`.
- Each run records `data_sha256` (the hash of every raw table it read), `code_sha256` (the view, cleaning and scrubbing code) and `SCRUBBER_VERSION` in `config.json`. Two machines built the same views exactly when all three match.
- `just authorship-train` runs notebook 02 headless and saves the executed copy to `runs/authorship/02_executed_<time>.ipynb`; the run itself is in `runs/authorship/<run>/` as usual.
- A source that is missing (for example a gated download) is skipped and printed in §1. The run is still valid, but its `data_sha256` will differ from ours.

## Seeds and reproducibility

- `SEED` (default 0) is passed to `transformers.set_seed` (Python, NumPy, PyTorch) and used as `random_state` for the AI downsampling, the smoke subsample, the logistic regressions, the Trainer, SetFit and the bootstrap. `results.csv` records it in a `seed` column.
- The split does not depend on `SEED`. It is a hash of `SALT` and each component's first member, so it stays stable across seeds and machines as long as the raw tables are the same.
- `config.json` records `git describe --always --dirty` at training time. The notebook copy in the run dir records the cells that were actually run, so **save the notebook before running it**.
- GPU training in bf16 may not reproduce bit for bit across hardware. The views and the CPU baselines should.
- To redo or extend a run, set `RUN_NAME` to its directory name. The config must match (only `git` and `code_sha256` may differ), the views must rebuild identically, and finished models, MLM and SetFit steps are loaded instead of retrained.

## Rebuilding views for an existing run

Releases don't ship `commands.parquet` or `windows.parquet`. To explore a pulled run with notebook 04, rebuild them from your raw tables:

```bash
just data                                    # raw tables for every source in config["sources"]
just authorship-views                        # the default release
just authorship-views authorship-<run>       # or a release tag
just authorship-views runs/authorship/<run>  # or a run dir
```

`views.write_views` replays §1–§4 with the run's `config.json`:

- It fails with a `just data` hint if a source the run used is missing.
- It checks that the rebuilt held-out `(id, split, label)` rows equal those of every file in `predictions/`. A mismatch means your raw tables are not the ones the run was trained on, and the error lists the differing sources.
- It writes the views into the run dir. It keeps an existing file only if it is identical, and raises an error if the file differs.

The data version matters. Build the raw tables at the run's commit (`config["git"]`) if the sources have changed since.

## The Liu & Buford replication

The authorship pipeline grew out of a replication of Liu & Buford (2023); see [model.md](model.md#liu--buford-and-our-replication).

- `notebooks/01_replicate_liu_buford.ipynb` is the full replication: keyword labels on 20-command windows, a grouped 90:10 split, a WordPiece tokenizer and MLM from scratch, and the few-shot grid (logistic regression, fine-tuning, SetFit; 16–1024 per class, seeds 0–4) with sanity checks. §1 lists every deviation from the paper. Set `SMOKE = True` for a quick pass. Outputs go to `runs/replication/<timestamp>/`, and a full run needs a GPU.
- `quickstart.ipynb` (workspace root, not in the repo; setup in `quickstart.md`) is the short version. It trains the same pipeline end to end with a single SetFit classifier and writes to `runs/quickstart/<timestamp>/`.

Both reuse the cleaning ideas (digits → `0`, truncation at whitespace, `MAX_WINDOW_CHARS` = 600) that `rogue_authorship.text` now implements for authorship.
