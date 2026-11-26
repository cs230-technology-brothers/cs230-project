# Training a run

Training lives in the `rogue_authorship` package and is driven by a TOML config. `just authorship-train <config>` builds the training views, fits the baselines, fine-tunes the transformers, scores everything and runs the shortcut audit. Each run writes one directory, `runs/authorship/<run>/`. [Walkthrough](#walkthrough-what-a-run-does) below follows one run step by step, and `notebooks/02_test_authorship.ipynb` tests a finished run or release and scores your own commands. To only *use* trained models, see [usage.md](usage.md). To share a run, see [releases.md](releases.md).

## From a fresh clone

```bash
git clone git@github.com:cs230-technology-brothers/cs230-project.git && cd cs230-project
git lfs pull                       # data/processed/*.parquet
uv sync --group authorship         # the classifier's packages; on Linux, torch from the CUDA 13 index
just data-fetch && just data-build # data/local/: the sources we may not redistribute (see data/SOURCES.md)
git diff --stat data/index         # empty: your builds match the committed hashes
just authorship-train configs/authorship/smoke.toml        # every stage in a few minutes; metrics mean nothing
# no GPU? the same smoke with the CPU models only:
#   CUDA_VISIBLE_DEVICES= just authorship-train configs/authorship/smoke.toml --set 'models.kinds=["probes", "tfidf"]' --set models.serve=none
just authorship-train configs/authorship/distilbert.toml   # a new run with the release's settings (GPU, about an hour)
just authorship-train configs/authorship/release-20261114-153013.toml   # the release itself, on its 22 tables
just models-pack <run>             # a run name or dir; then see releases.md
```

- `data/index/<source>.json` pins each raw table's sha256. If `git diff data/index` shows a change, an upstream download moved and your run will not match ours; check the source's notes in `data/SOURCES.md`.
- **Which tables a run reads.** `distilbert.toml` and `smoke.toml` have `data.sources = "none"`: a run reads every table in `data/processed/` and `data/local/` except `baseline`'s, and records what it found in `config.json`'s `sources`; a missing source is then skipped, except an `eval_only` one, which is an error (as is one whose table has no usable rows): its sessions pull the components they link to into test, so without it the split changes. So on a clone without a `lastraj_v3` table a `distilbert.toml` run stops until `just data` builds it (its fetch currently fails, issue #60). A smoke run (`data.smoke = true`) prints the missing `eval_only` source as left out and goes on, since smoke numbers mean nothing. `release-20261114-153013.toml` names the release's 22 sources in `data.sources`, so it rebuilds the release's views even when more tables exist (views_sha256 `7929ae125b7b1f05`); a listed source without a table, or whose table has no usable rows, is an error. A config that names its sources may leave an `eval_only` source out on purpose, as that one leaves out `lastraj_v3`; that is printed. Use it to rebuild or resume the release, not for new runs: without `lastraj_v3` the split keeps LinuxArena sessions linked to it in train and dev ([model.md](model.md#data)).
- **Hardware.** Views, probes, TF-IDF and the audit run on the CPU. `hf_classifier` and `setfit` need a CUDA GPU with bf16 (Ampere or newer). `char_cnn` trains on CUDA, Apple's MPS or the CPU, and scores on the CPU. Measured as macOS's peak memory footprint (`/usr/bin/time -l`) on a 24 GB Apple M4 Pro laptop, with the probes and TF-IDF on 22 sources' full tables (not the release's views: 4.34M rows loaded with `max_ai_trajectories` = 20k per AI source, 2.45M commands, 1.62M of them train): building the views peaks at 9.8 GB (1.2 min), `baselines`, which fits TF-IDF on all train commands, not on a sample, at 11.4 GB (1.6 min for commands and 0.5 min for windows), `evaluate` at 3.7 GB (under 1 min; 4.3 GB in one of five runs) and the audit at 9.1 GB (7 min). That is with macOS's default allocator, which keeps freed large blocks in the footprint; with `MallocLargeCache=0`, which returns them at once, the views peak at 6.0 GB, `baselines` at 6.7 GB, `evaluate` at 2.5 GB and the audit at 6.3 GB (7 min). The GPU stages were not re-measured. Plan for 24 GB of RAM, and don't run several builds or runs in parallel.

## Walkthrough: what a run does

`just authorship-train configs/authorship/smoke.toml` goes through every step below in a few minutes (it needs the raw tables of `just data`, and a GPU for the transformers; the CPU-only variant is above). Each step names the code it runs, the same code the full config runs.

1. **Config** (`rogue_authorship.config`). `config.load` resolves the TOML file (`extends`, `--smoke`, then `--set`) and checks every value's type against `distilbert.toml`, the ranges of sizes, counts and rates (positive epochs, batch sizes and lengths, ordered n-gram bounds, train and dev fractions above 0), and that every `eval_only`, `baseline` and namespace entry names a known source. The views stage reads only tables named after a known source whose `source` column matches the file name, and prints the sources it read. `config.flat` gives the UPPER_CASE keys the code reads, and `Pipeline.computed()` adds what the checkout decides: the masks, the scrubber version, the served models' files and, if the config names them (`data.sources`), the sources. All of it goes to the run's `config.json`, the resolved config to `config.resolved.toml`.
2. **Load** (`views.load_rows`, stage `views`). `check_restrictions` first refuses a config that would train on a source whose publisher restricts its use. Then every table of `data.sources` (all built tables if the config names none, except `baseline`) is read: one row per command typed into a terminal, labelled by `author`, without benchmark canaries, keystrokes that never ran, input to a running program or key presses, and with at most `max_ai_trajectories` AI trajectories per source. An `eval_only` source without a table is an error, unless `data.sources` leaves it out on purpose (then it is printed).
3. **Clean and split** (`views.clean_rows`, `views.split_rows`). `text.clean` scrubs secrets, masks sandbox paths and harness giveaways, replaces digit runs with `0` and truncates; serving cleans with the same function. Trajectories that share a group, a task, a task title (Nemotron skill tasks), a one-command text or a SWE instance are linked, and each linked component goes to train, dev or test by a hash of `salt` and its first member, so near-duplicate tasks never straddle train and test. A component with an `eval_only` session goes to test, and the `eval_only` rows to their own split.
4. **Units** (`views.make_units`). The `commands` view (one row per command) and the `windows` view (20 consecutive commands), each deduplicated: duplicates within a split, train texts found under both labels, and held-out texts already in train are dropped. They are saved as `commands.parquet` and `windows.parquet`; the rest of the run reads only these.
5. **Baselines** (stage `baselines`): the one-feature probes and hashed TF-IDF + logistic regression, per unit.
6. **Fine-tuning** (stage `models`, `models/hf_classifier.py`). `distilbert-base-cased` gets a new 2-label head. `finetune_sample` keeps every human train row and at most `ai_per_human` AI rows per human row; `class_weights` and `weighted_loss` weight the cross-entropy inversely to class frequency; dev is scored after each epoch (`dev_auroc`) and the epoch with the best dev AUROC is kept (`training_args`). The commands and windows models are trained the same way, one after the other; SetFit adds a few-shot windows model for comparison.
7. **Evaluate** (stage `evaluate`, `metrics.py`). Every model scores dev, test and eval-only. P(AI) is the softmax of the logits. Both thresholds come from dev (alert: at most `max_fpr` of dev's humans flagged; balanced: best dev macro F1) and are applied unchanged to test, the matched subsets, eval-only and each held-out source: `results.csv`, `predictions/`. For reference, the full config gives test AUROC 0.998 and TPR 0.961 at FPR 0.009 on commands (release `authorship-20261114-153013`); smoke numbers only check the code.
8. **Audit** (stage `audit`): the shortcut checks of [the table below](#stages).

Then test the run: open `notebooks/02_test_authorship.ipynb` with `RUN = release.RUNS_DIR / "<run>"` (a relative path is read from the kernel's directory, `notebooks/`), or `just authorship-predict --run runs/authorship/<run>`. To look at what the model was trained on:

```python
import pandas as pd

commands = pd.read_parquet("runs/authorship/<run>/commands.parquet")
print(pd.crosstab(commands["split"], commands["label"]))  # label 0 = human, 1 = AI
print(commands.sample(5, random_state=0)[["source", "text", "label", "split"]])
```

## Commands

All are `uv run --group authorship python -m rogue_authorship <command>` wrapped by just recipes (`--help` on each):

| Recipe | What |
|---|---|
| `just authorship-train <config.toml> [--smoke] [--run <name>] [--stages a,b] [--set section.key=value ...]` | Train a config into `runs/authorship/<timestamp>/` (or `--run <name>`) |
| `just authorship-audit <run> [--sections masking,length] [--force]` | Run (or redo) the shortcut audit of a run, old notebook runs included |
| `just authorship-compare <runA> <runB>` | Two runs' metrics side by side; refused unless both read the same data and built the same views |
| `just authorship-views [<run>] [--out <dir>]` | Rebuild a run's (or a release's) training views from your raw tables ([below](#rebuilding-views-for-an-existing-run)) |
| `just liu-buford-train <config.toml> [same flags]` | The Liu & Buford replication ([below](#the-liu--buford-replication)) |
| `just models-pack <run>`, `just models-publish <tag>`, `just authorship-predict` | Releases and scoring ([releases.md](releases.md), [usage.md](usage.md)) |

- `--smoke` applies the pipeline's smoke config (`configs/authorship/smoke.toml`: 2% of each source's trajectories, 1 epoch of at most 20 steps, `setfit.n = [16]`, 100 bootstrap resamples) to any config, and appends `-smoke` to its name.
- The config path comes first: `just authorship-train --smoke` is refused with a usage line.
- `--set` overrides one value, parsed as TOML: `--set finetune.lr=3e-5`, `--set 'setfit.n=[16,64]'` (quote lists: zsh globs the brackets), `--set encoder.base_model=none`, `--set data.smoke=true` (lowercase). Every value must have the type of the same key in `distilbert.toml` (`liu_buford.toml` for the replication), so `--set data.smoke=False` (a string, not a TOML boolean) is refused.
- `--run <name>` resumes a run dir (a name under `runs/authorship/` or a path). The resolved config must equal the one it was run with (only `name` and `description` may differ), and so must its data hashes, scrubber version and masks; otherwise the run is refused. Start a new run instead. A pulled release (it has `MANIFEST.sha256`) is read-only: `--run` and `authorship-audit` refuse it.

## Configs

`configs/authorship/*.toml`, read with `tomllib` (conventions of the `rogue_eval` lab framework): top-level `name`, `description`, `pipeline` (`authorship` or `liu_buford`) and `seed`, then one table per concern. `extends = "other.toml"` merges another config under this one (tables merge, values replace).

| Config | What |
|---|---|
| `distilbert.toml` | The template for new runs: the release's settings, reading every table found |
| `release-20261114-153013.toml` | `extends = "distilbert.toml"` with the 22 sources run `20261114-153013` read: rebuilds the default release |
| `smoke.toml` | `extends = "distilbert.toml"` with the smoke settings |
| `char_cnn.toml` | `extends = "release-20261114-153013.toml"`: the byte-level CNN ([below](#small-byte-level-networks-char_cnn)) with the probes and TF-IDF, on the release's views |
| `liu_buford.toml`, `liu_buford_smoke.toml` | The Liu & Buford replication |

The tables of `distilbert.toml`; each key is commented there:

| Table | Keys |
|---|---|
| `[data]` | `smoke`, `smoke_frac`, `window`, `max_cmd_chars`, `max_window_chars`, `mask`, `scrub`, `salt`, `max_ai_trajectories`, `eval_only`, `baseline`, `sources` (the tables to read; `"none"`: every one found); `[data.fractions]`, `[data.namespaces]` |
| `[models]` | `kinds` (the model kinds to train, in `rogue_authorship.models.KINDS`), `serve` (the kind `Predictor` and releases use) |
| `[eval]` | `max_fpr` (the alert threshold flags at most this share of dev's human rows) |
| `[tfidf]` | `ngrams`, `hash_features` |
| `[encoder]` | `base_model` (a hub id, or `"none"`: WordPiece tokenizer and DistilBERT pretrained from scratch), `vocab_size`, `max_len` |
| `[pretrain]` | MLM pretraining, only when `base_model = "none"`: `eval_frac`, `epochs`, `batch_size`, `lr`, `mlm_probability`, `warmup` |
| `[finetune]` | `epochs` (the epoch with the best dev AUROC is kept), `batch_size`, `lr`, `warmup` |
| `[train]` | `weight_decay`, `ai_per_human` (fine-tuning keeps every human train row and at most this many AI rows each), `max_steps` |
| `[setfit]` | `n` (windows per class), `batch_size`, `body_lr`, `iterations` |
| `[audit]` | `n_boot`, `k` (session prefix lengths) |

A kind with a table of its own (`[char_cnn]` in `char_cnn.toml`) checks that table in `Model.check_config`, since `distilbert.toml` has no reference for it.

> **The served model name.** `rogue_authorship.MODEL` is `"distilbert_distilbert-base-cased"`, the name of `hf_classifier` on that hub model. Releases record their served models (`SERVE_NAMES`, `SERVE_FILES` in `config.json`) and `Predictor` loads those. A run with another encoder or `serve` kind can be packed and used with `just authorship-predict`; the server's calibration recipe (`src/rogue_server/calibration`) looks up `MODEL`, so serve such a run only once it reads `SERVE_NAMES`. `serve` must name a kind with one model per unit that has files to ship (`hf_classifier`, `char_cnn` or `tfidf`, not `probes` or `setfit`), and `Predictor(serving=True)`, the mode meant for the server, loads only pickle-free kinds (`Model.pickle_free`: `hf_classifier`, `char_cnn`), never joblib or SetFit pickles.

## Stages

`rogue_authorship.pipeline`. A plain run does every stage and skips work whose output exists, so rerunning a run dir resumes it. `evaluate` saves each model's fingerprint (sha256 of its files) in `predictions/fingerprints.json` and re-scores a model whose files changed since. Naming stages (`--stages evaluate,audit`) redoes just those: the views are rebuilt (and must equal the saved ones), CPU models are refit, every model is re-scored and every audit table rewritten. Any stage builds missing views first. Trained transformers are never refit, and a fit resumes from its `_checkpoints/` dir (a finished one restores the same model); to retrain one, delete both `<unit>__<name>/` and `<unit>__<name>_checkpoints/`, then rerun (or `--stages models,evaluate`). `views_used.json` records the views (`views_sha256`) each model was fit and scored on: a model fit on other views than the run's current ones is refused (start a new run), and one scored on other views is re-scored. It also records the views when a fit starts for the state that fit would reuse: the model's `_checkpoints/` dir and, with `base_model = "none"`, `tokenizer/`, `mlm_checkpoints/` and `mlm/`. A fit refuses such a dir started on other views (delete it or start a new run). A run from before that file gets a record the first time a session finds its models or predictions without one (a line is printed): the current views if the session starts with views on disk, otherwise `unknown`, which matches no views, so such models are refused and their predictions and audit tables redone. Before the first fit or score, every model and state path of the requested stages is checked, and so is that dev holds both labels in each unit, so a refusal comes before any work. `authorship-compare` refuses a run whose results were scored on other views than it holds, and each audit section records the views it was made from (`audit/views_sha256.json`) and is redone when they change. Reusing saved views built by other code (`code_sha256`) prints a warning; audit sections that read the raw tables (`masking`, and `session_length` for runs without `sequences.parquet`) first check them against the run's `data_sha256` and refuse changed ones.

| Stage | Code | What |
|---|---|---|
| `views` | `views.py` | Load every built source with `author` human or ai (no `baseline` sources, unrun keystrokes, canaries, program input or key presses); scrub, mask, normalize (`text.clean`, see [model.md § Cleaning](model.md#cleaning)); split linked trajectories (shared group, task, one-command text, SWE instance) by a hash of `salt` into train/dev/test, `eval_only` sources into their own split; build `commands` and `windows` and deduplicate them. Writes `commands.parquet`, `windows.parquet`, `sequences.parquet` (held-out commands in order, for the audit) and `pretrain_corpus.parquet`. |
| `baselines` | `models/probes.py`, `models/tfidf.py` | One-feature probes with no fitting (`length`, `sandbox`, `heredoc`, `comment`, `lines`) and hashed character n-gram TF-IDF + class-balanced logistic regression (`tfidf_<unit>.joblib`) |
| `models` | `models/hf_classifier.py`, `models/setfit.py`, `models/char_cnn.py` | Per unit, `AutoModelForSequenceClassification` on `encoder.base_model` (or a scratch tokenizer and MLM), class-weighted loss, best dev-AUROC epoch (`<unit>__distilbert_<tag>/`); SetFit on windows (`windows__setfit<n>_<tag>/`); the byte-level CNN with the same sample, loss and epoch choice (`<unit>__<char_cnn.name>/`) |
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

One module, one registry entry, one config: subclass `models.base.Model` (`names`, `fit(train, dev, run_dir)`, `load(run_dir)`, `score(texts)` → log-odds of AI, `files()`, and `check_config` for its own table), add `"<kind>": "rogue_authorship.models.<module>:<Class>"` to `models.KINDS`, put the kind in a config's `[models] kinds` with its own `[<kind>]` table, and run it. Its rows appear in `results.csv` (`metrics.report(run_dir)` tabulates them). `finetune_sample` and `class_weights` (`models/training.py`) give a new kind the transformers' training sample and loss weights without importing transformers. A new byte-level architecture needs no new kind: it is a `[char_cnn]` table (below), and a new layer type is one `nets.Layer` subclass in `models/nets.py` and its `LAYERS` entry.

### Small byte-level networks (`char_cnn`)

`models/char_cnn.py` trains, per unit, a network that `models/nets.py` builds from the `[char_cnn]` table, from scratch: no pretrained encoder and no tokenizer (text is its UTF-8 bytes, id = byte + 1, 0 is padding). The table holds the architecture and the training settings, each commented in `char_cnn.toml`:

| Keys | What |
|---|---|
| `embed_dim`, `max_bytes` | Size of each byte's embedding; bytes read per text (text is already cut to `data.max_cmd_chars` or `max_window_chars` characters) |
| `layers` | A list of layer tables applied in order, each `{ type = ..., <options> }`: `conv` (`widths`: odd kernel widths run in parallel and concatenated, `channels` each, `dilation`, `residual`, `norm`: layer norm, `activation`: `relu` or `gelu`, `dropout`), `downsample` (`size`: max over windows, shortening the sequence), `gru` (`hidden`, `bidirectional`, `dropout`), `attention` (`heads`, `ff`, `dropout`; one pre-norm transformer layer, no positions of its own) |
| `pool`, `hidden`, `dropout` | How the sequence becomes one vector (any of `max`, `mean`, `attention`, concatenated); the head's hidden sizes before the 2 logits; the head's dropout |
| `name` | The model's name in `results.csv` and its dir `<unit>__<name>/`: give each variant its own |
| `epochs`, `batch_size`, `lr`, `warmup`, `patience`, `device` | AdamW (weight decay `train.weight_decay`) with a linear warmup over `warmup` of the steps, then linear decay; the epoch with the best dev AUROC is kept and training stops after `patience` epochs without a better one (0: never); `train.max_steps` caps the steps. `device`: `auto` trains on CUDA, else Apple's MPS, else the CPU; scoring runs on CUDA or the CPU |

The sample and loss are the transformers': `finetune_sample` (`train.ai_per_human`) and `class_weights`. Every layer zeroes padded positions, so a text scores the same alone as in a batch (tested for every layer type). A typo in the table (an unknown key or layer option, an even width, `heads` that don't divide the channels) is refused when the config loads. Variants are configs, not code:

```bash
# a wider first layer, a third conv layer, a GRU on top
just authorship-train configs/authorship/char_cnn.toml --set char_cnn.name=cnn_wide \
  --set 'char_cnn.layers=[{type = "conv", widths = [3, 5, 7, 9], channels = 192}, {type = "conv", widths = [3], channels = 384, dilation = 2, residual = true, norm = true}, {type = "gru", hidden = 128}]'
```

or a config with `extends = "char_cnn.toml"` that replaces the keys it changes. A run of `char_cnn.toml` reads the release's 22 tables, so its views are the release's (`views_sha256` `7929ae125b7b1f05`) and its rows compare with the release's DistilBERT; `just authorship-compare` compares two such runs.

## Run dir layout

`runs/authorship/<run>/` (`runs/` is gitignored). `<tag>` is the hub name with `/` → `_`, or `scratch`.

| Path | What | In a release? |
|---|---|---|
| `config.resolved.toml` | The config as run (extends, `--smoke` and `--set` applied) | no |
| `config.json` | Its flat UPPER_CASE keys (as the old training notebook wrote them; releases and `Predictor` read them, as the server does), plus `git` and `code_sha256` (of the session that created the run; resuming keeps them), `SCRUBBER_VERSION`, `sources`, `data_sha256`, `masks`, `SERVE_NAMES`, `SERVE_FILES` | yes |
| `meta.json` | git sha, code and data hashes (the first session's), the views' hash, seed, host, and every session's argv, stages, start and end time, git sha, dirty flag and code hash | no |
| `commands.parquet`, `windows.parquet`, `sequences.parquet`, `pretrain_corpus.parquet` | Training views | no (text from sources we may not redistribute) |
| `results.csv` | One row per (unit, model, subset): metrics and the dev thresholds `t_f1`, `t_fpr` | yes |
| `results_long.csv` | The same in long format: one row per (run, unit, test set, model, metric) | no |
| `predictions/<unit>__<model>.parquet` | Held-out scores: `id, split, source, label, score` | yes |
| `predictions/fingerprints.json` | Each scored model's fingerprint, so a refit model is re-scored | no |
| `views_used.json` | The `views_sha256` each model was fit and scored on, and each reusable training state was started on | no |
| `<unit>__distilbert_<tag>/` | Fine-tuned model and tokenizer | yes, without `training_args.bin` |
| `<unit>__distilbert_<tag>_checkpoints/`, `_log.csv` | Trainer checkpoints and log history | no |
| `tokenizer/`, `mlm/`, `mlm_checkpoints/`, `mlm_log.csv` | Scratch tokenizer and MLM (`base_model = "none"` only) | no |
| `windows__setfit<n>_<tag>/` | SetFit models | no |
| `<unit>__<char_cnn.name>/`, `_log.csv` | The byte-level CNN (`model.safetensors`, `config.json`: its architecture) and its per-epoch log | the model dir when served |
| `tfidf_commands.joblib`, `tfidf_windows.joblib` | Fitted TF-IDF pipelines | yes |
| `audit/`, `plots/` | Shortcut audit tables and plots | no |

Runs trained by the old training notebook (`notebooks/02_authorship.ipynb`, since removed; it trained the default release) have `config.json` but no `config.resolved.toml` or `meta.json`; they still load, pack, audit and resume (`--run` compares their flat keys). If one lacks the TF-IDF joblibs, `just authorship-train <its config> --run <run> --stages baselines` fits them, building the views first if the run dir lacks them (`configs/authorship/release-20261114-153013.toml` matches run 20261114-153013; for other runs `--set` the values that differ from its `config.json`); the next plain resume re-scores them. A pulled release cannot be refit (it is read-only); both pinned releases ship their TF-IDF baselines.

## Seeds and reproducibility

- `seed` seeds Python, NumPy and PyTorch at the start of every stage and right before every transformer fit, and is the `random_state` of the smoke subsample, the AI downsampling of fine-tuning, the logistic regressions, the Trainer, SetFit and the bootstrap.
- The split does not depend on `seed`: it is a hash of `salt` and each linked component's first member, so it is stable across seeds and machines as long as the raw tables are the same.
- `config.json` and `meta.json` record `data_sha256` (every raw table read), `code_sha256` (the sha256 of `views.py` and `text.py`, and the scrubber's version) and `SCRUBBER_VERSION`; two machines build the same views exactly when all three match. `config.json`'s `git` (`git describe --always --dirty`) is the commit that created the run; `meta.json` records every session's.
- The views, probes and TF-IDF reproduce exactly. GPU training (fine-tuning, SetFit, MLM) in bf16 is close but not bit for bit, even on one machine (scores within about 1e-3 in our smoke reruns).

## Rebuilding views for an existing run

Releases don't ship the views. To browse a pulled run's held-out rows (or calibrate it from `commands.parquet` with `just server-calibrate`), rebuild them from your raw tables:

```bash
just data                                    # raw tables for every source in config["sources"]
just authorship-views                        # the default release
just authorship-views authorship-<run>       # or a release tag, or a run dir
just authorship-views --out /tmp/views       # into another dir: a release's MANIFEST.sha256 does not list the views
```

`views.write_views` replays the views stage with the run's `config.json`. It fails with a `just data` hint if a source the run used is missing, checks that the rebuilt held-out `(id, split, label)` rows equal those of every file in `predictions/` (a mismatch lists the differing sources), and writes the views into the run dir, refusing to overwrite a different file. Build the raw tables at the run's commit (`config["git"]`) if the sources have changed since.

## The Liu & Buford replication

The authorship pipeline grew out of a replication of Liu & Buford (2023); see [model.md](model.md#liu--buford-and-our-replication). `rogue_authorship.replication.liu_buford` trains it (`pipeline = "liu_buford"`) into `runs/replication/<run>/`, and `notebooks/01_replicate_liu_buford.ipynb` shows a run's results (the newest, or `LIU_BUFORD_RUN`).

```bash
just liu-buford-train configs/authorship/liu_buford_smoke.toml   # ~1% of trajectories, about 5 minutes
just liu-buford-train configs/authorship/liu_buford.toml         # full run (GPU)
just liu-buford-train configs/authorship/liu_buford.toml --run <name> --set "few_shot.seeds=[0,1,2,3,4,5]"  # add seeds
```

Stages: `data` (keyword labels on 20-command windows, a grouped 90:10 split; `all_windows.parquet`, `windows.parquet`), `pretrain` (a WordPiece tokenizer and DistilBERT MLM from scratch; `tokenizer/`, `mlm/`, `mlm_log.csv`), `few_shot` (logistic regression on frozen embeddings, fine-tuning and SetFit on 16–2048 samples per class, seeds 0–4; `metrics.csv`, `preds/`) and `sanity` (the length-only baseline; `length_metrics.csv`). The data stage never holds the 14.1M train-source commands at once: DuckDB (capped at 2 GB and one thread, `DUCKDB` in `liu_buford.py`) takes the smoke sample and sorts the commands of the trajectories kept, spilling to `<run>/duckdb_tmp/` (about 5 GB of temporary files in the full run), and pandas builds the windows from 100,000 commands at a time. Measured as macOS's peak memory footprint (`/usr/bin/time -l`) on the 24 GB Apple M4 Pro laptop with the default allocator, that stage peaks at 2.1 GB for the smoke config (42 s) and at 6.1 GB for the full one (under 2 minutes, in the split of the finished windows); with `MallocLargeCache=0`, at 1.2 GB and 3.8 GB. On resume the data stage rebuilds and checks the split, and only `few_shot.seeds` and `few_shot.samples_per_class` may change. The `tokenizers` WordPiece trainer is not deterministic across processes, so two runs of one config can differ by a few vocabulary entries. Like the authorship views, the replication reads only sources it may train on: it applies `views.check_restrictions`, drops canary rows, and keeps the restricted benchmarks (`lastraj_v3`, `terminalbench2_trajectories`, `terminalbench_oracles`) in `eval_only`. Its numbers therefore differ from runs of the old notebook 01, which trained on them.

`quickstart.ipynb` (workspace root, not in the repo; setup in `quickstart.md`) is a short version that trains one SetFit classifier end to end into `runs/quickstart/<timestamp>/`.
