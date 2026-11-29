# Sharing models with GitHub releases

Trained runs are shared as assets of GitHub releases on the private repo `cs230-technology-brothers/cs230-project`. Each run becomes one tarball, pinned by its SHA256 in the code. The code is in `src/rogue_authorship/release.py`, and the CLI is `python -m rogue_authorship {pull,pack,publish}`, wrapped by `just`.

## Why releases

- **Access control we already have.** Release assets of a private repo are visible only to its collaborators, and `gh` authenticates with your GitHub account. Nobody needs a new account (Hugging Face, cloud bucket) or token.
- **Not in git history.** The models are about 530 MB (two 263 MB `model.safetensors`). Committing them, even through LFS, would weigh down every clone and the LFS quota. A release asset is downloaded only by whoever needs it.
- **Pinned and verifiable.** The code pins the SHA256 of each release (`RELEASES`). A download is checked before it is unpacked, so the code and the models it expects stay in sync.

## What's in a bundle

A release `authorship-<run>` has a single asset, `authorship-<run>.tar.gz`, which unpacks to `runs/authorship/<run>/`. `bundle()` is an allow-list:

| Included | Why |
|---|---|
| `config.json` | Cleaning settings (masks, limits, `WINDOW`), `MAX_LEN`, sources, seed, git commit |
| `results.csv` | Metrics and the dev thresholds that `Predictor` reads |
| `predictions/*.parquet` | Held-out scores (`id, split, source, label, score`, no text) for the scorecard in notebook 02. `id` is `source/trajectory_id/step` for every dev, test and eval_only row, including local-only sources such as `dataclaw_claude_code` (`redistribute = false`): the asset holds their session ids, steps, splits and scores. Whether to drop or hash those ids before packing is the data owner's call (a re-pack needs a new tag) |
| `tfidf_commands.joblib`, `tfidf_windows.joblib` | TF-IDF baselines, if the run dir has them (the `baselines` stage saves them; `--stages baselines` fits them for older local runs) |
| `<unit>__distilbert_distilbert-base-cased/{config.json, model.safetensors, tokenizer.json, tokenizer_config.json}` | Both fine-tuned models |

| Excluded | Why |
|---|---|
| `commands.parquet`, `windows.parquet`, `sequences.parquet`, `pretrain_corpus.parquet` | They hold command text from sources we may not redistribute (no license, private sessions, `data/local/` sources). Rebuild them with `just authorship-views` (see [training.md](training.md#rebuilding-views-for-an-existing-run)). |
| `*_checkpoints/`, `training_args.bin` | Not needed for inference. `training_args.bin` is a pickle. |
| `*_log.csv`, `config.resolved.toml`, `meta.json`, `results_long.csv`, `audit/`, `plots/` (and `notebook_*.ipynb` in old runs) | Training records, not needed to use the models |
| `tokenizer/`, `mlm/`, SetFit models | Not used by `Predictor` |

`pack()` fails unless `config.json`, `results.csv` and all four files of both models are present (`REQUIRED`). The tarball is deterministic: members are sorted, with fixed modes, mtime 0, uid/gid 0, no owner names, and gzip mtime 0. Packing the same files twice gives the same SHA256.

## Pulling a release

```bash
gh auth login                                  # once, with an account that can see the private repo
just models-pull                               # the default release (DEFAULT_RELEASE)
just models-pull authorship-20261127-135749    # or a pinned tag (the previous defaults, authorship-20261114-153013 and authorship-20261024-131347, are still pinned)
```

### Experiment releases (`char_cnn`)

The byte-level CNN runs behind `docs/model.md` ([Small byte-level CNN](model.md#small-byte-level-cnn-experimental)) are pinned too, one release per run, so their numbers can be rerun without training. All were trained on the default release's views, so `just authorship-bench` compares them with `authorship-20261127-135749` row for row (`bench` needs one run with views: `just authorship-views authorship-20261127-135749` rebuilds them from the raw tables of `just data` into that run dir, as files its `MANIFEST.sha256` does not list, so `verify_run()` then refuses that dir). None is served by default. [model.md](model.md#slimmer-and-recurrent-variants) has the commands that rebuild its tables.

| Tags (`authorship-<run>`) | Model (`char_cnn.name`) | Config | Seeds |
|---|---|---|---|
| `authorship-char_cnn-20261128-s0`, `-s1`, `-s2` | `char_cnn` (682k parameters) | `configs/authorship/char_cnn.toml` | 0, 1, 2 (s0 also holds TF-IDF) |
| `authorship-cnn_rnn-slim-s0`, `-s1`, `-s2` | `cnn_slim` (370k) | `configs/authorship/cnn_rnn/slim.toml` | 0, 1, 2 |
| `authorship-cnn_rnn-slim_gru-s0`, `-s1`, `-s2` | `slim_gru` (601k) | `configs/authorship/cnn_rnn/slim_gru.toml` | 0, 1, 2 |
| `authorship-cnn_rnn-slim_lstm-s0` | `slim_lstm` (667k) | `configs/authorship/cnn_rnn/slim_lstm.toml` | 0 |
| `authorship-cnn_rnn-base_gru-s0` | `cnn_gru` (1.04M) | `configs/authorship/cnn_rnn/base_gru.toml` | 0 |
| `authorship-cnn_rnn-base_lstm-s0` | `cnn_lstm` (1.18M) | `configs/authorship/cnn_rnn/base_lstm.toml` | 0 |

Each holds the run's `config.json`, `results.csv`, every model's predictions (the CNN and the probes) and the CNN's two `model.safetensors` with their architecture `config.json` (about 30 MB; 55 MB for `char_cnn-20261128-s0`). They were trained before their code was committed, so their `config.json` records `75b8ded-dirty` (the base CNN) or `3c4ad1e-dirty` (the variants); the code is that of commits `efb985d` and `c36b0c0`.

```bash
just models-pull authorship-cnn_rnn-slim-s0
just authorship-predict --run authorship-cnn_rnn-slim-s0   # scores with the slim CNN
```

`ensure_run(tag)` runs this flow:

```mermaid
flowchart TD
    A["ensure_run(tag or path)"] --> B{"An existing path?"}
    B -- yes --> Z["use it as is"]
    B -- no --> C{"Tag pinned in RELEASES?"}
    C -- no --> E1["ValueError"]
    C -- yes --> D{"runs/authorship/RUN/ complete?"}
    D -- yes --> Z2["use it"]
    D -- "exists but incomplete" --> E2["FileExistsError: move it away"]
    D -- missing --> F{"Cached tarball in runs/releases/<br/>with the pinned SHA256?"}
    F -- no --> G["gh release download"]
    F -- yes --> H
    G --> H["verify SHA256"]
    H --> I["extract into a temp dir, write MANIFEST.sha256,<br/>rename to runs/authorship/RUN/"]
    Z2 --> V{"verify=True?"}
    I --> V
    V -- yes --> W["verify_run: every file against MANIFEST.sha256"]
```

- The tarball is cached in `runs/releases/` and the run lands in `runs/authorship/<run>/`. Both are under `runs/`, which is gitignored. `ROGUE_RUNS_DIR` moves that root, for training and replication runs too (for example to the server's models volume).
- `just authorship-predict`, `just authorship-views` and notebook 02 call `ensure_run()` themselves. A plain `just authorship-predict` pulls the default release on first use.
- In Python or a notebook:

  ```python
  from rogue_authorship.release import ensure_run

  run = ensure_run()  # default release
  run = ensure_run("authorship-20261127-135749")  # a pinned tag
  run = ensure_run("runs/authorship/20261127-135749")  # an existing, complete run dir, used as is
  ```

  `ROOT` (where `runs/` goes, unless `ROGUE_RUNS_DIR` is set) is the project directory that holds the package's `src/`, whatever the current directory. A relative run dir is still resolved from the current directory.

## Publishing a new run

Train the run (see [training.md](training.md)) from a config with `encoder.base_model = "distilbert-base-cased"` and `models.serve = "hf_classifier"` (as `configs/authorship/distilbert.toml`) so that its models are named `MODEL`. The `baselines` stage saves the TF-IDF baselines (`tfidf_<unit>.joblib`); for a local run trained before it did, `just authorship-train <its config> --run <run> --stages baselines` fits them (see [training.md](training.md#run-dir-layout)). A pulled release is read-only for training: `--run` and `authorship-audit` refuse a dir with `MANIFEST.sha256`. `just authorship-views` does write the rebuilt views into it; they are not in its manifest, so `verify_run()` then reports them as extra files (`--out <dir>` writes them elsewhere). Then:

1. **Pack.**

   ```bash
   just models-pack runs/authorship/<run>
   ```

   This writes `runs/releases/authorship-<run>.tar.gz`, `authorship-<run>.sha256` and `authorship-<run>.notes.md`. The notes hold metrics, thresholds and contents, and become the release text. The command prints the SHA256 and, if it is not pinned yet, the exact line to add to `RELEASES`.

2. **Test locally.** Extract into a temp dir. The default destination, `runs/authorship/`, already holds the run, and `extract()` refuses to overwrite:

   ```bash
   uv run --group authorship python -c "from rogue_authorship.release import extract; print(extract('runs/releases/authorship-<run>.tar.gz', '/tmp/release-test'))"
   ```

   Then run `notebooks/02_test_authorship.ipynb` with `RUN = "/tmp/release-test/<run>"`, or `just authorship-predict --run /tmp/release-test/<run>`.

3. **Pin.** In `src/rogue_authorship/release.py`, add `"authorship-<run>": {"sha256": "<sha256>", "scrubber_version": "<SCRUBBER_VERSION of the training scrubber>"}` to `RELEASES`. Set `DEFAULT_RELEASE` to the new tag if it should become the default.

   A release the server serves also needs its unwrap table `src/rogue_server/unwrap/<tag>.json` (an empty `rules` list is valid) and a calibration file written by `just server-calibrate <tag>` to `src/rogue_server/calibration/<tag>.json` (needs the local run dir with `commands.parquet`).

4. **Commit and push** the pin. The release is created at the current commit (`--target`), so that commit must be on GitHub.

5. **Publish.**

   ```bash
   just models-publish authorship-<run>
   ```

   This verifies the local asset against the pinned SHA256, then runs `gh release create authorship-<run> <asset> --repo cs230-technology-brothers/cs230-project --title "Authorship models <run>" --notes-file <notes> --target <HEAD>`.

Teammates then pull the new commit and run `just models-pull` (or just `just authorship-predict`).

## Integrity

- **Pinned SHA256.** `ensure_run()` only accepts tags listed in `RELEASES`, and verifies the tarball against the pinned digest before extracting. If a cached tarball has the wrong digest, the release is downloaded again. If the fresh download is also wrong, it raises `ValueError`. `publish()` refuses to upload an asset that doesn't match its pin.
- **Safe extraction.** `extract()` requires exactly one top-level directory that doesn't exist yet, and extracts with tarfile's `"data"` filter (no absolute paths, no `..`, no links that leave the destination) into a temporary directory, then renames it into place. An interrupted extraction never leaves a half-filled run dir.
- **Manifest.** Extraction writes `MANIFEST.sha256` (the SHA256 of every file, read from the verified tarball) into the run dir. `verify_run(run_dir)`, or `ensure_run(tag, verify=True)`, checks the run dir against it and raises `IntegrityError` on a missing manifest, a missing, extra, symlinked or non-regular file, or a SHA256 mismatch. Nothing in this package calls it outside the tests. The server (`src/rogue_server`) loads releases with `verify_run_against_release()`: its `models` service downloads, verifies and extracts the pinned release into a serving dir (`models.prepare`, using `release.pinned`, `download`, `verify` and `extract`; it does not call `ensure_run()`), and the worker checks that dir again before it builds the `Predictor`. It records the release tag (`model_tag` on every command and session score, `release_tag` in every alert's snapshot) and the thresholds (the `model_releases` row, and the policy thresholds in the alert snapshot). For a release unpacked before manifests existed, `just models-manifest <tag>` checks the run dir file for file against the pinned tarball in `runs/releases/` and writes the manifest; a training run dir (with views, checkpoints and logs) is refused, so pull the release into a clean `ROGUE_RUNS_DIR` instead.
- **joblib is pickle.** `tfidf_*.joblib` files are loaded with `joblib.load`, which can run arbitrary code, so `Predictor` loads them only with `tfidf=True` (`just authorship-predict --tfidf` and notebook 02 with `TFIDF = True`; a server must not). Neither checks an already-unpacked release dir against its pin before loading it: only `ensure_run(tag, verify=True)` (its `MANIFEST.sha256`) and `verify_run_against_release()` (the pinned tarball) do. `Predictor(..., serving=True)`, the mode the server uses, refuses TF-IDF and any model kind that is not pickle-free (`Model.pickle_free`; only `hf_classifier` and `char_cnn`, so a TF-IDF `serve` kind can be packed and used with `just authorship-predict` but not served; `serve = "setfit"` is refused when the config is loaded, see [training.md](training.md#configs)). Load them only from pinned releases or runs you trained yourself, so don't point `--run` at a directory from an untrusted source. The DistilBERT weights load from `safetensors` only (`use_safetensors=True`) and the tokenizers are JSON, neither of which runs code; so do the `char_cnn` weights, with their architecture in JSON.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| ``the GitHub CLI `gh` is not installed`` | Install it from <https://cli.github.com>, then run `gh auth login`. |
| `` `gh release download ...` failed ... Is gh logged in with access to the private repo ...? `` | Run `gh auth login` (or `gh auth status` to check the account). Your account must be a collaborator on `cs230-technology-brothers/cs230-project`. |
| `... is neither an existing path nor a pinned release` | A typo in the tag, or your checkout predates the pin. Pull the latest commit, or pass a run dir. |
| `... has SHA256 ..., not the pinned ...: the asset was corrupted or tampered with, or the pin ... is wrong` | A fresh download doesn't match the pin in `RELEASES`. Don't use it: ask whoever published the release whether the asset or the pin is wrong. |
| `... is not a complete run dir, missing: ...` | `--run` (or `ensure_run()`) points at a dir without the model files, `config.json` or `results.csv`. Point it at the run dir itself, or pull the release again. |
| `commit and push the pin in src/rogue_authorship/release.py first` | `publish` refuses while `release.py` has uncommitted changes. Do step 3 first. |
| `push the current commit <sha> first` (or gh's `HTTP 422 ... Release.target_commitish is invalid`) | The release points at your current commit, and GitHub doesn't have it yet. Push your branch (`git push -u origin HEAD`, step 4), then publish again. |
| `... has no MANIFEST.sha256` / `... does not match its release: ...` | `verify_run()` found a run dir without a manifest, or with files that differ from it. Pull the release into a fresh `ROGUE_RUNS_DIR`, or run `just models-manifest <tag>` for an untouched unpacked release. |
| `runs/authorship/<run> exists but is incomplete; move it away` | A run dir is missing model files (for example, it was copied partially). Move or delete it and pull again. |
| `<target> exists; move it away to unpack ...` | `extract()` never overwrites. Extract into another directory (as in step 2 of publishing) or move the existing one. |
| `... is not a complete run, missing: ...` when packing | The run has no `<unit>__distilbert_distilbert-base-cased/` model files. It was probably trained with another `encoder.base_model`. See [training.md](training.md#configs). |
| No GPU | Nothing to do: `Predictor` falls back to the CPU (fp32) on its own. To force the CPU on a GPU machine, run `CUDA_VISIBLE_DEVICES= just authorship-predict` or use `Predictor(run, device="cpu")`. On CPU or a GPU without native bf16 it runs in fp32, so scores differ slightly from the saved bf16 ones (max 0.005 in P(AI) on 2,000 dev/test commands). |
| `pin the SHA256 of <tag> in RELEASES ... first` | Do step 3 before publishing. |
