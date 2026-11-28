# Authorship classifier docs

Internal docs for the CS230 human-vs-AI shell command classifier. Given a shell command, or a session of them, the model gives P(AI): the probability that an AI agent wrote it rather than a human. Label 0 is human, 1 is AI.

All paths are relative to the repository root, and every command runs from there.

## Quick start

You need [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and the [GitHub CLI](https://cli.github.com) (`gh`), and your GitHub account needs access to the private repo `cs230-technology-brothers/cs230-project`.

```bash
uv sync --group authorship # the classifier's packages, incl. torch (CUDA 13 wheel on Linux)
gh auth login             # once per machine
just models-pull          # download, verify and unpack the default release into runs/authorship/
just authorship-predict   # paste shell commands, then press Ctrl-D on an empty line
```

You don't need the datasets or a GPU for this. Without a GPU, scoring runs on the CPU.

## Pages

| Page | What it covers |
|---|---|
| [model.md](model.md) | The task, DistilBERT, Liu & Buford and how we adapted it, input units, cleaning, thresholds, data, thresholds of the default release `authorship-20261127-135749`, the model card of the previous default `authorship-20261114-153013`, and limitations |
| [usage.md](usage.md) | `just authorship-predict`, what the output columns mean, how pasted text is split into commands, notebook 02, and the Python API |
| [training.md](training.md) | How to train a run from a TOML config (`just authorship-train`), stages, the run dir layout, seeds, rebuilding views, and the Liu & Buford replication |
| [releases.md](releases.md) | How models are shared through GitHub releases: pulling, publishing, integrity checks and troubleshooting |
| [design/architecture.md](design/architecture.md) | The ROGUE lab prototype: sensor, server and web app, with its ADRs under [design/adr/](design/adr/README.md). Sensor wire format: [design/capture-proto.md](design/capture-proto.md) |

## Where things live

| Path | What |
|---|---|
| `src/rogue_authorship/` | Cleaning (`text.py`), training views (`views.py`), inference (`predict.py`), releases (`release.py`) and the CLI (`__main__.py`) |
| `notebooks/02_test_authorship.ipynb` | A run or release tested: scorecard vs TF-IDF, ROC and scores, per-source weaknesses, interactive scoring and minimal pairs (models only, no data needed) |
| `notebooks/01_replicate_liu_buford.ipynb` | Results of the Liu & Buford (2023) replication, which the authorship model builds on (train with `just liu-buford-train`) |
| `runs/authorship/<run>/` | Run outputs (gitignored) |
| `runs/releases/` | Packed and downloaded release tarballs (gitignored) |
| `tests/authorship/` | Tests for cleaning, splitting, views, releases and prediction (`just test`) |
| `data/SOURCES.md` | Every data source: roles, provenance, license, size, labels and caveats (which sources are eval-only or baselines is the config's `data.eval_only` and `data.baseline`) |
