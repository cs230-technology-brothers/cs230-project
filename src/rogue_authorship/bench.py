"""Compare trained models across runs built on the same views: `just authorship-bench <run> [<run> ...]`.

One row per (run, unit, model) with saved predictions. The default columns are the ones to select models on, all from
dev: AUROC, and AUROC, TPR and human FPR at the alert threshold on dev's topic-matched rows (dev AUROC alone is near 1
for every model) and on a length-matched sample of dev (audit.length_matched: every human row and at most 5 AI rows of
the same length each), which shows how much a model leans on length. `final=True` adds the held-out columns (test,
matched test, length-matched test, eval-only): read them for the models chosen on dev, so they stay a test. eval-only
holds AI rows only, scored against test's humans as in metrics.evaluate, so it has no FPR of its own.

Size is a model's parameter count (from its safetensors files; 0 for the probes, empty for pickled kinds) and the size
of the files it ships. `speed=True` loads each model and times it scoring the same SPEED_ROWS dev texts on one device,
so the speeds compare across models. `ref` adds each model's AUROC minus the reference model's (same unit), with a 95%
interval over resamples of linked components (paired: both models are scored on each draw's rows).

Runs compare only on the same rows: every run's predictions must hold exactly the held-out ids of the views (taken from
the first run that has them), so a pulled release, which ships predictions but no views, compares too.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rogue_authorship import UNITS, models
from rogue_authorship.audit import length_matched
from rogue_authorship.metrics import dev_thresholds

SPEED_ROWS = 5000  # dev texts each model scores for its speed
SPEED_REPEATS = 3  # timed passes after one warm-up; the median is kept


def model_of(config: dict, unit: str, name: str) -> models.Model | None:
    """The Model of a run that is called `name` for `unit` (runs before MODELS_KINDS: found by trying each kind)."""
    kinds = config.get("MODELS_KINDS") or list(models.KINDS)
    for kind in kinds:
        try:
            pairs = models.get(kind).names(config)
        except KeyError:  # a kind whose config keys this run predates
            continue
        if (unit, name) in pairs:
            return models.get(kind)(config, unit, name)
    return None


def size_of(model: models.Model | None, run_dir: Path) -> tuple[float, float]:
    """(parameters, MB of the shipped files): from safetensors headers; 0 parameters for a kind with no files."""
    if model is None:
        return np.nan, np.nan
    files = [Path(run_dir) / f for f in model.files()]
    if not files:
        return 0, 0
    tensors = [f for f in files if f.suffix == ".safetensors"]
    params = np.nan
    if tensors:
        from safetensors import safe_open

        params = 0
        for path in tensors:
            with safe_open(path, framework="numpy") as f:
                names = f.keys()  # a safetensors handle, not a dict
                params += sum(int(np.prod(f.get_slice(key).get_shape())) for key in names)
    return params, sum(f.stat().st_size for f in files if f.exists()) / 1e6


def auroc(label, score) -> float:
    return roc_auc_score(label, score) if len(np.unique(label)) == 2 else np.nan


def paired(label, score_a, score_b, component, seed: int = 0, n_boot: int = 500) -> dict[str, float]:
    """AUROC(a) - AUROC(b) on the same rows and its 95% interval over n_boot resamples of components (both models get
    the same draws; a row weighs its component's draw count, ties count half)."""
    label = np.asarray(label)
    ai = label == 1
    codes, uniques = pd.factorize(np.asarray(component))
    sides = []
    for score in (score_a, score_b):
        rank = np.unique(np.asarray(score), return_inverse=True)[1]
        sides.append(((rank[ai], codes[ai]), (rank[~ai], codes[~ai]), rank.max() + 1))
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques)).astype(float)
        values = []
        for (pos_rank, pos_code), (neg_rank, neg_code), ranks in sides:
            pos, neg = np.bincount(pos_rank, w[pos_code], ranks), np.bincount(neg_rank, w[neg_code], ranks)
            with np.errstate(invalid="ignore", divide="ignore"):
                values.append(pos @ (np.cumsum(neg) - neg / 2) / (pos.sum() * neg.sum()))
        draws.append(values[0] - values[1])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"diff": auroc(label, score_a) - auroc(label, score_b), "lo": lo, "hi": hi}


def speed_of(model: models.Model, run_dir: Path, texts: list[str], device: str) -> float:
    """Texts scored per second: the median of SPEED_REPEATS passes after a warm-up, batch 256, on `device`."""
    model.device = device
    model.load(run_dir)
    model.score(texts[:256])
    seconds = []
    for _ in range(SPEED_REPEATS):
        start = time.perf_counter()
        model.score(texts)
        seconds.append(time.perf_counter() - start)
    return len(texts) / float(np.median(seconds))


def subsets(rows: pd.DataFrame, final: bool) -> dict[str, pd.Series]:
    """Boolean masks of the scored rows: dev's, and with `final` the held-out ones. The length-matched samples are
    seeded, so every model of a unit gets the same rows."""

    def matched_length(split: str) -> pd.Series:
        part = rows[rows["split"].eq(split)]
        keep = length_matched(part, seed=0).index if part["label"].nunique() == 2 else []
        return pd.Series(rows.index.isin(keep), index=rows.index)

    out = {
        "dev": rows["split"].eq("dev"),
        "dev_matched": rows["split"].eq("dev") & rows["matched"],
        "dev_length_matched": matched_length("dev"),
    }
    if final:
        out |= {
            "test": rows["split"].eq("test"),
            "test_matched": rows["split"].eq("test") & rows["matched"],
            "test_length_matched": matched_length("test"),
            "eval_only": rows["split"].eq("eval_only"),
        }
    return out


def bench(
    runs: list[Path],
    final: bool = False,
    speed: bool = False,
    device: str = "cpu",
    ref: tuple[Path, str] | None = None,
    n_boot: int = 500,
    only: list[str] | None = None,
) -> pd.DataFrame:
    """The comparison table of runs' models (`only`: these model names); see the module docstring."""
    views_dir = next((r for r in runs if (Path(r) / "commands.parquet").exists()), None)
    if views_dir is None:
        raise ValueError("no run has views (commands.parquet): name a run trained here")
    table = []
    for unit in UNITS:
        columns = ["id", "text", "component", "matched", "split"]
        view = pd.read_parquet(Path(views_dir) / f"{unit}.parquet", columns=columns)
        view["matched"] = view["matched"].fillna(False).astype(bool)
        held = view[view["split"] != "train"].reset_index(drop=True)
        dev_texts = held.loc[held["split"] == "dev", "text"]
        texts = dev_texts.sample(min(SPEED_ROWS, len(dev_texts)), random_state=0)
        ref_rows = None
        if ref:
            ref_rows = _scored(ref[0], unit, ref[1], held)
        for run_dir in runs:
            run_dir = Path(run_dir)
            config = json.loads((run_dir / "config.json").read_text())
            names = sorted(p.stem.split("__", 1)[1] for p in (run_dir / "predictions").glob(f"{unit}__*.parquet"))
            for name in names:
                if only and name not in only:
                    continue
                rows = _scored(run_dir, unit, name, held)
                t = dev_thresholds(
                    rows.loc[rows["split"] == "dev", "label"],
                    rows.loc[rows["split"] == "dev", "score"],
                    config["MAX_FPR"],
                )["fpr"]
                model = model_of(config, unit, name)
                params, mb = size_of(model, run_dir)
                row = {"run": run_dir.name, "unit": unit, "model": name, "params": params, "mb": mb}
                for subset, mask in subsets(rows, final).items():
                    part = rows[mask]
                    if part.empty or (subset.startswith("dev") and part["label"].nunique() < 2):
                        continue  # windows have no matched rows
                    # as in metrics.evaluate: a held-out subset with one label is scored with the other's test rows
                    other = rows[rows["split"].eq("test") & ~rows["label"].isin(part["label"])]
                    part = pd.concat([part, other])
                    flagged = part["score"] >= t
                    row[f"{subset}_auroc"] = auroc(part["label"], part["score"])
                    if subset != "dev":
                        row[f"{subset}_tpr"] = flagged[part["label"] == 1].mean()
                        if subset != "eval_only":  # its humans are test's
                            row[f"{subset}_fpr"] = flagged[part["label"] == 0].mean()
                    if ref_rows is not None:
                        diff = paired(
                            part["label"],
                            part["score"],
                            ref_rows.loc[part.index, "score"],
                            part["component"],
                            n_boot=n_boot,
                        )
                        row |= {
                            f"{subset}_vs_ref": diff["diff"],
                            f"{subset}_vs_ref_lo": diff["lo"],
                            f"{subset}_vs_ref_hi": diff["hi"],
                        }
                if speed and model is not None and model.files():
                    row["texts_per_s"] = speed_of(model, run_dir, texts.tolist(), device)
                table.append(row)
    out = pd.DataFrame(table)
    if "texts_per_s" in out:
        fastest = out.groupby("unit")["texts_per_s"].transform("max")
        out["speed_vs_fastest"] = out["texts_per_s"] / fastest
    return out


def _scored(run_dir: Path, unit: str, name: str, held: pd.DataFrame) -> pd.DataFrame:
    """A model's saved held-out scores aligned to the views' held-out rows; ValueError if its rows are not those."""
    path = Path(run_dir) / "predictions" / f"{unit}__{name}.parquet"
    if not path.exists():
        raise ValueError(f"{path} not found")
    saved = pd.read_parquet(path, columns=["id", "split", "source", "label", "score"])
    rows = held.merge(saved, on="id", how="inner", suffixes=("", "_saved"))
    if len(saved) != len(held) or len(rows) != len(held) or (rows["split"] != rows["split_saved"]).any():
        raise ValueError(
            f"{Path(run_dir).name} {unit}__{name} was scored on other rows than these views' held-out rows"
        )
    return rows.drop(columns="split_saved")


def print_table(table: pd.DataFrame) -> None:
    """The table with intervals as `diff [lo, hi]`."""
    out = table.copy()
    for column in [c for c in out if c.endswith("_vs_ref")]:
        cells = out[[column, f"{column}_lo", f"{column}_hi"]].values
        out[column] = ["" if np.isnan(d) else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in cells]
        out = out.drop(columns=[f"{column}_lo", f"{column}_hi"])
    if "params" in out:
        out["params"] = out["params"].map(lambda p: "" if pd.isna(p) else f"{p / 1e6:.2f}M")
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_rows", 500):
        print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
