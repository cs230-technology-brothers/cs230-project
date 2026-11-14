"""Figures from a run dir's saved tables, shared by the pipeline (audit) and the read-only notebooks. Nothing here
trains or scores a model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_curve


def _save(fig, path: Path | None):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def predictions(run_dir: Path, unit: str, model: str) -> pd.DataFrame:
    """A model's saved dev, test and eval-only scores (id, split, source, label, score)."""
    return pd.read_parquet(Path(run_dir) / "predictions" / f"{unit}__{model}.parquet")


def models_of(run_dir: Path, unit: str) -> list[str]:
    """The models with saved predictions for a unit."""
    return sorted(p.stem.split("__", 1)[1] for p in (Path(run_dir) / "predictions").glob(f"{unit}__*.parquet"))


def roc(run_dir: Path, unit: str, models: list[str], split: str = "test", max_fpr: float | None = None, ax=None):
    """ROC curves of models on one split, FPR on a log axis; a dotted line at max_fpr (the operating point)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4))
    drawn = 0
    for model in models:
        rows = predictions(run_dir, unit, model).query("split == @split")
        if rows["label"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(rows["label"], rows["score"])
        ax.plot(np.maximum(fpr, 1e-4), tpr, label=model)
        drawn += 1
    if max_fpr is not None:
        ax.axvline(max_fpr, color="grey", linestyle=":", linewidth=1)
    ax.set(xscale="log", xlim=(1e-4, 1), ylim=(0, 1.01), xlabel="FPR (human flagged)", ylabel="TPR (AI flagged)")
    ax.set_title(f"{unit}: ROC on {split}")
    if drawn:
        ax.legend(fontsize=7, loc="lower right")
    else:
        ax.text(0.5, 0.5, f"{split} lacks a label", ha="center", transform=ax.transAxes)
    return ax.figure


def scores(run_dir: Path, unit: str, model: str, split: str = "test", thresholds: dict | None = None, ax=None):
    """Histogram of a model's scores (log-odds for probabilities) by label on one split, with dashed (fpr) and
    dotted (f1) dev thresholds."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.5))
    rows = predictions(run_dir, unit, model).query("split == @split")
    score, thresholds, xlabel = rows["score"].to_numpy(float), dict(thresholds or {}), "score"
    if score.min() >= 0 and score.max() <= 1:  # a probability: show its log-odds, where the classes spread out
        score, xlabel = logit(np.clip(score, 1e-7, 1 - 1e-7)), "score (log-odds)"
        thresholds = {k: float(logit(np.clip(v, 1e-7, 1 - 1e-7))) for k, v in thresholds.items()}
    bins = np.linspace(score.min(), score.max(), 50)
    for label, name in [(0, "human"), (1, "AI")]:
        values = score[rows["label"].to_numpy() == label]
        if len(values):
            ax.hist(values, bins=bins, alpha=0.5, density=True, label=f"{name} ({len(values):,})")
    for key, value in thresholds.items():
        ax.axvline(value, color="black", linestyle="--" if key == "fpr" else ":", linewidth=1, label=f"t_{key}")
    ax.set(xlabel=xlabel, ylabel="density", title=f"{unit} {model}: {split} scores")
    ax.legend(fontsize=7)
    return ax.figure


def training_logs(run_dir: Path):
    """Training loss and dev AUROC by step from every fine-tuning log (`<unit>__<name>_log.csv`); None if none."""
    logs = sorted(Path(run_dir).glob("*_log.csv"))
    if not logs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for path in logs:
        log = pd.read_csv(path)
        name = path.stem.removesuffix("_log")
        if "loss" in log:
            train = log.dropna(subset=["loss"])
            axes[0].plot(train["step"], train["loss"], label=name)
        if "eval_auroc" in log:
            dev = log.dropna(subset=["eval_auroc"])
            axes[1].plot(dev["step"], dev["eval_auroc"], marker="o", label=name)
    axes[0].set(xlabel="step", ylabel="training loss", title="training loss")
    axes[1].set(xlabel="step", ylabel="dev AUROC", title="dev AUROC after each epoch")
    for ax in axes:
        ax.legend(fontsize=7)
    return fig


def session_length(curve: pd.DataFrame, path: Path | None = None):
    """Audit 10.5: TF-IDF session AUROC (with its interval) and macro F1 by the number of commands seen."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, col in zip(axes, ["auroc", "macro_f1"], strict=True):
        for name, g in curve.groupby("subset"):
            ax.plot(g["k"], g[col], marker=".", label=name)
            if col == "auroc":
                ax.fill_between(g["k"], g["auroc_lo"], g["auroc_hi"], alpha=0.2)
        ax.set(xscale="log", xlabel="first k commands", ylabel=col, title=f"TF-IDF session {col} (mean log-odds)")
    axes[0].legend()
    return _save(fig, path)


# ----- Liu & Buford replication (notebook 01)
F1_COLORS = {"logreg": "tab:blue", "finetune": "tab:orange", "setfit": "tab:green", "length": "tab:gray"}


def histogram(values, xlabel: str, max_line: float | None = None, label: str = "", ax=None):
    """A log-count histogram (window lengths), with an optional dashed limit line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    ax.hist(values, bins=60)
    if max_line is not None:
        ax.axvline(max_line, color="red", linestyle="--", label=label)
        ax.legend()
    ax.set(xlabel=xlabel, ylabel="windows", yscale="log")
    return ax


def mlm_loss(run_dir: Path, ax=None):
    """Train and eval MLM loss over steps (mlm_log.csv); None if the run did not pretrain."""
    path = Path(run_dir) / "mlm_log.csv"
    if not path.exists():
        return None
    log = pd.read_csv(path)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    train, evaluation = log.dropna(subset=["loss"]), log.dropna(subset=["eval_loss"])
    ax.plot(train["step"], train["loss"], label="train")
    ax.plot(evaluation["step"], evaluation["eval_loss"], marker="o", label="eval")
    ax.set(xlabel="step", ylabel="MLM loss")
    ax.legend()
    return ax


def f1_curve(table: pd.DataFrame, paper: dict | None = None, path: Path | None = None):
    """F1 against samples per class: our runs (mean over seeds, band of +- one std; table indexed by (n, method) with
    f1 and f1_std) solid, the paper's ({method: {n: (P, R, F1)}}) dashed in the same colour."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, rows in table.groupby(level="method", sort=False):
        n = rows.index.get_level_values("n")
        color = F1_COLORS.get(str(method))
        ax.plot(n, rows["f1"], marker="o", color=color, label=f"{method} (ours)")
        ax.fill_between(n, rows["f1"] - rows["f1_std"], rows["f1"] + rows["f1_std"], color=color, alpha=0.2)
    ticks = set(table.index.get_level_values("n"))
    for method, by_n in (paper or {}).items():
        f1 = [prf[2] for prf in by_n.values()]
        ax.plot(list(by_n), f1, linestyle="--", marker="x", color=F1_COLORS.get(method), label=f"{method} (paper)")
        ticks |= set(by_n)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(ticks), labels=[str(n) for n in sorted(ticks)])
    ax.set(xlabel="samples per class", ylabel="F1 (abnormal)", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize="small")
    return _save(fig, path)
