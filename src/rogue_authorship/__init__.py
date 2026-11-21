"""Human-vs-AI authorship of shell commands (label 0 = human, 1 = AI): cleaning, released runs and inference."""

from pathlib import Path

import pandas as pd

MODEL = "distilbert_distilbert-base-cased"
UNITS = ["commands", "windows"]


def read_thresholds(run_dir: Path) -> dict[tuple[str, str], dict[str, float]]:
    """The dev thresholds of each (unit, model) in a run's results.csv: `alert` (t_fpr) and `balanced` (t_f1)."""
    results = pd.read_csv(Path(run_dir) / "results.csv")
    if not (results.groupby(["unit", "model"])[["t_fpr", "t_f1"]].nunique(dropna=False) == 1).all().all():
        raise ValueError(f"{run_dir}/results.csv has more than one threshold per unit and model")
    first = results.drop_duplicates(["unit", "model"])
    return {
        (unit, model): {"alert": float(alert), "balanced": float(balanced)}
        for unit, model, alert, balanced in zip(
            first["unit"], first["model"], first["t_fpr"], first["t_f1"], strict=True
        )
    }


def verdict(score: float, t: dict[str, float]) -> str:
    """'AI' if P(AI) reaches the alert threshold, 'lean AI' if only the balanced one, else 'human'.

    `t` is one entry of read_thresholds(); either threshold may be the higher one.
    """
    return "AI" if score >= t["alert"] else "lean AI" if score >= t["balanced"] else "human"
