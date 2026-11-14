"""Figures from a run dir's saved tables, shared by the pipeline (audit) and the read-only notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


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
    if path is not None:
        Path(path).parent.mkdir(exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
