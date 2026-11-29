"""The interface every model kind implements; see models/__init__.py for the registry."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.special import expit

HF_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]  # what a HF model loads


class Model:
    """One trained model of a run: a kind (registry key), the unit it scores and its name in results.csv.

    Kinds keep their files in the run dir under names of their own (the run-dir contract of the releases:
    `tfidf_<unit>.joblib`, `<unit>__<name>/`), so fit() and load() take the run dir, not a per-model dir.
    """

    kind: ClassVar[str]
    probabilistic: ClassVar[bool] = True  # False: score() is a raw feature (probes), and is what gets evaluated
    # True: load() runs no pickle (safetensors, JSON), so a server may load it (Predictor(serving=True))
    pickle_free: ClassVar[bool] = False

    def __init__(self, config: dict, unit: str, name: str, device: str | None = None) -> None:
        self.config, self.unit, self.name, self.device = config, unit, name, device

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        """The (unit, name) pairs this kind trains in a run with `config`."""
        raise NotImplementedError

    @classmethod
    def check_config(cls, config: dict) -> None:
        """ConfigError for a resolved (nested) config this kind cannot train with. config.validate() type-checks only
        the tables of the reference config, so a kind with its own table checks that table here."""

    def path(self, run_dir: Path) -> Path | None:
        """Where the trained model is saved; None if nothing is (no fitting)."""
        return None

    def files(self) -> list[str]:
        """The paths, relative to the run dir, that load() reads: what a release of a run serving this kind ships."""
        return []

    def resume_state(self, run_dir: Path) -> list[Path]:
        """Paths an interrupted or earlier fit leaves that fit() reuses (checkpoints, a pretrained encoder): built from
        the views, so the pipeline refuses them when the views changed since they were started."""
        return []

    def trained(self, run_dir: Path) -> bool:
        path = self.path(run_dir)
        return path is None or path.exists()

    def fingerprint(self, run_dir: Path) -> str | None:
        """sha256 over the saved model's files (names and contents), None if nothing is saved: it changes whenever the
        model is refit, so evaluate() re-scores it."""
        path = self.path(run_dir)
        if path is None or not path.exists():
            return None
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        digest = hashlib.sha256()
        for file in files:
            digest.update(file.relative_to(path.parent).as_posix().encode() + b"\0")
            with open(file, "rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
        return digest.hexdigest()

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame, run_dir: Path) -> None:
        """Train on `train` (dev only for model selection) and save under run_dir."""

    def load(self, run_dir: Path) -> "Model":
        """Load the saved model from run_dir; returns self."""
        return self

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """log P(AI) / P(human) of cleaned texts (a raw feature for non-probabilistic kinds), batch_size at a time."""
        raise NotImplementedError

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        """P(AI) of cleaned texts."""
        return expit(self.score(texts))

    def held_scores(self, texts: Sequence[str]) -> np.ndarray:
        """The score evaluate() saves and thresholds: P(AI), or the raw score of non-probabilistic kinds."""
        return self.proba(texts) if self.probabilistic else self.score(texts)
