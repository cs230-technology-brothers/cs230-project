"""Hashed character n-gram TF-IDF + logistic regression (formerly notebook 02 §7), saved as `tfidf_<unit>.joblib` (a
pickle: loaded only for analysis, never on the serving path)."""

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from rogue_authorship import UNITS
from rogue_authorship.models.base import Model


def hasher(config: dict) -> HashingVectorizer:
    """`char_wb` n-grams (NGRAMS), case kept, HASH_FEATURES buckets; stateless, so the audit reuses it."""
    return HashingVectorizer(
        analyzer="char_wb",
        ngram_range=tuple(config["NGRAMS"]),
        n_features=config["HASH_FEATURES"],
        lowercase=False,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )


def classifier(config: dict) -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config["SEED"])


def pipeline(config: dict) -> Pipeline:
    """hasher -> sublinear TF-IDF -> class-balanced logistic regression."""
    return make_pipeline(hasher(config), TfidfTransformer(sublinear_tf=True), classifier(config))


class Tfidf(Model):
    kind = "tfidf"

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        return [(unit, "tfidf") for unit in UNITS]

    def path(self, run_dir: Path) -> Path:
        return Path(run_dir) / f"tfidf_{self.unit}.joblib"

    def files(self) -> list[str]:
        return [self.path(Path()).name]

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame, run_dir: Path) -> None:
        import joblib

        self.model = pipeline(self.config)
        start = time.perf_counter()
        self.model.fit(train["text"], train["label"])
        joblib.dump(self.model, self.path(run_dir))
        print(f"{self.unit}: TF-IDF fit on {len(train):,} rows in {time.perf_counter() - start:.0f}s")

    def load(self, run_dir: Path) -> "Tfidf":
        import joblib  # unpickles

        self.model = joblib.load(self.path(run_dir))
        return self

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return self.model.decision_function(list(texts))

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.predict_proba(list(texts))[:, 1]
