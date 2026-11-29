"""Hashed character n-gram TF-IDF + logistic regression, saved as `tfidf_<unit>.joblib` (a
pickle: loaded only for analysis, never on the serving path)."""

import time
from collections.abc import Iterable, Sequence
from itertools import batched, chain
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from rogue_authorship import UNITS
from rogue_authorship.models.base import Model

ROWS = 50_000  # texts hashed or scored at a time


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


def hash_batch(vectorizer: HashingVectorizer, texts: Sequence[str]) -> sp.csr_array:
    """`vectorizer.transform(texts)`, hashing each distinct word once: `char_wb` pads and slides over each word apart,
    so a text's counts are the sum of its words' (whole numbers, exact in float32). test_tfidf checks it bit for bit."""
    if not all(isinstance(text, str) for text in texts):  # None, NaN, bytes: transform() rejects or decodes them
        return vectorizer.transform(texts)
    columns: dict[str, int] = {}
    words = [[columns.setdefault(word, len(columns)) for word in text.split()] for text in texts]
    if not columns:  # transform() cannot hash an empty list of words
        return vectorizer.transform(texts)
    hashed = vectorizer.transform(list(columns))
    indptr = np.cumsum([0, *map(len, words)])
    index = sp.get_index_dtype(maxval=indptr[-1])  # int32 as transform()'s: csr_array keeps the index dtype it gets
    indices = np.fromiter(chain.from_iterable(words), index, indptr[-1])
    shape = (len(words), len(columns))
    occurrences = type(hashed)((np.ones(len(indices), hashed.dtype), indices, indptr.astype(index)), shape=shape)
    counts = occurrences @ hashed
    counts.sum_duplicates()  # sorts each row's columns, as transform() does
    return counts


def hash_parts(vectorizer: HashingVectorizer, texts: Iterable[str]) -> list[sp.csr_array]:
    """`vectorizer.transform(texts)` as one matrix per ROWS texts (hash_batch)."""
    return [hash_batch(vectorizer, batch) for batch in batched(texts, ROWS, strict=False)]


def stack(parts: list[sp.csr_array]) -> sp.csr_array:
    """`sp.vstack(parts, format="csr")`, emptying `parts` as it copies them: vstack holds every part and the matrix
    at once."""
    rows, nnz = sum(part.shape[0] for part in parts), sum(part.nnz for part in parts)
    kind, columns, dtype = type(parts[0]), parts[0].shape[1], parts[0].dtype
    index = sp.get_index_dtype(tuple(part.indptr for part in parts), maxval=max(nnz, columns))
    data, indices, indptr = np.empty(nnz, dtype), np.empty(nnz, index), np.zeros(rows + 1, index)
    row = start = 0
    while parts:
        part = parts.pop(0)
        data[start : start + part.nnz], indices[start : start + part.nnz] = part.data, part.indices
        indptr[row + 1 : row + part.shape[0] + 1] = part.indptr[1:] + index(start)
        row, start = row + part.shape[0], start + part.nnz
    return kind((data, indices, indptr), shape=(rows, columns))


def hash_texts(vectorizer: HashingVectorizer, texts: Iterable[str]) -> sp.csr_array:
    """`vectorizer.transform(texts)`, built ROWS texts at a time."""
    return stack(hash_parts(vectorizer, texts))


def fit_idf(tfidf: TfidfTransformer, parts: list[sp.csr_array]) -> None:
    """`tfidf.fit(sp.vstack(parts))` without the stacked matrix: fit() counts document frequencies with np.bincount,
    which copies every column index as int64, as much again as the matrix. The smoothed idf is sklearn's formula,
    repeated here; test_fit_idf_is_sklearns compares the two bit for bit."""
    tfidf.fit(parts[0])  # for whatever else a fit sets (n_features_in_); its idf_ is replaced
    rows, df = sum(part.shape[0] for part in parts), np.zeros(parts[0].shape[1], np.int64)
    for part in parts:
        df += np.bincount(part.indices, minlength=len(df))
    tfidf.idf_ = np.log((rows + 1) / (df.astype(tfidf.idf_.dtype) + 1)) + 1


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
        vectorizer, tfidf, clf = (step for _, step in self.model.steps)
        start = time.perf_counter()
        # the steps are fit one by one, on the hashed parts: Pipeline.fit hashes in one call and weights a copy of
        # the counts, three times the matrix. Here the peak is the matrix the classifier is fit on, plus one part.
        parts = hash_parts(vectorizer, train["text"])
        fit_idf(tfidf, parts)
        parts = [tfidf.transform(part, copy=False) for part in parts]  # row by row, so the same as on the whole
        clf.fit(stack(parts), train["label"])
        joblib.dump(self.model, self.path(run_dir))
        print(f"{self.unit}: TF-IDF fit on {len(train):,} rows in {time.perf_counter() - start:.0f}s")

    def load(self, run_dir: Path) -> "Tfidf":
        import joblib  # unpickles

        self.model = joblib.load(self.path(run_dir))
        return self

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        vectorizer, rest = self.model[0], self.model[1:]
        batches = batched(texts, ROWS, strict=False)
        return np.concatenate([rest.decision_function(hash_batch(vectorizer, batch)) for batch in batches])

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        vectorizer, rest = self.model[0], self.model[1:]
        batches = batched(texts, ROWS, strict=False)
        return np.concatenate([rest.predict_proba(hash_batch(vectorizer, batch))[:, 1] for batch in batches])
