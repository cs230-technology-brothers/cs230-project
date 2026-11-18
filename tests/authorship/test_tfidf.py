"""The TF-IDF kind's part-by-part fit against scipy's and sklearn's own, bit for bit."""

import pickle
import random

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer

from rogue_authorship.models import tfidf

CONFIG = {"NGRAMS": [1, 3], "HASH_FEATURES": 64, "SEED": 0}  # few buckets: n-grams collide and repeat
RNG = random.Random(0)
TEXTS = {
    "random": ["".join(RNG.choices("ab -/x\n", k=RNG.randrange(40))) for _ in range(50)],
    "empty rows": ["", "ls", "", "", "cd /tmp", ""],
    "repeated n-grams": ["aaaaaaaaaaaaaaaaaaaa", "a", "aa aa aa aa", "b"],
    "one row": ["ls -la"],
}
CSR = ["data", "indices", "indptr"]


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("rows", [1, 3, 1000])
@pytest.mark.parametrize("case", TEXTS)
def test_fit_idf_is_sklearns(case, rows, monkeypatch):
    """fit_idf(), transform() part by part and stack() give TfidfTransformer's idf_ and matrix for the stacked parts."""
    monkeypatch.setattr(tfidf, "ROWS", rows)
    parts = tfidf.hash_parts(tfidf.hasher(CONFIG), TEXTS[case])
    assert len(parts) == -(-len(TEXTS[case]) // rows)
    whole, stacked = sp.vstack(parts, format="csr"), tfidf.stack(list(parts))
    assert all(same(getattr(stacked, name), getattr(whole, name)) for name in CSR)
    theirs, ours = TfidfTransformer(sublinear_tf=True), TfidfTransformer(sublinear_tf=True)
    expected = theirs.fit_transform(whole)
    tfidf.fit_idf(ours, parts)
    assert same(ours.idf_, theirs.idf_) and pickle.dumps(ours) == pickle.dumps(theirs)
    parts = [ours.transform(part, copy=False) for part in parts]
    matrix = tfidf.stack(parts)
    assert parts == [] and matrix.shape == expected.shape
    assert all(same(getattr(matrix, name), getattr(expected, name)) for name in CSR)


@pytest.mark.parametrize("rows", [2, 7, 1000])
def test_fit_saves_sklearns_model(rows, tmp_path, monkeypatch):
    """Tfidf.fit() writes the file that fitting its sklearn pipeline in one call would."""
    import joblib

    monkeypatch.setattr(tfidf, "ROWS", rows)
    train = pd.DataFrame({"text": TEXTS["random"] + TEXTS["empty rows"] + TEXTS["repeated n-grams"]})
    train["label"] = [i % 3 == 0 for i in range(len(train))]
    tfidf.Tfidf(CONFIG, "commands", "tfidf").fit(train, train.iloc[:0], tmp_path)
    joblib.dump(tfidf.pipeline(CONFIG).fit(train["text"], train["label"]), tmp_path / "sklearn.joblib")
    assert (tmp_path / "tfidf_commands.joblib").read_bytes() == (tmp_path / "sklearn.joblib").read_bytes()
