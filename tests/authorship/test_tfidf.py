"""The TF-IDF kind's word-by-word hashing and part-by-part fit against scipy's and sklearn's own, bit for bit."""

import pickle
import random
import re
import sys
from itertools import batched, product

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import sklearn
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


EVERY = "".join(map(chr, range(sys.maxunicode + 1)))  # every code point, lone surrogates too
SPACES = [c for c in EVERY if c.isspace()]
WORD_RNG = random.Random(1)
PIECES = ["a", "ab", "abc", "abcd", "ls", "-la", "A", "é", "日本語", "\U0001f642", "\U0010ffff", "ab" * 700]
PIECES += ["\u200b", "\u180e", "\ufeff"]  # not whitespace, though they look it
WORDS = [  # whitespace of every kind, alone and in runs, short and long words, repeats, non-BMP characters
    "",
    " ",
    "".join(SPACES),
    "ls -la",
    "ab ab ab ab",
    "a",
    "x" * 20_000,
    "".join(map(chr, range(0x4E00, 0x5E00))),
    *(f"{space}a{space}bc{space * 3}d{space}" for space in SPACES),
    *(
        "".join(WORD_RNG.choice(PIECES) + "".join(WORD_RNG.choices(SPACES, k=WORD_RNG.randrange(4))) for _ in range(n))
        for n in (WORD_RNG.randrange(12) for _ in range(300))
    ),
]
HASHERS = [([1, 5], 2**21), ([1, 3], 64), ([2, 4], 1024), ([5, 5], 2**21), ([3, 5], 1), ([1, 1], 16)]


def same_csr(a, b) -> bool:
    """Same type, shape, sorted and canonical flags, and data, indices and indptr with their dtypes."""
    flags = [(type(m), m.shape, m.has_sorted_indices, m.has_canonical_format) for m in (a, b)]
    return flags[0] == flags[1] and all(same(getattr(a, name), getattr(b, name)) for name in CSR)


def test_str_split_finds_char_wbs_words():
    """hash_batch splits texts on str.isspace(), char_wb on the regex `\\s`: the same code points."""
    assert re.findall(r"\s", EVERY) == SPACES


def test_hasher_counts_each_word_apart():
    """hash_batch holds for raw counts of char_wb n-grams of the text as it is, which hasher() fixes."""
    params = tfidf.hasher(CONFIG).get_params()
    pinned = {"analyzer": "char_wb", "input": "content", "preprocessor": None, "lowercase": False}
    pinned |= {"strip_accents": None, "binary": False, "norm": None, "alternate_sign": False}
    assert {name: params[name] for name in pinned} == pinned


@pytest.mark.parametrize("interface", ["spmatrix", "sparray"])
@pytest.mark.parametrize(("ngrams", "features"), HASHERS)
def test_hash_batch_is_transform(ngrams, features, interface):
    vectorizer = tfidf.hasher({"NGRAMS": ngrams, "HASH_FEATURES": features})
    with sklearn.config_context(sparse_interface=interface):
        for texts in [WORDS, tuple(WORDS[::-1]), ["", *SPACES], ["ls"]]:  # ["", *SPACES]: a batch without a word
            assert same_csr(tfidf.hash_batch(vectorizer, texts), vectorizer.transform(texts))


@pytest.mark.parametrize(("ngrams", "features"), [([1, 5], 2**21), ([2, 4], 7), ([3, 3], 1)])
def test_hash_batch_is_transform_on_every_short_text(ngrams, features):
    """Every text of up to 4 characters over letters, whitespace of 5 kinds, a zero-width and a non-BMP character."""
    alphabet = ["a", "b", " ", "\t", "\x1c", "\xa0", "　", "​", "\U0001f642"]
    texts = ["".join(chars) for n in range(5) for chars in product(alphabet, repeat=n)]
    vectorizer = tfidf.hasher({"NGRAMS": ngrams, "HASH_FEATURES": features})
    for batch in [texts, *batched(texts, 97, strict=False)]:
        assert same_csr(tfidf.hash_batch(vectorizer, batch), vectorizer.transform(batch))


def test_hash_batch_fails_as_transform():
    vectorizer = tfidf.hasher(CONFIG)
    for texts in [(), ("a\ud800b",)]:  # no text; a lone surrogate, which UTF-8 cannot encode
        with pytest.raises(Exception) as theirs:  # noqa: B017 (whatever transform() raises)
            vectorizer.transform(texts)
        with pytest.raises(theirs.type):
            tfidf.hash_batch(vectorizer, texts)


def test_hash_batch_rejects_a_missing_text_as_transform():
    """A missing text fails with transform()'s own error, whose message the audit's session_length test matches."""
    vectorizer = tfidf.hasher(CONFIG)
    for texts in [("ls", None), ("ls", np.nan), (np.nan,), ("ls", 3)]:
        with pytest.raises(Exception) as theirs:  # noqa: B017 (whatever transform() raises)
            vectorizer.transform(texts)
        with pytest.raises(theirs.type, match=re.escape(str(theirs.value))):
            tfidf.hash_batch(vectorizer, texts)  # ty: ignore[invalid-argument-type]
    texts = (b"ls -la", "ls\xa0-la")  # bytes, which transform() decodes
    assert same_csr(tfidf.hash_batch(vectorizer, texts), vectorizer.transform(texts))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("rows", [1, 7, 1000])
def test_hash_parts_and_texts_are_the_batched_transform(rows, monkeypatch):
    """hash_parts and hash_texts against the batched transform() they replace."""
    monkeypatch.setattr(tfidf, "ROWS", rows)
    vectorizer = tfidf.hasher({"NGRAMS": [1, 5], "HASH_FEATURES": 2**21})
    old = [vectorizer.transform(batch).copy() for batch in batched(WORDS, rows, strict=False)]
    parts = tfidf.hash_parts(vectorizer, pd.Series(WORDS))
    assert len(parts) == len(old) and all(map(same_csr, parts, old))
    assert same_csr(tfidf.hash_texts(vectorizer, WORDS), tfidf.stack(old))


@pytest.mark.parametrize("rows", [1, 7, 1000])
def test_fit_and_scores_are_the_pipelines(rows, tmp_path, monkeypatch):
    """On WORDS, Tfidf.fit() writes the one-call pipeline's file, and score() and proba() give its scores."""
    import joblib

    monkeypatch.setattr(tfidf, "ROWS", rows)
    train = pd.DataFrame({"text": WORDS, "label": [i % 3 == 0 for i in range(len(WORDS))]})
    model = tfidf.Tfidf(CONFIG, "commands", "tfidf")
    model.fit(train, train.iloc[:0], tmp_path)
    joblib.dump(tfidf.pipeline(CONFIG).fit(train["text"], train["label"]), tmp_path / "sklearn.joblib")
    assert (tmp_path / "tfidf_commands.joblib").read_bytes() == (tmp_path / "sklearn.joblib").read_bytes()
    batches = list(batched(WORDS, rows, strict=False))
    assert same(model.score(WORDS), np.concatenate([model.model.decision_function(batch) for batch in batches]))
    assert same(model.proba(WORDS), np.concatenate([model.model.predict_proba(batch)[:, 1] for batch in batches]))
