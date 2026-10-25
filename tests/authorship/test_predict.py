from pathlib import Path

import pytest

pytest.importorskip("torch")
RUN = Path(__file__).parents[2] / "runs" / "authorship" / "20261024-131347"
if not RUN.exists():
    pytest.skip(f"{RUN} is not here (just models-pull)", allow_module_level=True)

from rogue_authorship.predict import COLUMNS, Predictor  # noqa: E402


@pytest.fixture(scope="module")
def predictor():
    return Predictor(RUN, device="cpu", tfidf=True)


def test_serving_never_unpickles(monkeypatch):
    """tfidf=False (the default, as the worker uses it) loads the weights from safetensors without any pickle."""
    import pickle

    import joblib
    import torch

    def refuse(*args, **kwargs):
        raise AssertionError("unpickled while loading the models")

    for module, name in [(torch, "load"), (joblib, "load"), (pickle, "load"), (pickle, "loads")]:
        monkeypatch.setattr(module, name, refuse)
    served = Predictor(RUN, device="cpu")
    assert served.tfidf == {}
    out = served.predict("ls -la\ngit status")
    assert "tfidf" not in out.columns and out["P(AI)"].between(0, 1).all()


def test_predict(predictor):
    out = predictor.predict("$ ls -la\ncd /testbed && make\necho MINI_SWE_AGENT_FINAL_OUTPUT\ngit status")
    assert list(out.columns) == COLUMNS
    assert out["unit"].tolist() == ["command"] * 4 + ["window", "session"]
    assert out.loc[1, "seen"] == "cd <SANDBOX> && make"
    assert out.loc[2, "seen"] == "dropped (agent marker)" and out.loc[2, "alert"] == ""
    assert out.loc[4, "pasted"] == "commands 1-3 (kept)"
    assert out["P(AI)"].drop(2).between(0, 1).all() and out["tfidf"].drop(2).between(0, 1).all()
    assert set(out["alert"].drop(2)) <= {"AI", "human"}


def test_predict_one(predictor):
    out = predictor.predict("ls\npwd\n", mode="one")
    assert out["unit"].tolist() == ["command"] and out.loc[0, "seen"] == "ls\npwd"


@pytest.mark.parametrize("text", ["", "  \n\t\n"])
def test_predict_empty(predictor, text):
    for mode in ["auto", "one"]:
        out = predictor.predict(text, mode)
        assert out.empty and list(out.columns) == COLUMNS
