import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from rogue_authorship import UNITS, release

pytest.importorskip("torch")

from rogue_authorship import models  # noqa: E402
from rogue_authorship.models.hf_classifier import HFClassifier  # noqa: E402
from rogue_authorship.predict import COLUMNS, MAX_PASTE_CHARS, Predictor  # noqa: E402

RUN = release.RUNS_DIR / release.run_name(release.DEFAULT_RELEASE)
DATA = Path(__file__).parent / "data"
# the default release's config.json as packed: update it with DEFAULT_RELEASE
DEFAULT_CONFIG = DATA / f"{release.DEFAULT_RELEASE}.config.json"
# tiny_run is HFClassifier serving coverage, so it copies the last DistilBERT release's config, not the default's
# (char_cnn's tiny run is in test_char_cnn.py)
HF_RELEASE = "authorship-20261127-135749"
RELEASE_CONFIG = DATA / f"{HF_RELEASE}.config.json"
RELEASE_MODEL_DIRS = ["commands__distilbert_distilbert-base-cased", "windows__distilbert_distilbert-base-cased"]


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory) -> Path:
    """A run dir laid out like HF_RELEASE, with its config.json, but tiny randomly initialised weights.

    CI has no release, so this is the Predictor coverage that runs there: loading the release's config keys, the
    serving kind's names and files, the thresholds and the scrubber version.
    """
    from tokenizers.implementations import BertWordPieceTokenizer
    from tokenizers.processors import BertProcessing
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

    run = tmp_path_factory.mktemp("tiny") / release.run_name(HF_RELEASE)
    run.mkdir()
    shutil.copy(RELEASE_CONFIG, run / "config.json")
    config = json.loads(RELEASE_CONFIG.read_text())
    wordpiece = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    wordpiece.train_from_iterator(iter(["ls -la", "git status", "cd /tmp && make"]), vocab_size=100)  # BERT specials
    vocab = wordpiece.get_vocab()
    wordpiece.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=wordpiece._tokenizer,
        **dict(zip(["pad_token", "unk_token", "cls_token", "sep_token", "mask_token"], special, strict=True)),
        model_max_length=config["MAX_LEN"],
    )
    small = DistilBertConfig(vocab_size=len(vocab), dim=16, n_layers=1, n_heads=2, hidden_dim=32)
    small.num_labels = 2
    assert config.get("MODELS_SERVE", models.SERVING_KIND) == HFClassifier.kind
    cls = HFClassifier
    rows = []
    for unit, name in cls.names(config):
        model = cls(config, unit, name)
        DistilBertForSequenceClassification(small).save_pretrained(model.path(run))
        tokenizer.save_pretrained(model.path(run))
        assert all((run / file).exists() for file in model.files())
        rows.append({"unit": unit, "model": name, "t_fpr": 0.9, "t_f1": 0.5})
    pd.DataFrame(rows).to_csv(run / "results.csv", index=False)
    assert {row["unit"] for row in rows} == set(UNITS)
    assert sorted(cls(config, unit, name).path(run).name for unit, name in cls.names(config)) == RELEASE_MODEL_DIRS
    return run


def test_tiny_run_is_the_default_release():
    """The config fixture must follow DEFAULT_RELEASE (copy the new release's config.json when it changes)."""
    assert DEFAULT_CONFIG.exists(), f"copy {release.DEFAULT_RELEASE}'s config.json to {DEFAULT_CONFIG}"


def test_tiny_run_serves(tiny_run, monkeypatch):
    """Serving loads the release's layout without unpickling, and scores and masks pasted text."""
    import pickle

    import joblib
    import torch

    def refuse(*args, **kwargs):
        raise AssertionError("unpickled while loading the models")

    for module, name in [(torch, "load"), (joblib, "load"), (pickle, "load"), (pickle, "loads")]:
        monkeypatch.setattr(module, name, refuse)
    served = Predictor(tiny_run, device="cpu", serving=True)
    out = served.predict("$ ls -la\ncd /testbed && make\necho MINI_SWE_AGENT_FINAL_OUTPUT\ngit status")
    assert list(out.columns) == [column for column in COLUMNS if column != "tfidf"]
    assert out["unit"].tolist() == ["command"] * 4 + ["window", "session"]
    assert out.loc[1, "seen"] == "cd <SANDBOX> && make"
    assert out.loc[2, "seen"] == "dropped (agent marker)"
    assert out["P(AI)"].drop(2).between(0, 1).all() and set(out["alert"].drop(2)) <= {"AI", "human"}
    assert served.predict("", "one").empty
    with pytest.raises(ValueError, match="1,000,001 characters is over the 1,000,000"):
        served.predict("x" * (MAX_PASTE_CHARS + 1))


TRAINING_ONLY = ["datasets", "accelerate", "sklearn", "duckdb", "setfit"]


def test_serving_needs_no_training_packages(tiny_run):
    """A server image leaves out the training packages: the serving path imports none of them.

    A subprocess puts None in sys.modules for each (so importing it raises ImportError), then loads and scores.
    """
    import subprocess
    import sys

    code = f"""
import sys
for name in {TRAINING_ONLY!r}:
    sys.modules[name] = None
from rogue_authorship.predict import Predictor
served = Predictor({str(tiny_run)!r}, device="cpu", serving=True)
out = served.predict("ls -la\\ngit status\\ncd /tmp && make")
assert out["unit"].tolist() == ["command"] * 3 + ["window", "session"], out
assert out["P(AI)"].between(0, 1).all()
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]


def test_logits_are_the_model_on_each_padded_batch(tiny_run):
    """logits() returns, on the CPU, exactly what the model gives for the tokenizer's own padded batches."""
    import torch

    config = json.loads(RELEASE_CONFIG.read_text())
    unit, name = HFClassifier.names(config)[0]
    model = HFClassifier(config, unit, name, "cpu").load(tiny_run)
    texts = ["ls -la", "", "cd /tmp && make " * 200, "git status", "echo héllo ✓"]
    expected = []
    with torch.inference_mode():
        for i in range(0, len(texts), 2):
            batch = model.tokenizer(
                texts[i : i + 2], truncation=True, max_length=config["MAX_LEN"], padding=True, return_tensors="pt"
            )
            expected.append(model.model(**batch).logits)
    logits = model.logits(texts, batch_size=2)
    assert logits.dtype == torch.float32 and logits.device.type == "cpu"
    assert torch.equal(logits, torch.cat(expected))
    empty = model.logits([])
    assert empty.shape == (0, 2) and empty.dtype == torch.float32 and empty.device.type == "cpu"


def test_tiny_run_refuses_another_scrubber(tiny_run, tmp_path):
    run = tmp_path / tiny_run.name
    shutil.copytree(tiny_run, run)
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps(config | {"SCRUBBER_VERSION": "scrub-000000000000"}))
    with pytest.raises(ValueError, match="trained with scrubber scrub-000000000000"):
        Predictor(run, device="cpu")


@pytest.mark.parametrize(("name", "scrubbed"), [("20261024-131347", True), ("my-run", False)])
def test_pinned_release_without_scrubber_key_scrubs_as_trained(tiny_run, tmp_path, name, scrubbed):
    """The previous release's config.json predates SCRUBBER_VERSION; Predictor takes it from RELEASES."""
    run = tmp_path / name
    shutil.copytree(tiny_run, run)
    config = json.loads((run / "config.json").read_text())
    del config["SCRUBBER_VERSION"]
    (run / "config.json").write_text(json.dumps(config))
    predictor = Predictor(run, device="cpu")
    assert predictor.config.get("SCRUBBER_VERSION") == (
        release.RELEASES[f"authorship-{name}"]["scrubber_version"] if scrubbed else None
    )
    seen = predictor.predict("scp a /Users/bob/x", "one").loc[0, "seen"]
    assert seen == ("scp a /Users/<REDACTED:home_user>/x" if scrubbed else "scp a /Users/bob/x")
    assert Predictor(tiny_run, device="cpu").config["SCRUBBER_VERSION"] == config_version(tiny_run)  # unchanged


def config_version(run: Path) -> str:
    return json.loads((run / "config.json").read_text())["SCRUBBER_VERSION"]


def release_run() -> Path:
    """The default release's run dir; the tests that need it skip where it is not pulled (CI)."""
    if not release.complete(RUN):
        pytest.skip(f"{release.DEFAULT_RELEASE} is not in {RUN} (just models-pull)")
    return RUN


@pytest.fixture(scope="module")
def predictor():
    return Predictor(release_run(), device="cpu", tfidf=True)


def test_the_config_fixture_is_the_pulled_releases():
    """The tests that read DEFAULT_CONFIG (test_char_cnn.py) take it for the default release's config.json."""
    assert json.loads((release_run() / "config.json").read_text()) == json.loads(DEFAULT_CONFIG.read_text())


def test_serving_never_unpickles(monkeypatch):
    """tfidf=False (the default, and what a server should use) loads the weights from safetensors without any pickle."""
    release_run()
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
