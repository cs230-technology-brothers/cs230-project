"""The char_cnn kind and its building blocks (models/nets.py), on CPU with tiny networks and synthetic text."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from test_train import SETS, audits, run  # noqa: E402, F401 (fixtures)
from test_views import data_dir  # noqa: E402, F401 (a fixture)

from rogue_authorship import UNITS, models, release  # noqa: E402
from rogue_authorship import config as cfg  # noqa: E402
from rogue_authorship.models import nets  # noqa: E402
from rogue_authorship.models.char_cnn import CharCNN, logits_of, spec_of  # noqa: E402
from rogue_authorship.predict import Predictor  # noqa: E402

CHAR_CNN = cfg.CONFIGS / "char_cnn.toml"
RELEASE_CONFIG = Path(__file__).parent / "data" / f"{release.DEFAULT_RELEASE}.config.json"
TINY = {"embed_dim": 8, "max_bytes": 64, "pool": ["max", "mean"], "hidden": [8], "dropout": 0.0}
CONV = {"type": "conv", "widths": [3], "channels": 8}
TINY_SETS = [  # a tiny net trained for a few CPU epochs
    "char_cnn.embed_dim=8",
    "char_cnn.max_bytes=64",
    'char_cnn.layers=[{type = "conv", widths = [3, 5], channels = 8}]',
    "char_cnn.hidden=[8]",
    "char_cnn.epochs=4",
    "char_cnn.batch_size=16",
    "char_cnn.lr=0.01",
    "char_cnn.device=cpu",
]
TEXTS = ["ls", "", "cd /tmp && make -j4 && ./run --verbose", "echo héllo ✓", "x" * 200]


def spec(layers, **changes):
    return TINY | {"layers": layers} | changes


def test_encode_reads_utf8_bytes_and_pads():
    ids, mask = nets.encode(["ab", "", "é"], max_bytes=4)
    assert ids.tolist() == [[ord("a") + 1, ord("b") + 1], [0, 0], [0xC3 + 1, 0xA9 + 1]]
    assert mask.tolist() == [[True, True], [False, False], [True, True]]
    assert nets.encode(["abcdef"], max_bytes=3)[0].tolist() == [[98, 99, 100]]
    assert nets.encode([""], max_bytes=3)[0].shape == (1, 1)


@pytest.mark.parametrize(
    "layers",
    [
        [CONV],
        [CONV | {"widths": [3, 5, 7], "dilation": 2, "residual": True, "norm": True, "activation": "gelu"}],
        [CONV, {"type": "downsample", "size": 3}, CONV | {"residual": True}],
        [CONV, {"type": "gru", "hidden": 4}],
        [CONV, {"type": "downsample", "size": 2}, {"type": "lstm", "hidden": 4, "bidirectional": False}],
        [],
    ],
)
@pytest.mark.parametrize("pool", [["max", "mean"], ["attention"]])
def test_padding_does_not_change_a_score(layers, pool):
    """Every layer zeroes padded positions, so a text scores the same alone as in a padded batch."""
    torch.manual_seed(0)
    net = nets.ByteClassifier(spec(layers, pool=pool)).eval()
    together = logits_of(net, TEXTS, torch.device("cpu"), batch_size=len(TEXTS))
    alone = torch.cat([logits_of(net, [text], torch.device("cpu")) for text in TEXTS])
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(together).all()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"layers": [{"widths": [3], "channels": 8}]}, r"layers\[0\] needs a type"),
        ({"layers": [{"type": "attention"}]}, r"layers\[0\] needs a type, one of \['conv'"),
        ({"layers": [CONV | {"widths": [4]}]}, r"layers\[0\] \(conv\): widths must be odd"),
        ({"layers": [CONV | {"kernel": 3}]}, r"layers\[0\] \(conv\): unknown options \['kernel'\]"),
        ({"layers": [{"type": "conv", "widths": [3]}]}, r"layers\[0\] \(conv\): .*channels"),
        ({"layers": [CONV, {"type": "lstm", "hidden": 0}]}, r"layers\[1\] \(lstm\): hidden must be above 0"),
        ({"layers": [CONV, {"type": "downsample", "size": 1}]}, r"size must be at least 2"),
        ({"pool": ["median"]}, r"pool must list some of"),
        ({"dropout": 1.0}, r"dropout must be in"),
        ({"embed_dim": 0}, r"embed_dim and max_bytes must be above 0"),
    ],
)
def test_bad_specs_are_named(change, error):
    with pytest.raises(ValueError, match=error):
        nets.check_spec(spec([CONV]) | change)
    with pytest.raises(ValueError, match="takes exactly"):
        nets.check_spec(spec([CONV]) | {"extra": 1})


def test_char_cnn_config_reads_the_default_release_data():
    config = cfg.load(CHAR_CNN)
    released = json.loads(RELEASE_CONFIG.read_text())
    assert config["data"]["sources"] == released["sources"]  # the tables the release read, so the same views
    flat = cfg.flat(config)
    split = ["SALT", "MAX_AI_TRAJECTORIES", "EVAL_ONLY", "BASELINE", "NAMESPACES", "FRACTIONS", "WINDOW", "MASK"]
    assert {k: flat[k] for k in [*split, "MAX_CMD_CHARS", "MAX_WINDOW_CHARS"]} == {
        k: released[k] for k in [*split, "MAX_CMD_CHARS", "MAX_WINDOW_CHARS"]
    }
    assert spec_of(flat)["layers"][0]["type"] == "conv" and flat["MODELS_SERVE"] == "char_cnn"
    assert nets.check_spec(spec_of(flat)) < 1_000_000


@pytest.mark.parametrize(
    ("assignment", "error"),
    [
        ('char_cnn.layers=[{type = "nope"}]', r"\[char_cnn\] layers\[0\] needs a type"),
        ("char_cnn.pool=[]", r"\[char_cnn\] pool must list"),
        ("char_cnn.epochs=0", r"char_cnn\.epochs must be above 0"),
        ("char_cnn.lr=inf", r"char_cnn\.lr must be above 0 and finite"),
        ("char_cnn.epochs=2.5", r"char_cnn\.epochs must be int"),
        ("char_cnn.warmup=1", r"char_cnn\.warmup must be in \[0, 1\)"),
        ("char_cnn.device=tpu", r"char_cnn\.device must be one of"),
        ('char_cnn.name="a b"', r"char_cnn\.name must be letters"),
        ("char_cnn.depth=3", r"unknown keys char_cnn\.depth"),
    ],
)
def test_bad_char_cnn_settings_are_refused(assignment, error):
    with pytest.raises(cfg.ConfigError, match=error):
        cfg.load(CHAR_CNN, [assignment])


def test_a_config_listing_char_cnn_needs_its_table():
    with pytest.raises(cfg.ConfigError, match=r"has char_cnn, but the config has no \[char_cnn\] table"):
        cfg.load(cfg.CONFIGS / "distilbert.toml", ['models.kinds=["probes", "char_cnn"]'])


def synthetic(n: int, seed: int) -> pd.DataFrame:
    """Separable rows: humans type short commands, the 'agents' chain long ones."""
    rng = np.random.default_rng(seed)
    human = [f"ls -l dir{rng.integers(100)}" for _ in range(n)]
    ai = [f"cd /app && python run_{rng.integers(100)}.py --verbose && echo done" for _ in range(n)]
    return pd.DataFrame({"text": human + ai, "label": [0] * n + [1] * n})


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory) -> Path:
    """A run dir like the default release's (its config.json, with char_cnn served) holding two fitted tiny nets."""
    run_dir = tmp_path_factory.mktemp("char_cnn") / "run"
    run_dir.mkdir()
    flat = cfg.flat(cfg.load(CHAR_CNN, TINY_SETS))
    config = json.loads(RELEASE_CONFIG.read_text()) | {k: v for k, v in flat.items() if k.startswith("CHAR_CNN_")}
    config |= {"MODELS_SERVE": "char_cnn", "MAX_STEPS": -1}
    (run_dir / "config.json").write_text(json.dumps(config))
    rows = []
    for unit, name in CharCNN.names(config):
        CharCNN(config, unit, name).fit(synthetic(40, 0), synthetic(15, 1), run_dir)
        rows.append({"unit": unit, "model": name, "t_fpr": 0.9, "t_f1": 0.5})
    pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)
    return run_dir


def test_fit_saves_a_self_describing_model_that_learns(tiny_run):
    config = json.loads((tiny_run / "config.json").read_text())
    for unit, name in CharCNN.names(config):
        model = CharCNN(config, unit, name)
        saved_files = sorted(p.relative_to(tiny_run).as_posix() for p in model.path(tiny_run).iterdir())
        assert saved_files == sorted(model.files())
        saved = json.loads((model.path(tiny_run) / "config.json").read_text())
        assert saved == {"kind": "char_cnn", **spec_of(config)}
        log = pd.read_csv(tiny_run / f"{unit}__{name}_log.csv")
        assert list(log.columns) == ["epoch", "step", "train_loss", "dev_auroc", "seconds"]
        assert log["dev_auroc"].max() > 0.95
        assert not model.path(tiny_run).with_name(f"{unit}__{name}.partial").exists()
        assert model.fingerprint(tiny_run)


def test_load_scores_log_odds_like_the_net(tiny_run):
    config = json.loads((tiny_run / "config.json").read_text())
    model = CharCNN(config, "commands", "char_cnn", "cpu").load(tiny_run)
    texts = synthetic(5, 2)["text"].tolist()
    logits = logits_of(model.net, texts, torch.device("cpu"))
    np.testing.assert_allclose(model.score(texts, batch_size=3), (logits[:, 1] - logits[:, 0]).numpy(), rtol=1e-6)
    np.testing.assert_allclose(model.held_scores(texts), torch.softmax(logits, dim=1)[:, 1].numpy(), rtol=1e-5)
    assert (model.score(texts)[5:] > model.score(texts)[:5].max()).all()  # the synthetic AI rows score higher
    assert model.score([]).shape == (0,)


def test_predictor_serves_char_cnn(tiny_run):
    served = Predictor(tiny_run, device="cpu", serving=True)
    assert served.kind == "char_cnn" and served.names == {unit: "char_cnn" for unit in UNITS}
    out = served.predict("ls -l dir3\ncd /app && python run_1.py --verbose && echo done\ngit status")
    assert out["unit"].tolist() == ["command"] * 3 + ["window", "session"]
    assert out["P(AI)"].between(0, 1).all()


def test_serving_imports_no_training_packages_or_transformers(tiny_run):
    blocked = ["datasets", "accelerate", "sklearn", "duckdb", "setfit"]
    code = f"""
import sys
for name in {blocked!r}:
    sys.modules[name] = None
from rogue_authorship.predict import Predictor
out = Predictor({str(tiny_run)!r}, device="cpu", serving=True).predict("ls -la\\ngit status")
assert out["P(AI)"].between(0, 1).all(), out
assert "transformers" not in sys.modules, "char_cnn serving imported transformers"
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]


def test_a_run_trains_evaluates_and_serves_char_cnn(run, tmp_path):  # noqa: F811
    config = cfg.load(CHAR_CNN, [*SETS, *TINY_SETS, 'models.kinds=["probes", "char_cnn"]', "models.serve=char_cnn"])
    run_dir = run(config)
    results = pd.read_csv(run_dir / "results.csv")
    assert {(unit, "char_cnn") for unit in UNITS} <= set(zip(results["unit"], results["model"], strict=True))
    flat = json.loads((run_dir / "config.json").read_text())
    assert flat["SERVE_FILES"] == [f for unit in UNITS for f in CharCNN(flat, unit, "char_cnn").files()]
    assert Predictor(run_dir, device="cpu", serving=True).predict("ls")["P(AI)"].notna().all()
    shutil.rmtree(run_dir / "commands__char_cnn")  # a removed model is retrained by the next session
    run(config, name=run_dir.name)
    assert (run_dir / "commands__char_cnn" / "model.safetensors").exists()
    assert models.get("char_cnn") is CharCNN
