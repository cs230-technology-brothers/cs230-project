import json
import tomllib

import pytest

from rogue_authorship import config as cfg
from rogue_authorship import models

DISTILBERT = cfg.CONFIGS / "distilbert.toml"


def write(path, text):
    path.write_text(text)
    return path


def test_extends_merges_tables_and_replaces_values(tmp_path):
    write(tmp_path / "base.toml", 'name = "b"\nseed = 0\n[a]\nx = 1\ny = [1, 2]\n[a.t]\np = 1\nq = 2\n')
    child = write(tmp_path / "child.toml", 'extends = "base.toml"\nname = "c"\n[a]\ny = [3]\n[a.t]\nq = 5\n')
    assert cfg.read(child) == {"name": "c", "seed": 0, "a": {"x": 1, "y": [3], "t": {"p": 1, "q": 5}}}


def test_set_parses_toml_values():
    config = {"a": {"x": 1}}
    assert cfg.apply_set(config, "a.x=2")["a"]["x"] == 2
    assert cfg.apply_set(config, "a.lr=1e-5")["a"]["lr"] == 1e-5
    assert cfg.apply_set(config, "a.n=[16, 64]")["a"]["n"] == [16, 64]
    assert cfg.apply_set(config, "a.on=true")["a"]["on"] is True
    assert cfg.apply_set(config, "a.model=bert-base-uncased")["a"]["model"] == "bert-base-uncased"
    assert cfg.apply_set(config, "b.c.d=1")["b"] == {"c": {"d": 1}}
    assert cfg.apply_set(config, "seed=3")["seed"] == 3
    assert config == {"a": {"x": 1}}  # not modified
    with pytest.raises(cfg.ConfigError, match="section.key=value"):
        cfg.apply_set(config, "a.x")


def test_distilbert_matches_the_release_run_config():
    """configs/authorship/distilbert.toml is run 20261114-153013's config (notebook 02's config.json keys)."""
    flat = json.loads(json.dumps(cfg.flat(cfg.load(DISTILBERT))))
    legacy = list(cfg.FLAT.values())
    assert list(flat)[: len(legacy)] == legacy
    assert {k: flat[k] for k in ["SEED", "WINDOW", "MAX_CMD_CHARS", "MAX_WINDOW_CHARS", "MAX_LEN", "MASK"]} == {
        "SEED": 0,
        "WINDOW": 20,
        "MAX_CMD_CHARS": 300,
        "MAX_WINDOW_CHARS": 600,
        "MAX_LEN": 256,
        "MASK": True,
    }
    assert flat["BASE_MODEL"] == "distilbert-base-cased" and flat["MAX_AI_TRAJECTORIES"] == 20000
    assert flat["FRACTIONS"] == {"train": 0.8, "dev": 0.1, "test": 0.1} and flat["NGRAMS"] == [1, 5]
    assert flat["K"] == [*range(1, 21), 30, 50, 100, 200] and flat["SETFIT_N"] == [64]
    assert flat["MODELS_KINDS"] == ["probes", "tfidf", "hf_classifier", "setfit"]


def test_smoke_flag_equals_smoke_config():
    smoke = cfg.load(cfg.SMOKE)
    flagged = cfg.load(DISTILBERT, smoke=True)
    assert cfg.differences(smoke, flagged) == []
    assert smoke["name"] == flagged["name"] == "distilbert-smoke"
    flat = cfg.flat(smoke)
    assert flat["SMOKE"] is True and flat["MAX_STEPS"] == 20 and flat["SETFIT_N"] == [16] and flat["N_BOOT"] == 100
    assert flat["FINETUNE_EPOCHS"] == flat["PRETRAIN_EPOCHS"] == 1


def test_nullable_and_new_sections():
    config = cfg.load(DISTILBERT, ["encoder.base_model=none", "data.max_ai_trajectories=none"])
    flat = cfg.flat(config)
    assert flat["BASE_MODEL"] is None and flat["MAX_AI_TRAJECTORIES"] is None
    assert "base_model" not in cfg.normalized(config)["encoder"]  # TOML has no null
    config = cfg.load(DISTILBERT, ["probes.cutoff=3"])  # a kind's own table becomes SECTION_KEY
    assert cfg.flat(config)["PROBES_CUTOFF"] == 3


@pytest.mark.parametrize(
    ("sets", "error"),
    [
        (["bogus.x=1"], "unknown sections bogus"),
        (["finetune.epoch=3"], "unknown keys finetune.epoch"),
        (['models.kinds=["probes", "cnn"]'], "unknown model kinds cnn"),
        (['models.serve="setfit"', 'models.kinds=["tfidf"]'], "serve"),
        (["seed=1.5"], "seed must be an integer"),
        (['pipeline="other"'], "pipeline must be"),
    ],
)
def test_validation_errors(sets, error):
    with pytest.raises(cfg.ConfigError, match=error):
        cfg.load(DISTILBERT, sets)


def test_missing_key(tmp_path):
    text = DISTILBERT.read_text().replace("max_len = 256", "")
    with pytest.raises(cfg.ConfigError, match="lacks encoder.max_len"):
        cfg.load(write(tmp_path / "x.toml", text))


def test_resolved_toml_round_trips(tmp_path):
    config = cfg.load(cfg.SMOKE)
    cfg.write_resolved(tmp_path, config)
    again = tomllib.loads((tmp_path / "config.resolved.toml").read_text())
    assert again == cfg.normalized(config)
    assert cfg.differences(again, config) == []
    assert cfg.load(tmp_path / "config.resolved.toml", []) == again  # a resolved config is a config


def test_resume_refuses_a_different_config(tmp_path):
    config = cfg.load(cfg.SMOKE)
    cfg.write_resolved(tmp_path, config)
    cfg.check_resume(tmp_path, config)  # same: fine
    cfg.check_resume(tmp_path, cfg.apply_set(config, 'description="other words"'))  # descriptions may change
    with pytest.raises(cfg.ConfigError, match=r"finetune\.lr"):
        cfg.check_resume(tmp_path, cfg.apply_set(config, "finetune.lr=1e-4"))


def test_resume_of_a_notebook_run_compares_flat_keys(tmp_path):
    config = cfg.load(cfg.SMOKE)
    (tmp_path / "config.json").write_text(json.dumps(cfg.flat(config) | {"git": "old", "masks": []}))
    cfg.check_resume(tmp_path, config)
    with pytest.raises(cfg.ConfigError, match="MAX_LEN"):
        cfg.check_resume(tmp_path, cfg.apply_set(config, "encoder.max_len=128"))
    with pytest.raises(cfg.ConfigError, match="masks"):
        cfg.check_computed(tmp_path, {"masks": [["x", None]], "git": "new"})


def test_registry():
    assert set(models.KINDS) == {"probes", "tfidf", "hf_classifier", "setfit"}
    for kind in models.KINDS:
        assert models.get(kind).kind == kind
    with pytest.raises(ValueError, match="unknown model kind"):
        models.get("cnn")
    flat = cfg.flat(cfg.load(DISTILBERT))
    names = [(m.kind, m.unit, m.name) for m in models.instances(flat, flat["MODELS_KINDS"])]
    assert ("tfidf", "commands", "tfidf") in names and ("probes", "windows", "length") in names
    assert ("hf_classifier", "windows", models.get("hf_classifier").names(flat)[1][1]) in names
    assert ("hf_classifier", "commands", "distilbert_distilbert-base-cased") in names
    assert ("setfit", "windows", "setfit64_distilbert-base-cased") in names
    assert len(names) == 2 * 5 + 2 + 2 + 1
