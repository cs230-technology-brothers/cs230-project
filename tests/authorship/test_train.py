"""The training pipeline end to end on test_views' synthetic raw tables, with the CPU model kinds only."""

import json
import shutil

import pandas as pd
import pytest
from test_views import data_dir  # noqa: F401 (a fixture)

from rogue_authorship import config as cfg
from rogue_authorship import pipeline, views

SETS = [
    "data.scrub=false",
    "data.window=2",
    "data.max_ai_trajectories=none",
    'data.eval_only=["held"]',
    'data.baseline=["base"]',
    "data.namespaces={}",
    "data.fractions={train = 0.5, dev = 0.25, test = 0.25}",
    'models.kinds=["probes", "tfidf"]',
    "models.serve=none",
    "tfidf.hash_features=1024",
    "tfidf.ngrams=[1, 3]",
]


@pytest.fixture
def config():
    return cfg.load(cfg.CONFIGS / "distilbert.toml", SETS)


@pytest.fixture
def audits(monkeypatch):
    """The `force` argument of every audit stage run (the audit itself is tested on real runs)."""
    calls = []
    monkeypatch.setattr(pipeline.Pipeline, "audit", lambda self, force: calls.append(force))
    return calls


@pytest.fixture
def run(tmp_path, data_dir, monkeypatch, audits):  # noqa: F811
    monkeypatch.setattr(views, "check_restrictions", lambda config: {})

    def run(config, stages=None, name="run"):
        return pipeline.Pipeline(config, tmp_path / "runs" / name, data_dir).run(stages)

    return run


def mtimes(run_dir):
    return {p.relative_to(run_dir): p.stat().st_mtime_ns for p in run_dir.rglob("*") if p.is_file()}


def test_run_writes_the_run_dir_contract(run, config, audits):
    run_dir = run(config)
    flat = json.loads((run_dir / "config.json").read_text())
    assert list(flat)[: len(cfg.FLAT)] == list(cfg.FLAT.values())
    assert flat["SCRUBBER_VERSION"] is None and flat["masks"] and flat["sources"] == ["bot", "held", "hum"]
    assert set(flat["data_sha256"]) == {"bot", "held", "hum"}
    assert (run_dir / "config.resolved.toml").exists()
    for name in ["commands", "windows"]:
        assert (run_dir / f"tfidf_{name}.joblib").exists()
        for model in ["tfidf", "length", "sandbox", "heredoc", "comment", "lines"]:
            assert (run_dir / "predictions" / f"{name}__{model}.parquet").exists()
    results = pd.read_csv(run_dir / "results.csv")
    assert set(results["model"]) == {"tfidf", "length", "sandbox", "heredoc", "comment", "lines"}
    long = pd.read_csv(run_dir / "results_long.csv")
    assert {"exp_id", "recipe", "arm", "test_set", "metric", "value", "split_hash"} <= set(long)
    assert (long["recipe"] == "distilbert").all() and long["split_hash"].nunique() == 1
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["seed"] == 0 and meta["split_hash"] == pipeline.views_sha256(run_dir)
    assert [s["status"] for s in meta["sessions"]] == ["done"]
    assert audits == [False]


def test_rerun_skips_and_stages_redo(run, config, capsys):
    run_dir = run(config)
    before = mtimes(run_dir)
    capsys.readouterr()
    run(config)  # resume: nothing to do
    out = capsys.readouterr().out
    assert "views: saved, skipped" in out and "tfidf trained, skipped" in out and "evaluate: " not in out
    after = mtimes(run_dir)
    changed = {p for p in before if before[p] != after[p]}
    assert changed <= {
        p for p in before if p.name in ("config.json", "config.resolved.toml", "meta.json", "results_long.csv")
    }

    results = pd.read_csv(run_dir / "results.csv")
    run(config, ["baselines", "evaluate"])  # refit the CPU models and re-score: the same numbers
    out = capsys.readouterr().out
    assert "baselines: commands__tfidf fit" in out and "evaluate: windows__length" in out
    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "results.csv"), results)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert [s["stages"] for s in meta["sessions"]] == [pipeline.STAGES, pipeline.STAGES, ["baselines", "evaluate"]]


def test_resume_refuses_a_different_config(run, config):
    run(config)
    with pytest.raises(cfg.ConfigError, match=r"eval\.max_fpr"):
        run(cfg.apply_set(config, "eval.max_fpr=0.05"))
    with pytest.raises(ValueError, match="unknown stages"):
        run(config, ["train"])


def test_compare(run, config, capsys):
    a, b = run(config, name="a"), run(config, name="b")
    both = pipeline.compare(str(a), str(b))
    assert (both.filter(like="_delta").fillna(0) == 0).all().all()
    shutil.copytree(b, b.parent / "c")
    windows = pd.read_parquet(b / "windows.parquet")
    windows.assign(split=windows["split"].iloc[::-1].to_numpy()).to_parquet(b.parent / "c" / "windows.parquet")
    with pytest.raises(ValueError, match="views"):
        pipeline.compare(str(a), str(b.parent / "c"))
