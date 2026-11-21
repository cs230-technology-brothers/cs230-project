"""The training pipeline end to end on test_views' synthetic raw tables, with the CPU model kinds only."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from test_views import data_dir, write_source  # noqa: F401 (a fixture)

from rogue_authorship import audit, metrics, pipeline, views
from rogue_authorship import config as cfg

SETS = [
    "data.scrub=false",
    "data.sources=none",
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


def test_a_fit_and_the_scores_get_their_units_rows(run, config, monkeypatch):
    """A fit gets its unit's train and dev rows (text, label, split) and the scores are its held-out rows', in the
    view's order and with its index."""
    from rogue_authorship import models

    fits, fit = {}, models.get("tfidf").fit
    monkeypatch.setattr(models.get("tfidf"), "fit", lambda self, *a: fits.update({self.unit: a}) or fit(self, *a))
    run_dir = run(config)
    assert set(fits) == {"commands", "windows"}
    for unit, (train, dev, _) in fits.items():
        view = pd.read_parquet(run_dir / f"{unit}.parquet")
        pd.testing.assert_frame_equal(train, view.loc[view["split"] == "train", ["text", "label", "split"]])
        pd.testing.assert_frame_equal(dev, view.loc[view["split"] == "dev", ["text", "label", "split"]])
        scored = pd.read_parquet(run_dir / "predictions" / f"{unit}__tfidf.parquet")
        held = view.loc[view["split"] != "train", ["id", "split", "source", "label"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(scored.drop(columns="score"), held)


def test_a_session_hashes_the_views_once(run, config, monkeypatch):
    hashed, views_sha256 = [], pipeline.views_sha256
    monkeypatch.setattr(pipeline, "views_sha256", lambda run_dir: hashed.append(run_dir) or views_sha256(run_dir))
    run_dir = run(config)
    run(config, ["evaluate"])
    assert hashed == [run_dir, run_dir]
    assert json.loads((run_dir / "meta.json").read_text())["split_hash"] == views_sha256(run_dir)


def test_a_resume_refuses_models_fit_on_other_views(run, config, capsys):
    run_dir = run(config)
    used = json.loads((run_dir / pipeline.VIEWS_USED).read_text())
    current = pipeline.views_sha256(run_dir)
    assert used["fit"]["commands__tfidf"] == used["scored"]["windows__length"] == current
    commands = pd.read_parquet(run_dir / "commands.parquet")  # as if the views were rebuilt by other code
    commands.loc[commands.index[0], "text"] += " changed"
    commands.to_parquet(run_dir / "commands.parquet", index=False)
    with pytest.raises(ValueError, match="commands__tfidf was fit on other views.*start a new run"):
        run(config)
    with pytest.raises(ValueError, match="fit on other views"):
        run(config, ["evaluate"])
    (run_dir / pipeline.VIEWS_USED).write_text(json.dumps(used | {"fit": {}}))  # fit before records were kept
    with pytest.raises(ValueError, match="commands__tfidf was fit on other views"):  # adopted from its predictions
        run(config)
    assert json.loads((run_dir / pipeline.VIEWS_USED).read_text())["fit"]["commands__tfidf"] == current
    for unit in ["commands", "windows"]:
        (run_dir / f"tfidf_{unit}.joblib").unlink()
    capsys.readouterr()
    run(config)  # a plain resume refits them (explicit --stages re-score anyway)
    out = capsys.readouterr().out
    assert "baselines: commands__tfidf fit" in out
    assert "evaluate: commands__length was scored on other views, re-scoring" in out
    assert json.loads((run_dir / pipeline.VIEWS_USED).read_text())["scored"]["commands__length"] != current


def test_a_session_adopts_records_for_what_it_finds_without_one(run, config, capsys):
    """A run from before views_used.json: its models and predictions are recorded with the views a session finds,
    and a change of the views after that is caught."""
    run_dir = run(config)
    (run_dir / pipeline.VIEWS_USED).unlink()
    capsys.readouterr()
    run(config)
    assert "recorded 2 trained model(s) and 12 saved prediction(s) found without a record" in capsys.readouterr().out
    used = json.loads((run_dir / pipeline.VIEWS_USED).read_text())
    current = pipeline.views_sha256(run_dir)
    assert set(used["fit"]) == {"commands__tfidf", "windows__tfidf"} and set(used["fit"].values()) == {current}
    assert len(used["scored"]) == 12 and set(used["scored"].values()) == {current}
    commands = pd.read_parquet(run_dir / "commands.parquet")
    commands.loc[commands.index[0], "text"] += " changed"
    commands.to_parquet(run_dir / "commands.parquet", index=False)
    with pytest.raises(ValueError, match="commands__tfidf was fit on other views"):
        run(config)


def test_what_a_session_finds_without_views_or_records_is_never_current(run, config, capsys):
    """A run from before views_used.json whose views were moved away: the views the session builds may differ from
    the ones its models, predictions and audit tables were made from, so they are recorded as unknown."""
    run_dir = run(config)
    (run_dir / pipeline.VIEWS_USED).unlink()
    (run_dir / "audit").mkdir()
    (run_dir / "audit" / "bootstrap.csv").write_text("x\n")
    for unit in pipeline.UNITS:
        (run_dir / f"{unit}.parquet").unlink()
    capsys.readouterr()
    with pytest.raises(ValueError, match="commands__tfidf was fit on other views .*unknown"):
        run(config)
    assert "found without a record as made from views that are gone" in capsys.readouterr().out
    used = json.loads((run_dir / pipeline.VIEWS_USED).read_text())
    assert set(used["fit"].values()) == set(used["scored"].values()) == {pipeline.UNKNOWN}
    assert len(used["scored"]) == 12
    assert json.loads((run_dir / "audit" / audit.MADE_FROM).read_text()) == {"bootstrap": pipeline.UNKNOWN}


def test_refusals_come_before_anything_is_refit_or_rescored(run, config):
    """The views of every model the stages keep are checked before the first fit or score."""
    run_dir = run(config)
    used = json.loads((run_dir / pipeline.VIEWS_USED).read_text())
    commands = pd.read_parquet(run_dir / "commands.parquet")
    commands.loc[commands.index[0], "text"] += " changed"
    commands.to_parquet(run_dir / "commands.parquet", index=False)
    # as if commands__tfidf were refit and re-scored on the new views: only windows__tfidf is stale
    now = pipeline.views_sha256(run_dir)
    used["fit"]["commands__tfidf"] = now
    used["scored"] = {k: now for k in used["scored"]}
    (run_dir / pipeline.VIEWS_USED).write_text(json.dumps(used))
    (run_dir / "tfidf_commands.joblib").unlink()
    before = mtimes(run_dir)
    with pytest.raises(ValueError, match="windows__tfidf was fit on other views"):
        run(config)
    with pytest.raises(FileNotFoundError, match="commands__tfidf is not trained"):  # evaluate alone re-scores it
        run(config, ["evaluate"])
    after = mtimes(run_dir)
    assert not (run_dir / "tfidf_commands.joblib").exists()  # not refit
    assert {p for p in before if before[p] != after[p]} <= {
        p for p in before if p.name in ("config.json", "config.resolved.toml", "meta.json")
    }


def test_evaluate_refuses_an_untrained_model_before_scoring(run, config):
    run_dir = run(config)
    (run_dir / "tfidf_windows.joblib").unlink()
    (run_dir / "predictions" / "windows__tfidf.parquet").unlink()
    results = (run_dir / "results.csv").read_bytes()
    with pytest.raises(FileNotFoundError, match="windows__tfidf is not trained"):
        run(config, ["evaluate"])
    assert (run_dir / "results.csv").read_bytes() == results


def test_evaluate_refuses_an_untrained_model_it_would_rescore(run, config):
    """With predictions but no model: --stages evaluate re-scores everything, so it is refused before any score."""
    run_dir = run(config)
    (run_dir / "tfidf_windows.joblib").unlink()
    before = mtimes(run_dir)
    with pytest.raises(FileNotFoundError, match="windows__tfidf is not trained"):
        run(config, ["evaluate"])
    after = mtimes(run_dir)
    assert {p for p in before if before[p] != after[p]} <= {
        p for p in before if p.name in ("config.json", "config.resolved.toml", "meta.json")
    }


def test_dev_without_both_labels_is_refused_before_fitting(run, config, capsys):
    config = cfg.load(
        cfg.CONFIGS / "distilbert.toml", [*SETS, "data.fractions={train = 0.97, dev = 0.01, test = 0.02}"]
    )
    with pytest.raises(ValueError, match="dev needs human and AI rows .*checked before fitting"):
        run(config)
    assert "===== baselines" not in capsys.readouterr().out


def test_a_fit_refuses_state_started_on_other_views(run, config, monkeypatch):
    """Checkpoints of an interrupted fit (and mlm/, tokenizer/) are refused once the views change."""
    from rogue_authorship import models

    def state(self, run_dir):
        return [run_dir / f"{self.unit}__{self.name}_checkpoints"]

    monkeypatch.setattr(models.get("tfidf"), "resume_state", state)
    run_dir = run(config)
    recorded = json.loads((run_dir / pipeline.VIEWS_USED).read_text())["state"]
    assert recorded["commands__tfidf_checkpoints"] == pipeline.views_sha256(run_dir)
    (run_dir / "commands__tfidf_checkpoints").mkdir()  # as if a fit was interrupted
    run(config, ["baselines"])  # same views: reused
    commands = pd.read_parquet(run_dir / "commands.parquet")
    commands.loc[commands.index[0], "text"] += " changed"
    commands.to_parquet(run_dir / "commands.parquet", index=False)
    with pytest.raises(ValueError, match="commands__tfidf_checkpoints/ .* other views.*delete it or start a new run"):
        run(config, ["baselines"])
    (run_dir / "commands__tfidf_checkpoints").rmdir()
    run(config, ["baselines"])  # deleted: refit and recorded with the new views
    recorded = json.loads((run_dir / pipeline.VIEWS_USED).read_text())["state"]
    assert recorded["commands__tfidf_checkpoints"] == pipeline.views_sha256(run_dir)


def test_encoder_state_is_reused_only_without_a_hub_model(tmp_path):
    from rogue_authorship.models.hf_classifier import HFClassifier

    hub = {"BASE_MODEL": "distilbert-base-cased"}
    assert HFClassifier(hub, "commands", "x").resume_state(tmp_path) == [tmp_path / "commands__x_checkpoints"]
    scratch = HFClassifier({"BASE_MODEL": None}, "windows", "x").resume_state(tmp_path)
    assert [p.name for p in scratch] == ["tokenizer", "mlm_checkpoints", "mlm", "windows__x_checkpoints"]


def test_config_names_its_sources(run, config, capsys):
    """data.sources restricts the tables read and is recorded; an EVAL_ONLY source left out is only printed."""
    named = cfg.apply_set(config, 'data.sources=["hum", "bot"]')
    run_dir = run(named, ["views"], name="named")
    assert json.loads((run_dir / "config.json").read_text())["sources"] == ["bot", "hum"]
    assert set(pd.read_parquet(run_dir / "commands.parquet")["source"]) == {"bot", "hum"}
    assert "EVAL_ONLY source(s) not in the run's sources, left out: held" in capsys.readouterr().out
    with pytest.raises(cfg.ConfigError, match="sources"):  # resuming with other sources
        run(cfg.apply_set(config, 'data.sources=["hum", "bot", "held"]'), ["views"], name="named")


def test_a_missing_eval_only_table_is_an_error(run, config, data_dir):  # noqa: F811
    (data_dir / "processed" / "held.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"no usable rows for EVAL_ONLY source\(s\) held \(no raw table\)"):
        run(config, ["views"])


def test_an_eval_only_table_without_usable_rows_is_an_error(run, config, data_dir):  # noqa: F811
    write_source(data_dir / "processed" / "held.parquet", "held", [("x", 0, "ls", "unknown", {})])
    with pytest.raises(FileNotFoundError, match=r"no usable rows for EVAL_ONLY source\(s\) held;"):
        run(config, ["views"])


def test_a_listed_source_without_usable_rows_is_an_error(run, config, data_dir):  # noqa: F811
    write_source(data_dir / "local" / "bot.parquet", "bot", [("x", 0, "ls", "ai", {"entered": False})])
    with pytest.raises(ValueError, match="listed source.s. bot have no usable rows"):
        run(cfg.apply_set(config, 'data.sources=["hum", "bot", "held"]'), ["views"])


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
    with pytest.raises(ValueError, match=r"c's results were scored on other views \(commands__comment, "):
        pipeline.compare(str(a), str(b.parent / "c"))  # views_used.json: the results are not of these views
    (b.parent / "c" / pipeline.VIEWS_USED).unlink()  # a run from before the record
    with pytest.raises(ValueError, match=r"their views \(commands/windows rows and split\) differ"):
        pipeline.compare(str(a), str(b.parent / "c"))


def test_a_run_serves_the_kind_its_config_names(run):
    """Serving is registry-driven: config.json records the served models' names and files, release ships them and
    Predictor scores with them (here TF-IDF, so no torch model is needed)."""
    from rogue_authorship import release
    from rogue_authorship.models.tfidf import Tfidf
    from rogue_authorship.predict import Predictor

    config = cfg.load(cfg.CONFIGS / "distilbert.toml", [*SETS, "models.serve=tfidf"])
    run_dir = run(config, name="served")
    flat = json.loads((run_dir / "config.json").read_text())
    assert flat["SERVE_NAMES"] == {"commands": "tfidf", "windows": "tfidf"}
    assert flat["SERVE_FILES"] == ["tfidf_commands.joblib", "tfidf_windows.joblib"]
    assert release.required(run_dir) == ["config.json", "results.csv", *flat["SERVE_FILES"]]
    assert release.complete(run_dir) and release.served(run_dir) == flat["SERVE_NAMES"]
    files = release.bundle(run_dir)
    assert "tfidf_windows.joblib" in files and not any(
        f.endswith(("commands.parquet", "windows.parquet")) for f in files
    )

    predictor = Predictor(run_dir)
    assert (predictor.kind, predictor.names) == ("tfidf", flat["SERVE_NAMES"])
    texts = ["ls -la", "cd /tmp && ls 2>&1 | head"]
    expected = Tfidf(flat, "commands", "tfidf").load(run_dir).score(texts)
    assert predictor.logodds("commands", texts).tolist() == expected.tolist()
    table = predictor.predict("ls -la\ncd /tmp\ngit status")
    assert list(table["unit"]) == ["command"] * 3 + ["window", "session"]  # WINDOW = 2: no 1-command tail window
    assert set(table["alert"]) <= {"AI", "human"}


def test_runs_without_serve_files_need_the_release_model(tmp_path):
    from rogue_authorship import MODEL, release

    (tmp_path / "config.json").write_text(json.dumps({"WINDOW": 10}))
    assert release.required(tmp_path) == release.REQUIRED
    assert release.served(tmp_path) == {"commands": MODEL, "windows": MODEL}
    assert not release.complete(tmp_path)


def test_evaluate_rescores_a_model_whose_files_changed(run, config, capsys):
    """A refit model is re-scored on resume (predictions/fingerprints.json), an unchanged one is not."""
    import os

    run_dir = run(config)
    prints = json.loads((run_dir / "predictions" / pipeline.FINGERPRINTS).read_text())
    assert prints["commands__length"] is None and len(prints["commands__tfidf"]) == 64
    saved = pd.read_parquet(run_dir / "predictions" / "commands__tfidf.parquet")
    shutil.copy(run_dir / "tfidf_windows.joblib", run_dir / "tfidf_commands.joblib")  # "refit" to another model
    capsys.readouterr()
    run(config)
    out = capsys.readouterr().out
    assert "evaluate: commands__tfidf changed since it was scored, re-scoring" in out
    assert "evaluate: windows__tfidf" not in out and "evaluate: commands__length" not in out
    rescored = pd.read_parquet(run_dir / "predictions" / "commands__tfidf.parquet")
    assert not rescored["score"].equals(saved["score"])
    prints2 = json.loads((run_dir / "predictions" / pipeline.FINGERPRINTS).read_text())
    assert prints2["commands__tfidf"] != prints["commands__tfidf"]
    assert prints2["windows__tfidf"] == prints["windows__tfidf"]

    # runs scored before fingerprints: a model file newer than its predictions is re-scored, others adopted
    (run_dir / "predictions" / pipeline.FINGERPRINTS).unlink()
    prediction = run_dir / "predictions" / "windows__tfidf.parquet"
    os.utime(prediction, ns=(1, 1))
    capsys.readouterr()
    run(config)
    out = capsys.readouterr().out
    assert "windows__tfidf changed since it was scored" in out and "commands__tfidf changed" not in out
    assert json.loads((run_dir / "predictions" / pipeline.FINGERPRINTS).read_text()) == prints2


def test_resume_keeps_provenance_and_records_each_session(run, config, monkeypatch, capsys):
    run_dir = run(config)
    flat = json.loads((run_dir / "config.json").read_text())
    meta = json.loads((run_dir / "meta.json").read_text())
    first_git, first_code = flat["git"], flat["code_sha256"]
    assert meta["code_sha256"] == first_code and meta["sessions"][0]["code_sha256"] == first_code

    monkeypatch.setattr(pipeline, "git", lambda *args: "later-checkout")
    monkeypatch.setattr(views, "code_sha256", lambda: first_code | {"text": "changed"})
    capsys.readouterr()
    run(config)
    assert "WARNING: the saved views were built by other code (text changed since)" in capsys.readouterr().out
    flat = json.loads((run_dir / "config.json").read_text())
    assert flat["git"] == first_git and flat["code_sha256"] == first_code
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["git_sha"] != "later-checkout" and meta["code_sha256"] == first_code
    second = meta["sessions"][1]
    assert second["git_sha"] == "later-checkout" and second["code_sha256"]["text"] == "changed"


def test_pulled_releases_are_read_only(run, config, tmp_path):
    run_dir = run(config)
    (run_dir / pipeline.MANIFEST).write_text("")
    before = mtimes(run_dir)
    with pytest.raises(ValueError, match="pulled release .* cannot train"):
        pipeline.train(cfg.CONFIGS / "distilbert.toml", str(run_dir), ["baselines"], sets=SETS)
    with pytest.raises(ValueError, match="pulled release .* cannot audit"):
        pipeline.run_audit(str(run_dir))
    assert mtimes(run_dir) == before


def test_missing_views_are_built_before_a_stage(run, config, capsys):
    run_dir = run(config)
    for unit in ["commands", "windows"]:
        (run_dir / f"{unit}.parquet").unlink()
        (run_dir / f"tfidf_{unit}.joblib").unlink()
    capsys.readouterr()
    run(config, ["baselines"])
    out = capsys.readouterr().out
    assert "===== views (missing: built first)" in out and "baselines: commands__tfidf fit" in out
    assert (run_dir / "commands.parquet").exists() and (run_dir / "tfidf_windows.joblib").exists()


def test_audit_refuses_changed_raw_tables(run, config, data_dir, capsys):  # noqa: F811
    from rogue_authorship import audit

    run_dir = run(config)
    flat = json.loads((run_dir / "config.json").read_text())
    audit.Audit(run_dir, flat, data_dir).check_raw()  # the tables the run was built from
    changed = flat | {"data_sha256": flat["data_sha256"] | {"hum": "0" * 64}}
    with pytest.raises(ValueError, match="raw tables of hum .* differ"):
        audit.Audit(run_dir, changed, data_dir).check_raw()
    audit.Audit(run_dir, {k: v for k, v in flat.items() if k != "data_sha256"}, data_dir).check_raw()
    assert "records no data_sha256" in capsys.readouterr().out


def test_serving_refuses_pickled_kinds(run):
    from rogue_authorship.predict import Predictor

    run_dir = run(cfg.load(cfg.CONFIGS / "distilbert.toml", [*SETS, "models.serve=tfidf"]), name="served")
    assert Predictor(run_dir).kind == "tfidf"  # analysis may load pickles
    with pytest.raises(ValueError, match="whose files are pickles: a server loads only pickle-free kinds"):
        Predictor(run_dir, serving=True)


def test_dev_thresholds_need_both_labels():
    from rogue_authorship.metrics import dev_thresholds

    assert set(dev_thresholds([0, 1, 1], [0.1, 0.8, 0.9], 0.5)) == {"f1", "fpr"}
    with pytest.raises(ValueError, match="human and AI"):
        dev_thresholds([1, 1], [0.8, 0.9], 0.01)


def bootstrap_per_row(label, score, component, seed, n_boot, t=None):
    """metrics.bootstrap as it was, gathering every row's weight in every draw: the reference."""
    label, score = np.asarray(label), np.asarray(score)
    ai, flagged = label == 1, score >= (t["fpr"] if t else np.inf)
    codes, uniques = pd.factorize(np.asarray(component))
    rank = np.unique(score, return_inverse=True)[1]
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))[codes].astype(float)
        pos, neg = (np.bincount(rank[m], w[m], rank.max() + 1) for m in [ai, ~ai])
        with np.errstate(invalid="ignore", divide="ignore"):
            auroc = pos @ (np.cumsum(neg) - neg / 2) / (pos.sum() * neg.sum())
            draws.append([auroc, w[ai & flagged].sum() / pos.sum(), w[~ai & flagged].sum() / neg.sum()])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    keys = metrics.KEYS if t else metrics.KEYS[:1]
    return {f"{k}_{b}": v for b, vals in [("lo", lo), ("hi", hi)] for k, v in zip(keys, vals, strict=False)}


@pytest.mark.parametrize("components", [1, 3, 40, 400])  # 1 and 3: draws that lose a label
@pytest.mark.parametrize("t", [None, {"f1": 0.5, "fpr": 1.0}])
def test_bootstrap_is_the_per_row_loop(components, t):
    rng = np.random.default_rng(components)
    label = rng.integers(0, 2, 500)
    for score in [rng.normal(size=500) + label, np.round(rng.normal(size=500) + label, 1).astype(np.float32)]:
        component = rng.integers(0, components, 500).astype(str)
        for n_boot in [1, 200]:
            ours = metrics.bootstrap(label, score, component, 7, n_boot, t)
            theirs = bootstrap_per_row(label, score, component, 7, n_boot, t)
            assert list(ours) == list(theirs)
            assert all(np.float64(ours[k]).tobytes() == np.float64(theirs[k]).tobytes() for k in ours)


def test_bootstrap_weights_each_row_by_its_components_draws():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    label, score, component = rng.integers(0, 2, 400), rng.integers(0, 30, 400) / 10, rng.integers(0, 40, 400)
    codes, uniques = pd.factorize(component)
    w = np.bincount(np.random.default_rng(7).integers(0, len(uniques), len(uniques)), minlength=len(uniques))[codes]
    ai, flagged = label == 1, score >= 1.5
    one = metrics.bootstrap(label, score, component, seed=7, n_boot=1, t={"f1": 1.0, "fpr": 1.5})  # one draw: lo = hi
    assert one["auroc_lo"] == one["auroc_hi"] == pytest.approx(roc_auc_score(label, score, sample_weight=w))
    assert one["tpr@fpr_lo"] == pytest.approx(w[ai & flagged].sum() / w[ai].sum())
    assert one["fpr@fpr_lo"] == pytest.approx(w[~ai & flagged].sum() / w[~ai].sum())


def test_evaluate_scores_a_subset_as_the_whole_rows_would(tmp_path):
    """metrics.evaluate concatenates only label and score: the metrics of the whole rows' concatenation."""
    rng = np.random.default_rng(0)
    n = 600
    scored = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "text": pd.array([f"text {i}" for i in range(n)], dtype="str"),
            "label": rng.integers(0, 2, n),
            "split": rng.choice(["dev", "test", "eval_only"], n),
            "source": rng.choice(["a", "b", "c"], n),
            "matched": rng.random(n) < 0.3,
            "matched_set": rng.choice(["stackexchange", None], n),
            "score": rng.normal(size=n),
        }
    )
    scored.loc[scored["source"].eq("c"), "label"] = 1  # a source without humans: scored with test's
    config = {"MAX_FPR": 0.05, "SEED": 0}
    new = metrics.evaluate(tmp_path, "commands", "tfidf", scored, config).set_index("subset")
    dev, test, held = (scored[scored["split"].isin(s)] for s in (["dev"], ["test"], ["test", "eval_only"]))
    t = metrics.dev_thresholds(dev["label"], dev["score"], config["MAX_FPR"])
    subsets = {"test": test, "source:c": held[held["source"] == "c"], "test_matched": held[held["matched"]]}
    for subset, rows in subsets.items():
        against = pd.concat([rows, test[~test["label"].isin(rows["label"])]])  # as evaluate() built it before
        expected = metrics.metrics(against["label"], against["score"], t)
        assert all(np.float64(new.loc[subset, k]).tobytes() == np.float64(v).tobytes() for k, v in expected.items())


def test_evaluate_warns_when_dev_humans_tie_at_the_top(tmp_path, capsys):
    """More than max_fpr of dev's humans at the top score (a float32 softmax of 1.0): t_fpr is inf, with a warning."""
    label = np.array([0] * 98 + [1] * 100)
    score = np.r_[np.linspace(0, 0.5, 96), [1.0, 1.0], np.full(100, 1.0)].astype(np.float32)
    scored = pd.DataFrame(
        {"id": [f"r{i}" for i in range(len(label))], "label": label, "score": score, "split": "dev", "source": "a"}
    ).assign(matched=False, matched_set=None)
    new = metrics.evaluate(tmp_path, "commands", "hf", scored, {"MAX_FPR": 0.01, "SEED": 0})
    assert np.isinf(new["t_fpr"]).all() and (new.loc[new["subset"] == "dev", "tpr@fpr"] == 0).all()
    assert "warning: commands hf: 2.04% of dev's humans share the top score" in capsys.readouterr().out
    metrics.evaluate(
        tmp_path, "commands", "hf", scored.assign(score=np.linspace(0, 1, len(label))), {"MAX_FPR": 0.01, "SEED": 0}
    )
    assert "warning" not in capsys.readouterr().out
