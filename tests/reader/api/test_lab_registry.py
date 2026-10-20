"""The Lab's registry: typed DuckDB views over results.csv, runs/*/meta.json and runs/*/predictions.parquet that
answer with empty frames before any file exists and follow the files as experiments are written."""

import pandas as pd
import pytest

from rogue_eval.experiments import META_KEYS, PREDICTIONS, RESULT_COLUMNS, write_experiment, write_metrics_only
from rogue_reader.registry import registry


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUE_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("ROGUE_RESULTS", str(tmp_path / "results"))
    return tmp_path


def predictions(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "schema_version": 1,
            "example_id": [f"s/t{i}/0" for i in range(n)],
            "source": "s",
            "trajectory_id": [f"t{i}" for i in range(n)],
            "step": 0,
            "test_set": "t2-mb",
            "split": "test",
            "fold": [i % 5 for i in range(n)],
            "group_key": [f"g{i % 4}" for i in range(n)],
            "label": [i % 2 for i in range(n)],
            "score": [float(i % 2) + i / 100 for i in range(n)],
            "pair_id": None,
            "pair_role": None,
            "subset": None,
            "in_test_set": True,
        }
    )


META = {"recipe": "t2-mb", "arm": "position", "model": "cpu", "seed": 0, "kind": "probe"}


def test_with_no_files_every_view_is_empty_and_typed_as_rogue_eval_writes(lab):
    found = registry()
    results = found.query("SELECT * FROM results")
    assert results.empty and list(results.columns) == list(RESULT_COLUMNS)
    experiments = found.query("SELECT * FROM experiments")
    assert experiments.empty and list(experiments.columns) == list(META_KEYS)
    rows = found.query("SELECT * FROM predictions")
    assert rows.empty and list(rows.columns) == ["exp_id", *PREDICTIONS, "filename"]
    assert found.query("SELECT sum(value) AS v FROM results")["v"].isna().all()  # typed DOUBLE, not text


def test_a_new_experiment_rebuilds_the_views_and_its_rows_carry_their_id(lab):
    before = registry()
    write_experiment("t2-mb__position__cpu__s0", META, predictions(), {"n_train": 20})
    after = registry()
    assert after is not before and after.has("t2-mb__position__cpu__s0")
    metas = after.query("SELECT exp_id, seed, len(tags) AS tags, kind FROM experiments")
    assert metas.to_dict("records") == [{"exp_id": "t2-mb__position__cpu__s0", "seed": 0, "tags": 0, "kind": "probe"}]
    ids = after.query("SELECT DISTINCT exp_id FROM predictions")["exp_id"].tolist()
    assert ids == ["t2-mb__position__cpu__s0"]
    assert set(after.query("SELECT metric FROM results")["metric"]) >= {"auroc", "tpr@0.01"}
    assert registry() is after  # nothing changed, nothing rebuilt


def test_caches_half_written_folders_and_metrics_only_experiments_are_told_apart(lab):
    write_experiment("t2-mb__position__cpu__s0", META, predictions(), {})
    write_metrics_only(
        "pilot__tfidf_blind__cpu__s0", META | {"recipe": "pilot", "arm": "tfidf_blind"}, {"test_sets": {}}
    )
    (lab / "runs/_compare").mkdir()
    (lab / "runs/_compare/meta.json").write_text("{}")
    (lab / "runs/half").mkdir()
    found = registry()
    assert sorted(found.folders) == ["pilot__tfidf_blind__cpu__s0", "t2-mb__position__cpu__s0"]
    assert found.predictions_file("pilot__tfidf_blind__cpu__s0") is None
    assert (
        found.predictions_file("t2-mb__position__cpu__s0") == lab / "runs/t2-mb__position__cpu__s0/predictions.parquet"
    )
    assert found.predictions_file("_compare") is None and not found.has("half")


def test_a_header_only_results_file_reads_as_empty(lab):
    (lab / "results").mkdir()
    (lab / "results/results.csv").write_text(",".join(map(str, RESULT_COLUMNS)) + "\n")
    results = registry().query("SELECT * FROM results")
    assert results.empty and list(results.columns) == list(RESULT_COLUMNS)
