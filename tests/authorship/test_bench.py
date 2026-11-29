"""bench.py: the comparison table of runs' models, on test_train's synthetic runs (CPU kinds only)."""

import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_train import SETS, audits, config, run  # noqa: F401 (fixtures)
from test_views import data_dir  # noqa: F401 (a fixture)

from rogue_authorship import bench


@pytest.fixture
def trained(run, config):  # noqa: F811
    return run(config)


def test_paired_difference_and_interval():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 400)
    a, b = label + rng.normal(0, 0.8, 400), label + rng.normal(0, 1.5, 400)
    component = np.arange(400) // 4
    out = bench.paired(label, a, b, component, n_boot=200)
    assert out["diff"] == pytest.approx(roc_auc_score(label, a) - roc_auc_score(label, b))
    assert out["lo"] < out["diff"] < out["hi"]
    same = bench.paired(label, a, a, component, n_boot=50)
    assert same == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


def test_bench_tables_every_model_with_dev_columns_only(trained):
    table = bench.bench([trained])
    assert set(table["model"]) == {"tfidf", "length", "sandbox", "heredoc", "comment", "lines"}
    assert len(table) == 2 * 6 and set(table["unit"]) == {"commands", "windows"}
    assert "dev_auroc" in table and not any(c.startswith(("test", "eval_only")) for c in table)
    probes, tfidf = table[table["model"] == "length"], table[table["model"] == "tfidf"]
    assert (probes["params"] == 0).all() and tfidf["params"].isna().all() and (tfidf["mb"] > 0).all()
    final = bench.bench([trained], final=True)
    assert {"test_auroc", "eval_only_auroc", "eval_only_tpr", "test_fpr"} <= set(final)
    assert "eval_only_fpr" not in final  # eval_only's humans are test's
    view = pd.read_parquet(trained / "commands.parquet")
    saved = pd.read_parquet(trained / "predictions" / "commands__tfidf.parquet")
    test = saved[saved["split"] == "test"]
    row = final[(final["unit"] == "commands") & (final["model"] == "tfidf")].iloc[0]
    assert row["test_auroc"] == pytest.approx(roc_auc_score(test["label"], test["score"]))
    assert len(view) > len(saved)


def test_length_matched_subsets_are_the_audits_seeded_sample():
    from rogue_authorship.audit import length_matched

    rng = np.random.default_rng(0)
    n = 600
    rows = pd.DataFrame(
        {
            "text": ["x" * int(k) for k in rng.integers(5, 80, n)],
            "label": (rng.random(n) < 0.8).astype(int),
            "split": rng.choice(["dev", "test"], n),
            "matched": False,
        }
    )
    masks = bench.subsets(rows, final=True)
    for split in ["dev", "test"]:
        expected = length_matched(rows[rows["split"] == split], seed=0).index
        assert sorted(rows.index[masks[f"{split}_length_matched"]]) == sorted(expected)
        picked = rows[masks[f"{split}_length_matched"]]
        assert (picked["label"] == 1).sum() <= 5 * (picked["label"] == 0).sum()
    apart = rows.assign(text=np.where(rows["label"] == 1, "y" * 200, "y"))  # no length bucket holds both labels
    assert not bench.subsets(apart, final=False)["dev_length_matched"].any()


def test_ref_gives_paired_differences(trained):
    table = bench.bench([trained], ref=(trained, "tfidf"), n_boot=50)
    tfidf = table[table["model"] == "tfidf"].iloc[0]
    assert tfidf["dev_vs_ref"] == 0 and tfidf["dev_vs_ref_lo"] == 0 and tfidf["dev_vs_ref_hi"] == 0
    length = table[(table["model"] == "length") & (table["unit"] == "commands")].iloc[0]
    assert length["dev_vs_ref"] == pytest.approx(length["dev_auroc"] - tfidf["dev_auroc"])


def test_a_run_without_views_compares_on_the_same_rows(trained, tmp_path):
    """A pulled release ships predictions, not views: its rows are checked against the views of the other runs."""
    release = tmp_path / "release"
    release.mkdir()
    for name in ["config.json", "results.csv", "predictions", "tfidf_commands.joblib", "tfidf_windows.joblib"]:
        (shutil.copytree if name == "predictions" else shutil.copy)(trained / name, release / name)
    table = bench.bench([trained, release])
    ours, theirs = (table[table["run"] == r].drop(columns="run").reset_index(drop=True) for r in ("run", "release"))
    pd.testing.assert_frame_equal(ours, theirs)
    with pytest.raises(ValueError, match="no run has views"):
        bench.bench([release])


def test_runs_scored_on_other_rows_are_refused(trained, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(trained, other)
    path = other / "predictions" / "commands__tfidf.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    with pytest.raises(ValueError, match="other commands__tfidf was scored on other rows"):
        bench.bench([trained, other])


def test_speed_times_models_with_files(trained):
    table = bench.bench([trained], speed=True, only=["tfidf", "length"])
    tfidf, length = (table[table["model"] == m] for m in ("tfidf", "length"))
    assert (tfidf["texts_per_s"] > 0).all() and length["texts_per_s"].isna().all()
    assert (tfidf["speed_vs_fastest"] == 1).all()
