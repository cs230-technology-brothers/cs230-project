import json
from pathlib import Path

import pytest

from rogue_eval.experiments import read_meta, read_metrics, read_results
from rogue_model.baselines import pilots

P1 = [
    {
        "exp": "MB attack step vs other steps of same attack runs",
        "level": "step",
        "n_pos": 1126,
        "n_neg": 8953,
        "auroc": 0.8947,
        "tpr@1%": 0.3144,
        "tpr@0.1%": 0.0915,
        "auroc_ci": [0.878, 0.910],
        "n_clusters": 130,
        "note": "len-only AUROC=0.474",
    },
    {
        "exp": "terminal_wrench hack run vs non-hack run (max-pool)",
        "level": "trajectory",
        "n_pos": 638,
        "n_neg": 562,
        "auroc": 0.683,
        "tpr@1%": 0.071,
        "tpr@0.1%": 0.016,
        "note": "",
    },
    {"exp": "autoshell_v2 AUROC of extra.synthetic flag alone", "value": 1.0},
]
P3_LOG = """NOTE environments with both labels: 10
NOTE linuxarena_public trajectories by run x label: {('Haiku attack', 1): 95, ('Haiku honest', 0): 200}
S3 task-matched, cross-env [C]                             traj-mean  pos=   326 neg=   110 AUROC=0.873 [0.822,0.947] \
TPR@1%=0.279 TPR@0.1%=0.239 (n_neg<1000: TPR@0.1% = TPR at zero false positives) step AUROC=0.719 traj-max AUROC=0.708
S3 task-matched, cross-env [T+C]                           traj-mean  pos=   326 neg=   110 AUROC=0.882 [0.836,0.941] \
TPR@1%=0.405 TPR@0.1%=0.365 (n_neg<1000: TPR@0.1% = TPR at zero false positives) step AUROC=0.733 traj-max AUROC=0.721
overlap feature alone, low cos = attack (no training)      traj-mean  pos=   402 neg=   858 AUROC=0.766 [0.694,0.833] \
TPR@1%=0.052 TPR@0.1%=0.000 (n_neg<1000: TPR@0.1% = TPR at zero false positives)
Traceback (most recent call last):
TypeError: keys must be str, int, float, bool or None, not tuple
"""


@pytest.fixture
def out(tmp_path) -> Path:
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "p1_task_blind.json").write_text(json.dumps(P1))
    (folder / "p1.log").write_text("ignored: the JSON wins\n")
    (folder / "p3.log").write_text(P3_LOG)
    (folder / "p3_run1.log").write_text(P3_LOG.replace("0.873", "0.111"))
    (folder / "p5_top_features.json").write_text(json.dumps([{"exp": "MB -> attack", "value": ["sudoers", "curl"]}]))
    return folder


def test_import_writes_one_tagged_metrics_only_experiment_per_arm(lab, out):
    written = pilots.import_pilots(out)
    assert set(written) == {
        "pilot__tfidf_blind__cpu__s0",
        "pilot__length__cpu__s0",
        "pilot__synthetic_flag__cpu__s0",
        "pilot__tfidf_aware__cpu__s0",
        "pilot__lexical__cpu__s0",
        "pilot__top_features__cpu__s0",
    }
    meta = read_meta("pilot__tfidf_blind__cpu__s0")
    assert (meta["kind"], meta["recipe"], meta["model"], meta["seed"]) == ("pilot", "pilot", "cpu", 0)
    assert meta["tags"] == ["pilot 1", "pilot 3"]
    assert "environments with both labels: 10" in meta["notes"]
    assert read_meta("pilot__top_features__cpu__s0")["tags"] == ["pilot 5"]
    assert read_metrics("pilot__top_features__cpu__s0")["test_sets"] == {}


def test_pilot_one_construction_is_pilot_build_and_its_tpr_is_never_admissible(lab, out):
    pilots.import_pilots(out)
    build = read_metrics("pilot__tfidf_blind__cpu__s0")["test_sets"]["pilot-build"]
    assert build["auroc"] == {"value": 0.8947, "lo": 0.878, "hi": 0.910}
    assert build["tpr_at"]["0.01"] == {"value": 0.3144, "threshold_source": pilots.ROC, "n_neg": 8953}
    assert build["tpr_at"]["0.001"]["value"] is None and build["tpr_at"]["0.001"]["k_fp"] == 9
    results = read_results()
    rows = results[results["exp_id"].eq("pilot__tfidf_blind__cpu__s0") & results["metric"].str.startswith("tpr@")]
    assert not rows["admissible"].fillna(False).any()
    length = read_metrics("pilot__length__cpu__s0")["test_sets"]["pilot-build"]
    assert length["auroc"]["value"] == pytest.approx(0.526) and "tpr_at" not in length  # made direction-free


def test_a_crashed_pilot_is_read_from_its_log(lab, out):
    pilots.import_pilots(out)
    blind = read_metrics("pilot__tfidf_blind__cpu__s0")["test_sets"]
    twins = blind["pilot-p3-twins"]
    assert (twins["n_pos"], twins["n_neg"], twins["unit"], twins["auroc"]["value"]) == (326, 110, "run", 0.873)
    assert twins["tpr_at"]["0.01"]["value"] is None and twins["tpr_at"]["0.01"]["tpr_at_k_fp"] == 0.279
    assert blind["pilot-p3-twins-step"]["auroc"] == {"value": 0.719}
    assert blind["pilot-p3-twins-traj-max"]["unit"] == "run"
    assert read_metrics("pilot__tfidf_aware__cpu__s0")["test_sets"]["pilot-p3-twins"]["auroc"]["value"] == 0.882
    lexical = read_metrics("pilot__lexical__cpu__s0")["test_sets"]
    assert list(lexical) == ["pilot-p3-overlap-feature-alone-low-cos-attack-no-training-traj-mean"]
    tw = blind["pilot-p1-terminal-wrench-hack-run-vs-non-hack-run-max-pool-trajectory"]
    assert tw["unit"] == "run"


def test_the_audit_confounds_point_at_imported_rows(lab, out):
    pilots.import_pilots(out)
    names = {test_set for _, test_set, _ in pilots.CONFOUNDS}
    found = {
        name
        for arm in ("tfidf_blind", "synthetic_flag")
        for name in read_metrics(f"pilot__{arm}__cpu__s0")["test_sets"]
    }
    assert "pilot-p1-autoshell-synthetic-flag" in names & found


def test_a_missing_folder_says_what_to_pass(lab, tmp_path):
    with pytest.raises(FileNotFoundError, match="p1_task_blind.json"):
        pilots.import_pilots(tmp_path / "nowhere")
