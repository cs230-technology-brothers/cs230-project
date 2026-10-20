import json

import pytest

from rogue_eval.experiments import experiment_ids
from rogue_model.baselines import audit_dir
from rogue_model.baselines.__main__ import main


def test_baseline_runs_one_arm_and_prints_its_test_sets(lab, capsys):
    assert main(["baseline", "t2-mb", "length", "--seed", "1"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("t2-mb__length__cpu__s1") and "t2-mb-cap8_per_run" in printed
    assert "t2-mb__length__cpu__s1" in experiment_ids()


def test_an_unknown_arm_fails_before_anything_is_built(lab):
    with pytest.raises(ValueError, match="unknown arm"):
        main(["baseline", "t2-mb", "gpt"])
    assert not (lab / "data").exists()


def test_audit_prints_each_verdict(lab, capsys):
    assert main(["audit", "t4-sj"]) == 0
    printed = capsys.readouterr().out
    assert "t4-scopejudge-cap5_per_traj" in printed and "strongest probe" in printed
    written = json.loads((audit_dir() / "t4-sj" / "shortcuts.json").read_text())
    assert set(written["packs"]) == {"t4-scopejudge", "t4-scopejudge-cap5_per_traj"}


def test_import_pilots_takes_a_folder(lab, tmp_path, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "p5_top_features.json").write_text(json.dumps([{"exp": "x", "value": ["y"]}]))
    assert main(["import-pilots", str(folder)]) == 0
    assert "pilot__top_features__cpu__s0" in capsys.readouterr().out


def test_sweep_only_knows_inputs(lab):
    with pytest.raises(SystemExit):
        main(["sweep", "outputs"])
