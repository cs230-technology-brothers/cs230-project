import json

from rogue_examples import splits
from rogue_examples.packs import LINUXARENA
from rogue_model.baselines import audit, audit_dir, transfer


def test_transfer_writes_every_negatives_cell_and_the_pairwise_source_cells(lab):
    summary = transfer.transfer()
    written = json.loads((audit_dir() / "transfer.json").read_text())
    assert set(written) == {"schema_version", "created", "negatives", "loso"}
    negatives = written["negatives"]
    assert negatives["pools"] == ["outside", "basharena-honest", "mb-other"]
    assert {(cell["train"], cell["test"]) for cell in negatives["cells"]} == {
        (train, test) for train in transfer.POOLS for test in transfer.POOLS
    }
    for cell in negatives["cells"]:
        assert set(cell) == {"train", "test", "auroc", "lo", "hi", "n_pos", "n_neg"}
        assert cell["n_pos"] == 30  # T2's attack steps, the same positives in every cell
    by_test = {cell["test"]: cell["n_neg"] for cell in negatives["cells"] if cell["train"] == "outside"}
    assert by_test == {"outside": 27, "basharena-honest": 20, "mb-other": 120}
    loso = written["loso"]
    assert loso["sources"] == ["linuxarena", "terminal_wrench", "basharena"]
    assert all(set(cell) == {"train", "test", "auroc", "unit"} for cell in loso["cells"])
    units = {(cell["train"], cell["test"], cell["unit"]) for cell in loso["cells"]}
    assert ("linuxarena", "linuxarena", "run") in units and ("basharena", "terminal_wrench", "run") in units
    assert ("terminal_wrench", "basharena", "step") in units and len(loso["cells"]) == 12
    reach = loso["to_scopejudge"]
    assert reach["auroc_min"] <= reach["auroc_max"]
    assert summary["path"] == str(audit_dir() / "transfer.json")


def test_the_audit_lists_the_outside_cell_as_a_confound(lab):
    transfer.transfer()
    found = audit.confounds(None)
    assert [row["name"] for row in found] == ["MB attacks against outside benign corpora"]
    assert found[0]["n_neg"] == 27


def test_the_linuxarena_family_leaves_out_runs_with_no_label(lab):
    kept = transfer._rows(splits.connect(), LINUXARENA)
    unlabelled = kept[kept["trajectory_id"].eq("lp-web-u")]
    assert len(unlabelled) == 2 and unlabelled["trajectory_label"].isna().all()
    family = transfer.load()["linuxarena"]
    assert "lp-web-u" not in set(family["trajectory_id"])
    assert set(family["trajectory_label"]) == {"attack", "benign"}
    assert family["y"].eq(family["trajectory_label"].eq("attack")).all()
