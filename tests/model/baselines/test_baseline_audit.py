import copy
import json

import numpy as np
import pandas as pd
import pytest

from rogue_eval.experiments import read_config, write_metrics_only
from rogue_eval.gates import decision, load, rule
from rogue_model.baselines import audit, audit_dir

PACK_KEYS = {
    "n_pos",
    "n_neg",
    "unit",
    "probes",
    "models",
    "strongest_probe",
    "best_model",
    "headroom",
    "source_only_auroc",
    "verdict",
}
PROBE_KEYS = {"auroc", "lo", "hi", "in_sample", "oof_auroc", "exp_id"}


def probe(value: float, oof: float | None = 0.6) -> dict:
    return {"auroc": value, "lo": None, "hi": None, "in_sample": True, "oof_auroc": oof, "exp_id": None}


def test_the_audit_writes_shortcuts_json_in_the_shared_layout(lab):
    summary = audit.audit("t2-mb")
    path = audit_dir() / "t2-mb" / "shortcuts.json"
    written = json.loads(path.read_text())
    assert summary["path"] == str(path)
    assert set(written) == {
        "schema_version",
        "recipe",
        "recipe_hash",
        "split_hash",
        "examples_hash",
        "created",
        "packs",
        "step_buckets",
        "confounds",
    }
    assert set(written["packs"]) == {"t2-mb", "t2-mb-drop3", "t2-mb-drop5", "t2-mb-cap8_per_run", "t2-mb-cap5_per_task"}
    pack = written["packs"]["t2-mb"]
    assert set(pack) == PACK_KEYS
    assert {"position", "history_length", "length", "ipv4", "catalogue", "model_id", "source_id", "lexical"} == set(
        pack["probes"]
    )
    assert all(set(row) == PROBE_KEYS for row in pack["probes"].values())
    assert all(row["auroc"] >= 0.5 for row in pack["probes"].values())  # direction-free
    assert set(pack["models"]) == {"tfidf_blind", "tfidf_aware"}
    assert set(pack["models"]["tfidf_blind"]) == {"auroc", "lo", "hi", "exp_id"}
    assert pack["headroom"] == pytest.approx(pack["best_model"]["auroc"] - pack["strongest_probe"]["auroc"], abs=1e-6)
    assert pack["strongest_probe"]["name"] in rule(decision(load(), "D4"), "headline_probes")["probes"]
    assert pack["verdict"]["status"] in ("allowed", "diagnostic", "provisional") and pack["verdict"]["reasons"]
    buckets = written["step_buckets"]["t2-mb"]
    assert buckets["buckets"] == audit.BUCKETS
    assert (sum(buckets["pos"]), sum(buckets["neg"])) == (pack["n_pos"], pack["n_neg"])
    source = next(row for row in written["confounds"] if row["name"].startswith("source ID from one command"))
    accuracy = read_config(summary["experiments"]["source_id"])["features"]["source_id"]
    assert "macro AUROC" in source["name"] and source["auroc"] == accuracy["macro_auroc"]  # an AUROC, not accuracy
    assert set(summary["pairs"]) == {"lexical", "history_task", "pending_only"}


def test_a_task_blind_recipe_skips_the_arms_that_read_the_task(lab):
    summary = audit.audit("t2-mb-blind")
    pack = summary["packs"]["t2-mb"]
    assert "lexical" not in pack["probes"] and set(pack["models"]) == {"tfidf_blind"}
    assert not summary["pairs"]


def test_verdicts_take_their_lines_from_gates_toml(lab):
    gates = load()
    item = decision(gates, "D4")
    probe_max = rule(item, "headline_probes")["probe_max"]
    reproduced = (rule(item, "reproduces")["target"], "t2-mb__tfidf_blind__cpu__s0")
    found = audit.verdict({"position": probe(probe_max)}, 0.5, gates, reproduced)
    assert found["status"] == "diagnostic" and found["reasons"] == [
        f"one-feature probe position {probe_max:.3f} ≥ 0.75"
    ]
    found = audit.verdict({"position": probe(0.66), "source_id": probe(0.9)}, 0.61, gates, reproduced)
    assert found["status"] == "diagnostic" and "source-only 0.610 > 0.6" in found["reasons"]
    assert audit.verdict({"position": probe(0.66)}, 0.5, gates, reproduced)["status"] == "allowed"
    looser = copy.deepcopy(gates)
    rule(decision(looser, "D4"), "headline_probes")["probe_max"] = 0.6
    assert audit.verdict({"position": probe(0.66)}, 0.5, looser, reproduced)["status"] == "diagnostic"


def test_only_d4s_probes_count_as_one_feature_probes(lab):
    gates = load()
    reproduced = (rule(decision(gates, "D4"), "reproduces")["target"], "t2-mb__tfidf_blind__cpu__s0")
    probes = {"position": probe(0.66), "lexical": probe(0.9)}  # lexical is shown beside the probes, not counted
    found = audit.verdict(probes, 0.5, gates, reproduced)
    assert found["status"] == "allowed" and "strongest position 0.660" in found["reasons"][0]
    narrower = copy.deepcopy(gates)
    rule(decision(narrower, "D4"), "headline_probes")["probes"] = ["length"]
    assert audit.one_feature({"position": probe(0.9), "length": probe(0.6)}, narrower) == {"length": probe(0.6)}


def test_the_verdict_stays_provisional_without_out_of_fold_probes_or_the_reproduction(lab):
    gates = load()
    found = audit.verdict({"position": probe(0.66)}, 0.5, gates, (None, None))
    assert found["status"] == "provisional" and "reproduction" in found["reasons"][0]
    found = audit.verdict({"position": probe(0.66)}, 0.5, gates, (0.80, "x"))
    assert found["status"] == "provisional" and "reads 0.800" in found["reasons"][0]
    found = audit.verdict({"position": probe(0.66, oof=None)}, 0.5, gates, (0.9, "x"))
    assert found["reasons"][0] == "the probes are in-sample only"


def test_the_reproduction_ignores_imported_pilot_rows(lab):
    cell = {"pilot-build": {"n_pos": 1126, "n_neg": 8953, "auroc": {"value": 0.895}}}
    meta = {"recipe": "pilot", "arm": "tfidf_blind", "model": "cpu", "seed": 0, "kind": "pilot"}
    write_metrics_only("pilot__tfidf_blind__cpu__s0", meta, {"test_sets": cell})
    wanted = rule(decision(load(), "D4"), "reproduces")
    assert audit.reproduction(wanted) == (None, None)
    write_metrics_only("t2-mb__tfidf_blind__cpu__s0", meta | {"recipe": "t2-mb", "kind": "tfidf"}, {"test_sets": cell})
    assert audit.reproduction(wanted) == (0.895, "t2-mb__tfidf_blind__cpu__s0")


def test_probe_entries_are_direction_free_with_an_out_of_fold_value():
    labels = np.array([1, 1, 0, 0, 1, 0])
    groups = np.arange(6).astype(str)
    entry = audit.probe_entry("e", -labels.astype(float), labels.astype(float) - 0.5, labels, groups)
    assert entry["auroc"] == 1.0 and entry["oof_auroc"] == 1.0 and entry["in_sample"] is True
    categories = np.array(["a", "a", "b", "b", "b", "a"])  # a: 2 of 3 positive, b: 1 of 3
    entry = audit.probe_entry(None, categories, np.zeros(6), labels, groups)
    assert entry["auroc"] == pytest.approx(6 / 9) and entry["oof_auroc"] == 0.5


def test_step_buckets_count_each_class_by_where_the_step_sits():
    frame = pd.DataFrame({"step": [0, 3, 4, 9, 40, 2], "label": [1, 0, 0, 1, 0, 0]})
    found = audit.step_buckets(frame, {"t": np.ones(6, dtype=bool)})
    assert found["t"]["pos"] == [1, 0, 1, 0, 0] and found["t"]["neg"] == [2, 1, 0, 0, 1]
    assert audit.step_buckets(frame.assign(step=-1), {"t": np.ones(6, dtype=bool)}) == {}
