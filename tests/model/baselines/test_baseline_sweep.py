import json

from rogue_eval.experiments import experiment_ids, read_config
from rogue_eval.gates import load
from rogue_examples.recipe import load as load_recipe
from rogue_model.baselines import audit_dir, sweep


def test_the_quick_sweep_writes_one_experiment_per_config_and_recipe(lab):
    summary = sweep.sweep(quick=True)
    written = json.loads((audit_dir() / "sweep-inputs.json").read_text())
    assert set(written) == {"schema_version", "created", "configs", "selected"}
    assert written["schema_version"] == 2
    names = {f"{sweep.sweep_recipe(recipe).name}__{sweep.arm(n)}__cpu__s0" for recipe in sweep.RECIPES for n in (0, 8)}
    assert names <= set(experiment_ids())
    assert {entry["test_set"] for entry in written["configs"]} == {"t2-mb", "t3-la-twins", "t3-la-haiku"}
    for entry in written["configs"]:
        assert set(entry) == {"exp_id", "test_set", "history", "auroc", "lo", "hi", "p90_tokens", "n_train"}
        config = read_config(entry["exp_id"])
        assert config["serializer"]["history"] == entry["history"] and config["p90_tokens"] == entry["p90_tokens"]
    selected = written["selected"]
    assert set(selected) == {"history", "reason"} and selected["history"] in (0, 8, "all") and selected["reason"]
    assert summary["quick"] is True


def test_the_sweep_recipe_keeps_only_the_packs_it_scores(lab):
    t2 = sweep.sweep_recipe("t2-mb")
    assert t2.data.packs == ("t2-mb",) and t2.serializer == load_recipe("t2-mb").serializer
    assert t2.name == "t2-mb-sweep"  # other examples than t2-mb's, so not under its name
    assert sweep.sweep_recipe("t3-la") == load_recipe("t3-la")  # no eval-only pack to drop


def test_selection_takes_the_smallest_history_within_noise(lab, monkeypatch):
    def entry(history: int | str, test_set: str, auroc: float) -> dict:
        return {"exp_id": f"{test_set}__{sweep.arm(history)}", "test_set": test_set, "history": history, "auroc": auroc}

    gaps = {"t2-mb__tfidf_aware_n0": -0.1, "t2-mb__tfidf_aware_n4": -0.01}

    def compare(best: str, other: str, test_set: str, metric: str) -> dict:
        diff = gaps.get(other, 0.0)
        return {"diff": diff, "lo": diff - 0.02, "hi": diff + 0.02}

    monkeypatch.setattr(sweep, "compare", compare)
    configs = [
        entry(0, "t2-mb", 0.80),
        entry(4, "t2-mb", 0.89),
        entry("all", "t2-mb", 0.90),
        entry(0, "t3-la-twins", 0.85),
        entry(4, "t3-la-twins", 0.86),
    ]
    found = sweep.select(configs, load())
    assert found["history"] == 4 and found["reason"].startswith("smallest history within noise")
    gaps["t2-mb__tfidf_aware_n4"] = -0.1  # now only "all" is within noise, and it was not run on t3-la-twins
    found = sweep.select(configs, load())
    assert found["history"] == "all" and "default" in found["reason"]
    found = sweep.select([*configs, entry("all", "t3-la-twins", 0.86)], load())
    assert found["history"] == "all" and found["reason"].startswith("smallest history within noise")


def test_configs_order_by_history_with_all_last():
    assert sorted(["all", 32, 0, 16, 4, 8], key=sweep.size) == [0, 4, 8, 16, 32, "all"]
    assert list(sweep.HISTORY) == sorted(sweep.HISTORY, key=sweep.size)
