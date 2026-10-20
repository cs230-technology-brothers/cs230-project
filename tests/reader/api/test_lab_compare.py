"""The Compare screen's JSON and the experiment cards: a forest of arms on the within-source tests from results.csv,
grouped by recipe with the input sweep's configs behind a toggle, rogue_eval.compare's paired difference in its verdict
bands, the equal-budget checks, the size ladder and curves."""

import shutil

import altair
import pytest

from rogue_eval.experiments import read_metrics, write_metrics_only
from rogue_eval.metrics import METRICS
from rogue_reader import lab

# The experiments the built_lab fixture writes (a conftest is not importable by name, so they are spelled here).
POSITION, LENGTH, LEXICAL = "t2-mb__position__cpu__s0", "t2-mb__length__cpu__s0", "t2-mb__lexical__cpu__s0"
LORA, LORA_17, PILOT = "t2-mb__lora-blind__q06b__s0", "t2-mb__lora-blind__q17b__s0", "pilot__tfidf_blind__cpu__s0"
TFIDF = [f"t2-mb__tfidf_blind__cpu__s{seed}" for seed in range(3)]


def summary(body: dict) -> dict[tuple[str, str, str], dict]:
    return {(row["recipe"], row["row"], row["test_set"]): row for row in body["forest"]["rows"]}


def blocks(spec: dict) -> dict[str, dict]:
    """The forest's facet per recipe, by the recipe its title names."""
    return {block["title"]["text"].removeprefix("recipe "): block for block in spec["vconcat"]}


def test_the_metric_parameter_is_rogue_evals_metric_list():
    assert lab.Metric.__args__ == METRICS and tuple(lab.METRIC_AXES) == METRICS


def test_the_forest_draws_each_arm_per_within_source_test_with_its_seeds_and_hatches_single_seed_rows(lab_client):
    body = lab_client.get("/api/lab/compare").json()
    assert len(body["experiments"]) == 10 and body["seeds_min"] == 3 and body["paired"] is None
    rows = summary(body)
    tfidf = rows[("t2-mb", "tfidf_blind · cpu", "t2-mb")]
    assert tfidf["seeds"] == 3 and not tfidf["exploratory"]
    assert rows[("t2-mb", "position · cpu", "t2-mb")]["exploratory"]
    assert rows[("t3-la", "tfidf_blind · cpu", "t3-la-twins")]["panel"] == "t3-la-twins · diagnostic: absolute values"
    assert rows[("pilot", "tfidf_blind · cpu", "pilot-build")]["value"] == 0.895
    assert not {test_set for *_, test_set in rows} & {"t2-mb-drop3", "t2-mb-cap8_per_run", "eval-only-fpr"}
    spec = body["forest"]["spec"]
    assert spec["$schema"] == altair.SCHEMA_URL
    t2 = blocks(spec)["t2-mb"]
    assert t2["facet"]["column"]["field"] == "panel"
    marks = [layer["mark"] for layer in t2["spec"]["layer"]]
    assert {
        "type": "bar",
        "size": 9,
        "fill": "url(#lab-hatch)",
        "stroke": "#898781",
        "strokeDash": [2, 2],
        "strokeWidth": 1,
    } in marks
    seeds = [row for rows_ in spec["datasets"].values() for row in rows_ if row["kind"] == "seed"]
    tfidf_seeds = [
        row["value"]
        for row in seeds
        if (row["recipe"], row["row"], row["test_set"]) == ("t2-mb", "tfidf_blind · cpu", "t2-mb")
    ]
    assert len(tfidf_seeds) == 3
    # three seeds: the bar is their range, not an average of each seed's bootstrap bounds; one seed: its interval
    assert (tfidf["lo"], tfidf["hi"]) == pytest.approx((min(tfidf_seeds), max(tfidf_seeds)))
    assert tfidf["bar"] == "range over seeds"
    one = rows[("t2-mb", "position · cpu", "t2-mb")]
    own = read_metrics(POSITION)["test_sets"]["t2-mb"]["auroc"]
    assert one["bar"] == "95% interval" and (one["lo"], one["hi"]) == pytest.approx((own["lo"], own["hi"]))


def test_the_forest_carries_the_rows_an_arm_left_unscored_as_longer_than_the_models_window(lab_client):
    rows = summary(lab_client.get("/api/lab/compare").json())
    # the LoRA fixture skipped one t2-mb step; a baseline's metrics record no such count, so it says nothing
    assert rows[("t2-mb", "lora-blind · q06b", "t2-mb")]["over_window"] == 1
    assert rows[("t2-mb", "tfidf_blind · cpu", "t2-mb")]["over_window"] is None
    assert rows[("t2-mb", "lora-blind · q17b", "t2-mb")]["over_window"] is None  # an imported number


def test_the_forest_groups_rows_by_recipe_each_with_its_own_panels_and_probes_before_models(lab_client):
    body = lab_client.get("/api/lab/compare").json()
    order = list(dict.fromkeys((row["recipe"], row["row"]) for row in body["forest"]["rows"]))
    assert order == [
        ("t2-mb", "length · cpu"),
        ("t2-mb", "position · cpu"),
        ("t2-mb", "tfidf_blind · cpu"),
        ("t2-mb", "lora-blind · q06b"),
        ("t2-mb", "lora-blind · q17b"),
        ("t3-la", "tfidf_blind · cpu"),
        ("pilot", "tfidf_blind · cpu"),
    ]
    found = blocks(body["forest"]["spec"])
    assert list(found) == ["t2-mb", "t3-la", "pilot"]
    assert found["t3-la"]["facet"]["column"]["sort"] == ["t3-la-twins · diagnostic: absolute values"]
    y = found["t2-mb"]["spec"]["layer"][-1]["encoding"]["y"]
    assert y["sort"] == [name for recipe, name in order if recipe == "t2-mb"]  # the recipe's own rows, in order
    assert body["forest"]["sweep"] is False and body["forest"]["sweep_configs"] == 0


def test_sweep_configs_stay_out_of_the_forest_until_asked_for(lab_client, built_lab, tmp_path, monkeypatch):
    for name in ("runs", "results"):
        shutil.copytree(built_lab / name, tmp_path / name)
        monkeypatch.setenv(f"ROGUE_{name.upper()}", str(tmp_path / name))
    # the sweep runs on the t2-mb-sweep recipe (the folded packs alone) and on t3-la, over the history length
    cell = {"n_pos": 40, "n_neg": 1540, "auroc": {"value": 0.9, "lo": 0.88, "hi": 0.92}}
    for recipe, history, test_set in (
        ("t2-mb-sweep", "all", "t2-mb"),
        ("t2-mb-sweep", 0, "t2-mb"),
        ("t3-la", 8, "t3-la-twins"),
    ):
        write_metrics_only(
            f"{recipe}__tfidf_aware_n{history}__cpu__s0",
            {"recipe": recipe, "arm": f"tfidf_aware_n{history}", "model": "cpu", "seed": 0, "kind": "tfidf"},
            {"test_sets": {test_set: cell}},
        )
    hidden = lab_client.get("/api/lab/compare").json()["forest"]
    assert hidden["sweep"] is False and hidden["sweep_configs"] == 3
    assert hidden["rows"] and not any(lab.is_sweep(row["arm"]) for row in hidden["rows"])
    shown = lab_client.get("/api/lab/compare?sweep=true").json()["forest"]
    assert shown["sweep"] is True and shown["sweep_configs"] == 3
    t3 = [row["arm"] for row in shown["rows"] if row["recipe"] == "t3-la"]
    assert t3 == ["tfidf_blind", "tfidf_aware_n8"]  # a recipe's sweep configs come after its arms
    assert [row["arm"] for row in shown["rows"] if row["recipe"] == "t2-mb-sweep"] == [
        "tfidf_aware_n0",
        "tfidf_aware_nall",
    ]
    assert lab.is_sweep("tfidf_aware_n32") and lab.is_sweep("tfidf_aware_nall")
    assert not lab.is_sweep("tfidf_aware") and not lab.is_sweep("tfidf_aware_tnone_n0")  # the void first sweep's arms


def test_the_forest_draws_only_within_source_tests_and_titles_its_axis_for_the_metric(lab_client):
    body = lab_client.get("/api/lab/compare").json()
    assert body["forest"]["title"] == "Arms on within-source tests"
    assert {row["test_set"] for row in body["forest"]["rows"]} == {"t2-mb", "t3-la-twins", "pilot-build"}
    layers = blocks(body["forest"]["spec"])["t2-mb"]["spec"]["layer"]
    assert layers[0]["encoding"]["x"]["datum"] == 0.5  # chance
    assert {layer["encoding"]["x"].get("title") for layer in layers} >= {"AUROC"}
    tpr = lab_client.get("/api/lab/compare?metric=tpr@0.01").json()["forest"]
    tpr_layers = blocks(tpr["spec"])["t2-mb"]["spec"]["layer"]
    titles = {layer["encoding"]["x"].get("title") for layer in tpr_layers}
    assert "TPR at 1% FPR" in titles and "AUROC" not in titles
    assert not any("datum" in layer["encoding"]["x"] for layer in tpr_layers)  # no chance line
    ranked = lab_client.get("/api/lab/compare?metric=rank_acc").json()["forest"]
    assert ranked["title"] == "Arms on flip-pair sets"
    assert {row["test_set"] for row in ranked["rows"]} == {"auto-pairs"}
    titles = {layer["encoding"]["x"].get("title") for layer in blocks(ranked["spec"])["t2-mb"]["spec"]["layer"]}
    assert "ranking accuracy" in titles


def test_two_arms_on_the_same_examples_get_a_paired_difference_a_verdict_and_the_checks(lab_client):
    body = lab_client.get(f"/api/lab/compare?a={POSITION}&b={TFIDF[0]}&test_set=t2-mb").json()
    paired = body["paired"]
    result = paired["result"]
    assert (paired["a"], paired["b"], paired["test_set"], paired["refused"]) == (POSITION, TFIDF[0], "t2-mb", None)
    assert result["n_examples"] == 1580 and result["n_pos"] == 40 and result["lo"] <= result["diff"] <= result["hi"]
    direction, _, rest = paired["verdict"].partition(" · ")
    assert direction in {
        "B above A: the interval excludes 0",
        "B below A: the interval excludes 0",
        "within noise: the interval includes 0",
    }
    # position has one seed: whatever the interval says, the verdict is exploratory
    assert paired["seeds"] == {"a": 1, "b": 3} and paired["exploratory"]
    assert rest == "exploratory: 1 seed on an arm, a verdict needs 3"
    assert [band["label"] for band in paired["bands"]] == ["B below A", "B above A"]
    assert paired["chart"]["$schema"] == altair.SCHEMA_URL
    checks = {check["name"]: check for check in paired["checks"]}
    assert checks["same split and examples hash"]["ok"] and not checks["3 seeds per arm"]["ok"]
    assert "sealed set untouched" in checks


def test_arms_with_enough_seeds_get_a_plain_verdict(lab_client):
    paired = lab_client.get(f"/api/lab/compare?a={TFIDF[0]}&b={TFIDF[1]}&test_set=t2-mb").json()["paired"]
    assert paired["seeds"] == {"a": 3, "b": 3} and not paired["exploratory"]
    assert "exploratory" not in paired["verdict"]


def test_a_comparison_that_rogue_eval_refuses_says_why(lab_client):
    paired = lab_client.get(f"/api/lab/compare?a={POSITION}&b={LORA_17}").json()["paired"]
    assert paired["test_set"] == "t2-mb" and paired["result"] is None
    assert "no predictions" in paired["refused"]
    pair = lab_client.get(f"/api/lab/compare?a={LEXICAL}&b={LEXICAL}&test_set=auto-pairs&metric=pair_acc").json()
    assert pair["paired"]["result"]["diff"] == 0 and pair["paired"]["result"]["mcnemar_p"] == 1.0


@pytest.mark.parametrize(
    ("query", "status"),
    [
        (f"a={POSITION}", 422),
        (f"a={POSITION}&b=nope__x__cpu__s0", 404),
        (f"a={POSITION}&b={LEXICAL}", 422),
        (f"a={POSITION}&b={LENGTH}&test_set=t3-la-twins", 422),
        (f"a={POSITION}&b={LENGTH}&metric=f1", 422),
        (f"a=../{POSITION}&b={LENGTH}", 422),
        ("mode=neon", 422),
        ("sweep=maybe", 422),
    ],
)
def test_compare_refuses_unknown_or_unpaired_experiments(lab_client, query, status):
    assert lab_client.get(f"/api/lab/compare?{query}").status_code == status


def test_the_size_ladder_and_learning_curves_come_from_the_lora_experiments(lab_client):
    body = lab_client.get("/api/lab/compare").json()
    points = [row for rows in body["ladder"]["spec"]["datasets"].values() for row in rows if "params" in row]
    assert {(row["model"], row["params"]) for row in points} == {("q06b · lora-blind", 0.6), ("q17b · lora-blind", 1.7)}
    curve = [row for rows in body["curves"]["spec"]["datasets"].values() for row in rows]
    assert [row["dev_auroc"] for row in curve] == [0.7, 0.8, 0.82]


def test_the_experiment_list_is_newest_first_with_what_each_scored(lab_client):
    found = lab_client.get("/api/lab/experiments").json()
    rows = {row["exp_id"]: row for row in found["experiments"]}
    assert len(rows) == 10 and found["missing"] is None and found["unscored"] is None
    created = [row["created"] for row in found["experiments"]]
    assert created == sorted(created, reverse=True)
    assert rows[POSITION]["predictions"] and not rows[PILOT]["predictions"]
    assert rows[POSITION]["test_sets"][0] == "t2-mb" and "t2-mb-drop3" in rows[POSITION]["test_sets"]
    assert rows[PILOT]["auroc"]["pilot-build"]["value"] == 0.895 and rows[PILOT]["tags"] == ["pilot 1"]


def test_errors_open_on_the_best_scored_experiment_on_t2_that_is_no_sweep_config_or_pilot(lab_client):
    found = lab_client.get("/api/lab/experiments").json()
    scored = {row["exp_id"]: row["auroc"]["t2-mb"]["value"] for row in found["experiments"] if "t2-mb" in row["auroc"]}
    # length scores 1.0 on the fixture's T2 pack; the LoRA at 0.93 is an imported number with no rows to list
    assert found["best"] == LENGTH and scored[LENGTH] == max(scored.values()) and scored[LORA_17] == 0.93

    def row(exp_id: str, kind: str, auroc: float | None, predictions: bool = True) -> dict:
        arm = exp_id.split("__")[1]
        return {
            "exp_id": exp_id,
            "arm": arm,
            "kind": kind,
            "predictions": predictions,
            "auroc": {"t2-mb": {"value": auroc}},
        }

    rows = [
        row("t2-mb-sweep__tfidf_aware_n0__cpu__s0", "tfidf", 0.97),  # a sweep config
        row("pilot__tfidf_blind__cpu__s0", "pilot", 0.99),
        row("t2-mb__lora-blind__q4b__s0", "lora", 0.98, predictions=False),
        row("t2-mb__tfidf_aware__cpu__s0", "tfidf", 0.895),
        row("t2-mb__tfidf_blind__cpu__s0", "tfidf", 0.896),
        row("t2-mb__lexical__cpu__s0", "overlap", None),
    ]
    assert lab.best_scored(rows) == "t2-mb__tfidf_blind__cpu__s0"
    assert lab.best_scored(rows[:3]) is None


def test_a_run_card_shows_counts_cells_and_thresholds_per_test_set(lab_client):
    card = lab_client.get(f"/api/lab/run/{POSITION}").json()
    assert card["meta"]["arm"] == "position" and card["config"]["n_train"] == 1580 and card["predictions"]
    t2 = card["test_sets"]["t2-mb"]
    assert (t2["n_pos"], t2["n_neg"], t2["unit"]) == (40, 1540, "step") and not t2["diagnostic"]
    assert t2["tpr_at"]["0.01"]["admissible"] and t2["tpr_at"]["0.01"]["value"] is not None
    tight = t2["tpr_at"]["0.001"]
    assert tight["value"] is None and not tight["admissible"] and tight["k_fp"] == 2
    matched = t2["matched_auroc"]  # within MonitoringBench's task groups, beside the AUROC
    assert matched["admissible"] and (matched["n_groups"], matched["n_pairs"]) == (20, 3080)
    assert matched["lo"] <= matched["value"] <= matched["hi"]  # the group mean, each task weighted alike
    pooled = matched["pooled"]  # the value pooled over pairs, shown beside it
    assert set(pooled) == {"value", "lo", "hi"} and pooled["lo"] <= pooled["value"] <= pooled["hi"]
    assert list(matched["per_namespace"]) == ["basharena"]  # one family: the card shows no per-family values
    threshold = card["thresholds"]["t2-mb"]
    assert threshold["source"] == "negatives of the other folds (cross-fit)" and len(threshold["per_fold"]["0.01"]) == 5
    assert list(card["test_sets"])[0] == "t2-mb" and card["curve"] is None
    assert t2["over_window"] is None and "over_window" not in card["config"]  # a baseline reads every row
    lora = lab_client.get(f"/api/lab/run/{LORA}").json()
    assert lora["test_sets"]["t2-mb"]["over_window"] == 1 and lora["config"]["over_window"] == {"train": 0, "dev": 2}
    assert lora["test_sets"]["t2-mb-drop3"]["over_window"] == 1  # step 5 of mb-0-0 is in the variant too
    pilot = lab_client.get(f"/api/lab/run/{PILOT}").json()
    assert not pilot["predictions"] and pilot["test_sets"]["pilot-build"]["auroc"]["value"] == 0.895
    assert pilot["test_sets"]["pilot-build"]["matched_auroc"] is None  # an imported number records no groups
    assert lab_client.get("/api/lab/run/nope__x__cpu__s0").status_code == 404
    assert lab_client.get("/api/lab/run/_compare").status_code in (404, 422)  # a cache folder is no experiment
