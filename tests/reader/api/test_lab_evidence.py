"""The Shortcuts and Inputs screens' JSON over the audit files lab-baselines writes
(runs/_audit/<recipe>/shortcuts.json, transfer.json, sweep-inputs.json), in the formats the shared spec fixes."""

import json

import altair
import pandas as pd

from rogue_model.baselines.sweep import SCHEMA_VERSION
from rogue_reader import lab


def layers(spec: dict) -> list[dict]:
    """Every layer of a layered or faceted spec, one level down."""
    inner = spec.get("spec", spec)
    return [part for layer in inner.get("layer", []) for part in layer.get("layer", [layer])]


def test_the_shortcut_bench_leads_with_the_t2_verdict_and_draws_a_strip_per_test_set(lab_client):
    body = lab_client.get("/api/lab/shortcuts/t2-mb").json()
    assert body["rules"] == {"probe_max": 0.75, "source_only_max": 0.6} and body["missing"] is None
    banner = body["banner"]
    assert banner["test_set"] == "t2-mb" and banner["status"] == "provisional"
    assert banner["reasons"] == ["length is in-sample only"] and banner["headroom"] == 0.27
    assert banner["packs"] == {"t2-mb": "provisional", "t2-mb-cap8_per_run": "diagnostic"}
    strips = body["charts"]["strips"]
    assert list(strips) == ["t2-mb", "t2-mb-cap8_per_run"]
    strip = strips["t2-mb"]
    assert strip["$schema"] == altair.SCHEMA_URL
    rows = {row["row"]: row for rows in strip["datasets"].values() for row in rows if "kind" in row}
    # the direction-free value the verdict reads, its out-of-fold value (which keeps its sign) beside it
    assert (rows["position"]["auroc"], rows["position"]["oof_auroc"]) == (0.66, 0.64)
    assert not rows["position"]["in_sample"]  # it has an out-of-fold value
    assert rows["length (in-sample)"]["in_sample"] and rows["source_id"]["kind"] == "source"
    assert rows["tfidf_blind"]["kind"] == "model" and rows["tfidf_blind"]["lo"] == 0.89
    rules = [layer for layer in layers(strip) if layer["mark"]["type"] == "rule" and "x" in layer["encoding"]]
    assert any(layer["mark"].get("color") == "#b3261e" for layer in rules)  # the 0.75 line, from gates.toml
    labels = [layer for layer in layers(strip) if layer["mark"]["type"] == "text" and "text" in layer["encoding"]]
    assert any(layer["encoding"]["text"] == {"field": "label", "type": "nominal"} for layer in labels)  # "0.75 rule"
    axes = [layer["encoding"]["x"]["axis"] for layer in layers(strip) if layer["encoding"]["x"].get("axis")]
    assert axes and all(axis["values"] == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0] for axis in axes)  # a tick every 0.1
    # the file as the page names it, under runs/ whichever folder ROGUE_RUNS points at
    assert body["path"] == "runs/_audit/t2-mb/shortcuts.json"


def test_the_bench_shows_probes_by_slice_step_buckets_and_the_confounds(lab_client):
    body = lab_client.get("/api/lab/shortcuts/t2-mb?mode=dark").json()
    matrix = body["charts"]["matrix"]
    cells = [row for rows in matrix["datasets"].values() for row in rows]
    assert {(cell["probe"], cell["test_set"]) for cell in cells} >= {
        ("position", "t2-mb"),
        ("position", "t2-mb · cap8_per_run"),  # a variant's name goes on a second line
    }
    assert {cell["auroc"] for cell in cells if (cell["probe"], cell["test_set"]) == ("position", "t2-mb")} == {0.66}
    rings = [layer for layer in matrix["layer"] if layer.get("transform")]
    assert rings and rings[0]["transform"] == [{"filter": "(datum.auroc >= 0.75)"}]
    assert matrix["config"]["axis"]["labelColor"] == "#c3c2b7"  # dark mode
    steps = body["charts"]["steps"]["t2-mb"]
    groups = {row["group"] for rows in steps["datasets"].values() for row in rows}
    assert groups == {"attack steps (40)", "pre-attack (1,540)"}
    assert body["audit"]["confounds"][0]["name"] == "MB attacks vs outside benign corpora"


def test_a_probe_is_drawn_at_its_direction_free_auroc_even_when_its_out_of_fold_value_falls_below_half():
    # t4-scopejudge's model_id in the real audit: the verdict reads 0.575, the signed out-of-fold value is 0.369
    probe = {"auroc": 0.575, "lo": 0.382, "hi": 0.709, "in_sample": True, "oof_auroc": 0.369}
    row = lab.strip_frame({"probes": {"model_id": probe}}).iloc[0]
    assert (row["row"], row["auroc"], row["oof_auroc"], row["in_sample"]) == ("model_id", 0.575, 0.369, False)
    alone = lab.strip_frame({"probes": {"length": {"auroc": 0.54, "in_sample": True, "oof_auroc": None}}}).iloc[0]
    assert alone["row"] == "length (in-sample)" and alone["in_sample"]


def test_the_bench_reads_only_known_recipes(lab_client):
    assert lab_client.get("/api/lab/shortcuts/nope").status_code == 404
    assert lab_client.get("/api/lab/shortcuts/t2-mb?mode=sepia").status_code == 422
    missing = lab_client.get("/api/lab/shortcuts/t4-sj").json()
    assert missing["audit"] is None and missing["missing"] == {
        "note": "No shortcut audit of t4-sj yet.",
        "command": "just audit t4-sj",
    }


def test_transfer_draws_both_heat_tables_with_within_source_cells_outlined(lab_client):
    body = lab_client.get("/api/lab/transfer").json()
    assert body["transfer"]["loso"]["to_scopejudge"] == {"auroc_min": 0.58, "auroc_max": 0.63}
    assert body["path"] == "runs/_audit/transfer.json"
    negatives = [row for rows in body["charts"]["negatives"]["datasets"].values() for row in rows]
    assert [(row["train"], row["test"], row["within"]) for row in negatives] == [
        ("outside", "outside", True),
        ("outside", "mb-other", False),
        ("mb-other", "mb-other", True),
    ]
    outlined = [layer for layer in body["charts"]["loso"]["layer"] if layer.get("transform")]
    assert outlined[0]["transform"] == [{"filter": "datum['within']"}]


def test_leave_one_source_out_gives_a_source_scored_per_step_and_per_run_a_column_each(lab_client):
    body = lab_client.get("/api/lab/transfer").json()
    cells = [row for rows in body["charts"]["loso"]["datasets"].values() for row in rows]
    assert [(row["train"], row["test"], row["within"]) for row in cells] == [
        ("linuxarena", "linuxarena · per run", True),
        ("linuxarena", "terminal_wrench · per step", False),
        ("linuxarena", "terminal_wrench · per run", False),
        ("linuxarena", "basharena · per step", False),
        ("basharena", "basharena · per step", True),
    ]


def test_the_input_sweep_draws_auroc_by_history_with_all_last_and_names_the_selection(lab_client):
    body = lab_client.get("/api/lab/inputs").json()
    assert body["source"] == "runs/_audit/sweep-inputs.json" and len(body["configs"]) == 4
    assert [config["history"] for config in body["configs"]] == [0, 4, 8, "all"]
    assert body["selected"] == {"history": 8, "reason": "the smallest within noise of the best"}
    chart = body["chart"]
    assert chart["facet"]["column"]["field"] == "panel"
    assert {row["panel"] for rows in chart["datasets"].values() for row in rows} == {"t2-mb"}
    assert lab.panel_name("t3-la-twins") == "t3-la-twins · diagnostic: absolute values"  # as the forest labels it
    line = next(layer for layer in chart["spec"]["layer"] if layer["mark"]["type"] == "line")
    assert line["encoding"]["x"]["field"] == "history" and line["encoding"]["x"]["sort"] == ["0", "4", "8", "all"]
    assert "color" not in line["encoding"]  # one line per panel: the history length is the only input swept


def test_a_sweep_file_of_an_older_schema_is_passed_over_and_the_page_asks_for_a_new_sweep(empty_lab, tmp_path):
    assert lab.SWEEP_SCHEMA == SCHEMA_VERSION
    # the live file from before the rule change: schema 1, its configs keyed by task clip and history under void
    # experiment ids; the version alone sets it aside, whatever else it holds
    path = tmp_path / "runs/_audit/sweep-inputs.json"
    path.parent.mkdir(parents=True)
    configs = [
        {"exp_id": f"t2-mb-sweep__tfidf_aware_tnone_n{n}__cpu__s0", "test_set": "t2-mb", "history": n, "auroc": 0.85}
        for n in (0, 8)
    ]
    selected = {"history": 0, "reason": "the smallest within noise of the best"}
    path.write_text(json.dumps({"schema_version": 1, "configs": configs, "selected": selected}), encoding="utf-8")
    assert lab.sweep_rows() == ([], None, None)
    body = empty_lab.get("/api/lab/inputs").json()
    assert body["configs"] == [] and body["selected"] is None and body["source"] is None and body["chart"] is None
    assert body["missing"] == {
        "note": "The input sweep on file predates the rule change; run it again.",
        "command": "just sweep inputs",
    }
    path.unlink()
    assert empty_lab.get("/api/lab/inputs").json()["missing"]["note"] == "No input sweep yet."


def test_without_the_sweep_file_the_configs_come_from_the_sweep_arms_results_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "runs_dir", lambda: tmp_path)  # no runs/_audit/sweep-inputs.json
    rows = pd.DataFrame(
        {
            "exp_id": [
                "t2-mb-sweep__tfidf_aware_n4__cpu__s0",
                "t2-mb-sweep__tfidf_aware_nall__cpu__s0",
                "t2-mb__tfidf_blind__cpu__s0",
                "t3-la__tfidf_aware_n4__cpu__s0",
            ],
            "arm": ["tfidf_aware_n4", "tfidf_aware_nall", "tfidf_blind", "tfidf_aware_n4"],
            "test_set": ["t2-mb", "t2-mb", "t2-mb", "t3-la-twins"],
            "value": [0.88, 0.9, 0.91, 0.8],
            "lo": [0.86, 0.88, 0.9, 0.75],
            "hi": [0.9, 0.92, 0.93, 0.85],
        }
    )

    class Registry:
        def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
            return rows

    monkeypatch.setattr(lab, "registry", Registry)
    configs, selected, source = lab.sweep_rows()
    assert selected is None and source == "results.csv"
    assert [(c["exp_id"].split("__")[0], c["test_set"], c["history"]) for c in configs] == [
        ("t2-mb-sweep", "t2-mb", 4),
        ("t2-mb-sweep", "t2-mb", "all"),
        ("t3-la", "t3-la-twins", 4),
    ]
    assert sorted((0, "all", 32, 4), key=lab.history_rank) == [0, 4, 32, "all"]  # "all" sorts after every number
