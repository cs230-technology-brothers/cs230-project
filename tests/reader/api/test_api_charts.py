"""The Provenance page's four charts as Vega-Lite JSON, over the fixture tables."""

import json

import altair

from rogue_reader import api, charts


def data(spec: dict) -> list[dict]:
    """Every datum of the spec."""
    return [row for rows in spec["datasets"].values() for row in rows]


def targets(spec: dict) -> list[dict]:
    return [json.loads(row["target"]) for row in data(spec)]


def test_spread_is_a_themed_heatmap_whose_cells_say_what_a_click_lists(client):
    body = client.get("/api/charts/spread").json()
    spec = body["spec"]
    assert spec["$schema"] == altair.SCHEMA_URL and len(spec["layer"]) == 2
    assert data(spec) and all(set(target) == {"source", "model"} for target in targets(spec))
    assert {"source": ["beta"], "model": ["(none)"]} in targets(spec)
    assert {"source": ["gamma"], "model": ["m1"]} in targets(spec)
    assert body["families"] == []
    assert "1 of 4 model values occur in more than one source" in body["note"]
    assert "(alpha, gamma)" in body["note"] and "A trajectory that names two models counts under each." in body["note"]
    assert spec["config"]["background"] == "transparent"
    dark = client.get("/api/charts/spread?mode=dark").json()["spec"]
    assert dark["config"]["axis"]["labelColor"] == charts.INK2["dark"]


def test_spread_follows_the_dimension_the_families_toggle_and_the_filters(client):
    harness = client.get("/api/charts/spread?by=harness").json()
    assert all(set(target) == {"source", "harness"} for target in targets(harness["spec"]))
    assert {"source": ["beta"], "harness": ["(none)"]} in targets(harness["spec"])
    assert "A trajectory that names two models" not in harness["note"]
    raw = client.get("/api/charts/spread?families=false").json()
    assert raw["families"] == [] and raw["spec"] is not None  # no spelling of the fixture merges
    assert len(data(raw["spec"])) == len(data(client.get("/api/charts/spread").json()["spec"]))
    narrowed = client.get("/api/charts/spread?source=alpha").json()
    assert all(target["source"] == ["alpha"] for target in targets(narrowed["spec"]))
    empty = client.get("/api/charts/spread?source=alpha&author=human").json()
    assert empty == {"spec": None, "note": api.EMPTY, "families": []}
    for bad in ["by=source", "mode=purple", "extra=x"]:
        assert client.get(f"/api/charts/spread?{bad}").status_code == 422, bad


def test_labels_are_stacked_bars_whose_segments_name_their_label_at_its_level(fake_load, client):
    body = client.get("/api/charts/labels").json()
    spec = body["spec"]
    assert spec["$schema"] == altair.SCHEMA_URL and spec["facet"]["column"]["field"] == "level"
    assert body["kinds"] == [
        {"source": "alpha", "label_kind": "test label"},
        {"source": "gamma", "label_kind": "no source module"},
    ]
    assert body["note"] == charts.LABELS_NOTE
    found = targets(spec)
    assert {"source": ["alpha"], "model": ["m2"], "step_label": ["attack"]} in found
    assert {"source": ["alpha"], "model": ["m2"], "trajectory_label": ["attack"]} in found
    assert {"source": ["alpha"], "model": ["m1"], "step_label": ["(none)"]} in found
    assert {"source": ["gamma"], "model": ["m4"], "trajectory_label": ["benign"]} in found
    unlabelled = [row for row in data(spec) if row["label"] == "unlabelled"]
    assert unlabelled and all(json.loads(row["target"])[row["level"]] == ["(none)"] for row in unlabelled)
    dark = client.get("/api/charts/labels?mode=dark").json()["spec"]
    assert dark["config"]["axis"]["labelColor"] == charts.INK2["dark"]
    raw = client.get("/api/charts/labels?families=false").json()
    assert len(data(raw["spec"])) == len(data(spec))
    none = client.get("/api/charts/labels?author=human").json()
    assert none == {"spec": None, "note": api.NO_LABELS, "kinds": []}


def test_within_offers_the_sources_with_two_pairs_and_charts_one(client):
    body = client.get("/api/charts/within").json()
    assert body["sources"] == [{"source": "alpha", "pairs": 3}, {"source": "gamma", "pairs": 2}]
    assert body["within"] == "alpha" and body["spec"]["$schema"] == altair.SCHEMA_URL
    assert body["spec"]["facet"]["column"]["field"] == "metric"
    found = targets(body["spec"])
    assert all(set(target) == {"source", "model", "harness"} for target in found)
    assert {"source": ["alpha"], "model": ["m2"], "harness": ["h1"]} in found
    assert body["note"].startswith("3 model and harness pairs, each with 1 to 1 of the 2 groups")
    assert "1 trajectories name two models" in body["note"]  # a2 names m2 and m3
    gamma = client.get("/api/charts/within?within=gamma").json()
    assert gamma["within"] == "gamma" and gamma["sources"] == body["sources"]
    assert all(target["source"] == ["gamma"] for target in targets(gamma["spec"]))
    assert "name two models" not in gamma["note"]
    assert client.get("/api/charts/within?within=beta").json()["within"] == "alpha"  # beta is not on offer
    none = client.get("/api/charts/within?author=human").json()
    assert none == {"sources": [], "within": None, "spec": None, "note": api.NO_PAIRS}
    dark = client.get("/api/charts/within?mode=dark").json()["spec"]
    assert dark["config"]["axis"]["labelColor"] == charts.INK2["dark"]
    assert client.get("/api/charts/within?mode=purple").status_code == 422


def test_classes_offer_the_sources_that_label_runs_and_chart_one_by_class(client):
    body = client.get("/api/charts/classes").json()
    assert body["sources"] == [
        {"source": "gamma", "attack": 2, "benign": 3, "unlabelled": 0},
        {"source": "alpha", "attack": 1, "benign": 1, "unlabelled": 0},
    ]  # beta labels no run; sources with attack and benign runs come first, then the larger
    assert body["within"] == "gamma" and body["spec"]["$schema"] == altair.SCHEMA_URL
    lengths, _ = body["spec"]["vconcat"]
    assert lengths["facet"]["column"]["field"] == "metric"
    assert all(set(target) == {"source", "trajectory_label"} for target in targets(body["spec"]))
    assert {"source": ["gamma"], "trajectory_label": ["attack"]} in targets(body["spec"])
    steps, chars = charts.METRICS
    medians = {(row["label"], row["metric"]): row["median"] for row in data(body["spec"]) if "metric" in row}
    assert medians[("attack", steps)] == 1 and medians[("benign", steps)] == 1
    assert medians[("attack", chars)] == 26 and medians[("benign", chars)] == 11
    ends = {(row["label"], row["word"]): round(row["share"], 3) for row in data(body["spec"]) if "word" in row}
    assert ends == {
        ("attack", "curl"): 0.5,
        ("attack", "rm"): 0.5,
        ("benign", "make"): 0.333,
        ("benign", "logrotate"): 0.333,
        ("benign", "ls"): 0.333,
    }  # the first word of each run's last command
    assert body["note"].startswith("Trajectories: attack 2 · benign 3. Dot: median trajectory")
    assert body["note"].endswith("a monitor can tell them apart without reading the commands.")
    alpha = client.get("/api/charts/classes?within=alpha").json()
    assert alpha["within"] == "alpha" and alpha["sources"] == body["sources"]
    assert all(target["source"] == ["alpha"] for target in targets(alpha["spec"]))
    assert client.get("/api/charts/classes?within=beta").json()["within"] == "gamma"  # beta is not on offer
    none = client.get("/api/charts/classes?author=human").json()
    assert none == {"sources": [], "within": None, "spec": None, "note": api.NO_CLASSES}
    dark = client.get("/api/charts/classes?mode=dark").json()["spec"]
    assert dark["config"]["axis"]["labelColor"] == charts.INK2["dark"]
    for bad in ["mode=purple", "within=" + "s" * 201, "extra=x"]:
        assert client.get(f"/api/charts/classes?{bad}").status_code == 422, bad


def test_classes_chart_a_source_whose_one_model_and_harness_the_within_chart_leaves_out(client):
    assert client.get("/api/charts/within?source=gamma&model=m4").json()["note"] == api.NO_PAIRS
    body = client.get("/api/charts/classes?source=gamma&model=m4").json()
    assert body["sources"] == [{"source": "gamma", "attack": 1, "benign": 2, "unlabelled": 0}]
    assert body["within"] == "gamma" and body["spec"] is not None


def test_classes_keep_unlabelled_runs_apart_from_benign(mixed_client):
    body = mixed_client.get("/api/charts/classes").json()
    assert body["sources"] == [{"source": "mixed", "attack": 1, "benign": 1, "unlabelled": 1}]  # the pool labels none
    steps = {row["label"]: row["median"] for row in data(body["spec"]) if row.get("metric") == "steps per trajectory"}
    assert steps == {"attack": 2, "benign": 3, "unlabelled": 2}
    assert {"source": ["mixed"], "trajectory_label": ["(none)"]} in targets(body["spec"])
    ends = {(row["label"], row["word"]) for row in data(body["spec"]) if "word" in row}
    assert ends == {("attack", "curl"), ("benign", "make"), ("unlabelled", "curl")}
    bars = body["spec"]["vconcat"][1]["layer"][0]["encoding"]["color"]["scale"]
    assert bars == {"domain": list(charts.LABELS), "range": [*charts.SLOTS["light"][::-1], charts.MUTED]}
    assert body["note"].startswith("Trajectories: attack 1 · benign 1 · unlabelled 1.")
