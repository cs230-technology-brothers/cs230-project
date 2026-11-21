"""The Provenance page's three charts as Vega-Lite JSON, over the fixture tables."""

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
