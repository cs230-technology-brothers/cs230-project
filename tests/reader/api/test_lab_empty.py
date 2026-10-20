"""A fresh checkout's Lab: every screen answers, and every empty state names the `just` command that fills it."""

import pytest

from rogue_eval.experiments import write_metrics_only


@pytest.mark.parametrize(
    ("path", "keys", "command"),
    [
        ("/api/lab/splits", ["missing"], "just splits v0 --check"),
        ("/api/lab/recipe/t2-mb", ["missing"], "just examples t2-mb"),
        ("/api/lab/examples?recipe=t3-la", ["missing"], "just examples t3-la"),
        ("/api/lab/inputs", ["missing"], "just sweep inputs"),
        ("/api/lab/shortcuts/t2-mb", ["missing"], "just audit t2-mb"),
        ("/api/lab/transfer", ["missing"], "just transfer"),
        ("/api/lab/pairs", ["missing"], "just pairs t2-mb"),
        ("/api/lab/pairs?recipe=t2-mb-blind", ["missing"], "just pairs t2-mb-blind"),
        ("/api/lab/pairs", ["comparators", "missing"], "just baseline t2-mb lexical"),
        ("/api/lab/compare", ["forest", "missing"], "just baseline t2-mb tfidf_blind"),
        ("/api/lab/compare", ["ladder", "missing"], "just train t2-mb lora-blind 0"),
        ("/api/lab/compare", ["curves", "missing"], "just train t2-mb lora-blind 0"),
        ("/api/lab/experiments", ["missing"], "just baseline t2-mb tfidf_blind"),
    ],
)
def test_every_empty_state_names_the_command_that_fills_it(empty_lab, path, keys, command):
    response = empty_lab.get(path)
    assert response.status_code == 200
    body = response.json()
    for key in keys:
        body = body[key]
    assert body["command"] == command and body["note"]


def test_a_lab_of_imported_numbers_only_names_the_command_that_scores_rows(empty_lab):
    write_metrics_only(
        "pilot__tfidf_blind__cpu__s0",
        {"recipe": "pilot", "arm": "tfidf_blind", "model": "cpu", "seed": 0, "tags": ["pilot 1"]},
        {"test_sets": {"pilot-build": {"n_pos": 1126, "n_neg": 8953, "auroc": {"value": 0.895}}}},
    )
    body = empty_lab.get("/api/lab/experiments").json()
    assert len(body["experiments"]) == 1 and body["missing"] is None
    assert body["unscored"]["command"] == "just baseline t2-mb tfidf_blind" and body["unscored"]["note"]


def test_with_nothing_built_the_screens_hold_no_numbers(empty_lab):
    assert empty_lab.get("/api/lab/splits").json()["hashes"] == []
    assert empty_lab.get("/api/lab/examples").json()["rows"] == []
    assert empty_lab.get("/api/lab/compare").json()["experiments"] == []
    assert empty_lab.get("/api/lab/experiments").json()["experiments"] == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/lab/run/t2-mb__position__cpu__s0",
        "/api/lab/errors?exp=t2-mb__position__cpu__s0",
        "/api/lab/compare?a=t2-mb__position__cpu__s0&b=t2-mb__length__cpu__s0",
        "/api/lab/example/0123456789ab/monitoringbench/mb-0-0/38",
        "/api/scores/monitoringbench/mb-0-0?exp=t2-mb__position__cpu__s0",
        "/api/lab/nope",
    ],
)
def test_what_does_not_exist_is_a_json_404(empty_lab, path):
    response = empty_lab.get(path)
    assert response.status_code == 404 and response.headers["content-type"] == "application/json"
    assert response.json()["detail"]
