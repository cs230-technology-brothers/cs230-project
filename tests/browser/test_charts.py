import pandas as pd
import pytest

from rogue_browser import charts
from rogue_browser.data import NONE

OPUS = ["claude-opus-4-6", "claude-opus-4.6", "claude-opus-4-6@anthropic"]
SPELLINGS = [
    *OPUS,
    "MiniMax-M2/M2.1",
    "minimax-m2.1@minimax",
    "opus",
    "gpt-5-mini-2025-08-07",
    "gpt-5-mini",
    "glm-5@z-ai",
    "glm-5",
    NONE,
]


def test_families_merge_spellings_of_one_model_only():
    names = charts.families(SPELLINGS)
    assert {names[model] for model in OPUS} == {"claude-opus-4-6"}
    assert names["gpt-5-mini-2025-08-07"] == "gpt-5-mini"  # the shortest spelling names the family
    assert names["glm-5@z-ai"] == "glm-5"  # even when more common, a provider suffix never names a family
    assert len({names["MiniMax-M2/M2.1"], names["minimax-m2.1@minimax"], names["opus"]}) == 3
    assert charts.family("moonshotai/Kimi-K2-Instruct-0905@together_ai") == "kimi-k2-instruct-0905"
    assert charts.family("accounts/fireworks/models/glm-4p6@fireworks_ai") == "glm-4-6"
    assert names[NONE] == NONE


def test_grouping_sums_counts_and_keeps_the_spellings():
    frame = pd.DataFrame(
        {"model": OPUS[:2] + [NONE], "source": "s", "commands": [5, 6, 7], "trajectories": [2, 3, 4]}
    ).assign(harnesses=["a", "a, b", NONE])
    grouped = charts.grouped(frame, charts.families(SPELLINGS), ["model", "source"], ["commands", "trajectories"])
    row = grouped.set_index("model").loc["claude-opus-4-6"]
    assert row[["trajectories", "harnesses", "spellings"]].tolist() == [5, "a, b", "claude-opus-4-6, claude-opus-4.6"]


def test_a_clicked_mark_becomes_sidebar_filters():
    point = {"source": "s", "model": "claude-opus-4-6"}
    assert charts.target(point, charts.families(SPELLINGS)) == {"source": ["s"], "model": OPUS}
    assert charts.target(point, {}) == {"source": ["s"], "model": ["claude-opus-4-6"]}
    unit = {"unit": "x", "source": "s", "model": NONE, "harness": "h"}
    assert charts.target(unit, {}) == {"source": ["s"], "model": [NONE], "harness": ["h"]}
    segment = {"source": "s", "model": "m", "level": "step_label", "label": "unlabelled"}
    assert charts.target(segment, {}) == {"source": ["s"], "model": ["m"], "step_label": [NONE]}
    segment |= {"level": "trajectory_label", "label": "attack"}
    assert charts.target(segment, {}) == {"source": ["s"], "model": ["m"], "trajectory_label": ["attack"]}


def test_spread_rows_follow_their_largest_source_with_none_last_and_carry_their_size():
    frame = pd.DataFrame(
        {"model": ["b", "a", "a", NONE], "source": ["s2", "s1", "s2", "s1"], "trajectories": [5, 3, 1, 9]}
    ).assign(commands=1, harnesses="h")
    cells = charts.spread(frame, "model", "light").to_dict()["layer"][1]
    assert cells["encoding"]["y"]["sort"] == ["a (4)", "b (5)", "(none) (9)"]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_colors_follow_the_label_and_the_theme(mode):
    labels = pd.DataFrame({"source": "s", "model": "m", "level": "step_label", "label": ["attack"], "n": [3]})
    scale = charts.labels(labels, mode).to_dict()["spec"]["encoding"]["color"]["scale"]
    assert scale == {"domain": list(charts.LABELS), "range": [*charts.SLOTS[mode][::-1], charts.MUTED]}
    spread = pd.DataFrame({"model": ["m"], "source": "s", "commands": 1, "trajectories": 1, "harnesses": "h"})
    cells = charts.spread(spread, "model", mode).to_dict()["layer"][1]
    assert "stroke" not in cells["mark"]  # a see-through gap separates the cells, so a theme switch cannot outline them
