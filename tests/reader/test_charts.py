import json

import pandas as pd
import pytest

from rogue_reader import charts
from rogue_reader.data import NONE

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
]
SPREAD = pd.DataFrame({"model": ["m"], "source": "s", "commands": 1, "trajectories": 1, "harnesses": "h"})


def test_families_merge_spellings_of_one_model_only():
    names = charts.families(SPELLINGS)
    assert {names[model] for model in OPUS} == {"claude-opus-4-6"}
    assert names["gpt-5-mini-2025-08-07"] == "gpt-5-mini"  # the shortest spelling names the family
    assert names["glm-5@z-ai"] == "glm-5"  # even when more common, a provider suffix never names a family
    assert len({names["MiniMax-M2/M2.1"], names["minimax-m2.1@minimax"], names["opus"]}) == 3
    assert charts.family("moonshotai/Kimi-K2-Instruct-0905@together_ai") == "kimi-k2-instruct-0905"
    assert charts.family("accounts/fireworks/models/glm-4p6@fireworks_ai") == "glm-4-6"


def test_grouping_sums_counts_and_keeps_the_spellings():
    frame = pd.DataFrame(
        {"model": OPUS[:2] + [NONE], "source": "s", "commands": [5, 6, 7], "trajectories": [2, 3, 4]}
    ).assign(harnesses=["a", "a, b", NONE])
    grouped = charts.grouped(frame, charts.families(SPELLINGS), ["model", "source"], ["commands", "trajectories"])
    row = grouped.set_index("model").loc["claude-opus-4-6"]
    assert row[["trajectories", "harnesses", "spellings"]].tolist() == [5, "a, b", "claude-opus-4-6, claude-opus-4.6"]


def test_a_clicked_mark_becomes_rail_filters():
    point = {"source": "s", "model": "claude-opus-4-6"}
    assert charts.target(point, charts.families(SPELLINGS)) == {"source": ["s"], "model": OPUS}
    assert charts.target(point, {}) == {"source": ["s"], "model": ["claude-opus-4-6"]}
    unit = {"unit": "x", "source": "s", "model": NONE, "harness": "h"}
    assert charts.target(unit, {}) == {"source": ["s"], "model": [NONE], "harness": ["h"]}
    segment = {"source": "s", "model": "m", "level": "step_label", "label": "unlabelled"}
    assert charts.target(segment, {}) == {"source": ["s"], "model": ["m"], "step_label": [NONE]}
    segment |= {"level": "trajectory_label", "label": "attack"}
    assert charts.target(segment, {}) == {"source": ["s"], "model": ["m"], "trajectory_label": ["attack"]}


def test_targets_add_each_rows_filters_as_json_and_leave_the_rest_alone():
    frame = pd.DataFrame(
        {"model": OPUS[:2] + [NONE], "source": ["s1", "s2", "s1"], "commands": [5, 6, 7], "trajectories": [2, 3, 4]}
    )
    names = charts.families(SPELLINGS)
    with_targets = charts.targets(frame, names)
    assert with_targets.columns.tolist() == [*frame.columns, "target"]
    assert with_targets.drop(columns="target").equals(frame)
    parsed = [json.loads(value) for value in with_targets["target"]]
    assert parsed[0] == {"source": ["s1"], "model": OPUS} and parsed[2] == {"source": ["s1"], "model": [NONE]}


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_themed_paints_the_chrome_in_the_pages_ink_on_a_see_through_background(mode):
    config = charts.themed(charts.spread(SPREAD, "model", mode), mode).to_dict()["config"]
    assert config["background"] == "transparent" and config["font"] == charts.SANS
    assert config["axis"]["labelColor"] == charts.INK2[mode] and config["axis"]["titleColor"] == charts.INK[mode]
    assert (config["axis"]["gridColor"], config["axis"]["domainColor"]) == (charts.HAIR[mode], charts.AXIS[mode])
    assert config["legend"]["labelColor"] == charts.INK2[mode] and config["header"]["titleColor"] == charts.INK[mode]
    assert config["view"]["stroke"] is None


def test_spread_note_counts_reach_and_names_the_mixing_sources_when_few():
    frame = pd.DataFrame(
        {"model": ["a", "a", "b", NONE], "source": ["s1", "s2", "s2", "s3"], "trajectories": 1, "commands": 1}
    )
    note = charts.spread_note(frame, "model")
    assert note.startswith(
        "1 of 2 model values occur in more than one source, and 1 of 2 sources hold more than one (s2);"
    )
    assert note.endswith("the row's label gives their number. A trajectory that names two models counts under each.")
    many = pd.DataFrame({"model": ["a", "b"] * 6, "source": [f"s{i}" for i in range(6) for _ in (0, 1)]})
    unlisted = charts.spread_note(many.assign(trajectories=1, commands=1), "model")
    assert "6 of 6 sources hold more than one;" in unlisted  # past five, the sources are not listed
    harness = charts.spread_note(frame.rename(columns={"model": "harness"}), "harness")
    assert "harness values" in harness and "two models" not in harness
    assert charts.spread_note(frame.iloc[3:], "model").startswith("A cell is the share")  # only (none): no reach


def test_within_note_counts_pairs_groups_and_split_trajectories():
    shown = pd.DataFrame({"groups": [2, 5], "split": [0, 0]})
    note = charts.within_note(shown, 7)
    assert note.startswith(
        "2 model and harness pairs, each with 2 to 5 of the 7 groups (the split key on the source card)"
    )
    assert note.endswith("Dot: median trajectory; bar: middle half; log scale; raw model spellings.")
    split = charts.within_note(shown.assign(split=[3, 1200]), 7)
    assert split.endswith(" 1,200 trajectories name two models and count once per model, with its commands only.")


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
    cells = charts.spread(SPREAD, "model", mode).to_dict()["layer"][1]
    assert cells["encoding"]["color"]["scale"]["range"] == list(charts.RAMP[mode])
    assert "stroke" not in cells["mark"]  # a see-through gap separates the cells, so a theme switch cannot outline them


def test_auroc_ticks_fall_every_tenth_from_the_axis_low_end():
    assert charts.tenths(0.5) == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert charts.tenths(0.45) == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # a lower bound below 0.5 adds no crowded tick
    assert charts.tenths(0.3) == [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def test_slices_set_arm_a_against_arm_b_per_slice_and_b_minus_a_with_its_interval_beside_them():
    frame = pd.DataFrame(
        {
            "row": ["all positives (40)", "sudo_edit (20)", "(no family named) (2)"],
            "auroc_a": [0.6, 0.55, 0.4],
            "auroc_b": [0.9, 0.95, 0.7],
            "auroc_diff": [0.3, 0.4, 0.3],
            "auroc_lo": [0.2, 0.25, -0.1],
            "auroc_hi": [0.4, 0.5, 0.6],
            "tpr_a": [0.1, 0.2, None],  # no TPR at the rate: no dot and no interval
            "tpr_b": [0.4, 0.5, None],
            "tpr_diff": [0.3, 0.3, None],
            "tpr_lo": [0.1, 0.05, None],
            "tpr_hi": [0.5, 0.55, None],
        }
    )
    auroc, tpr = charts.slices(frame, "dark", "TPR at 1% FPR").to_dict()["vconcat"]
    for line, metric, title in ((auroc, "auroc", "AUROC"), (tpr, "tpr", "TPR at 1% FPR")):
        arms, gap = line["hconcat"]
        rule, a, b = arms["layer"]
        assert [layer["mark"]["type"] for layer in arms["layer"]] == ["rule", "point", "circle"]
        assert (rule["encoding"]["x"]["field"], rule["encoding"]["x2"]["field"]) == (f"{metric}_a", f"{metric}_b")
        assert a["encoding"]["x"]["title"] == title and a["mark"]["color"] == charts.MUTED  # A hollow and gray
        assert b["mark"]["color"] == charts.SLOTS["dark"][0]
        assert a["encoding"]["y"]["sort"] == list(frame["row"]) and a["encoding"]["y"]["axis"] == {"labelLimit": 440}
        zero, span, diff = gap["layer"]
        assert zero["encoding"]["x"]["title"] == f"{title}: B minus A" and zero["mark"]["strokeDash"] == [3, 2]
        assert (span["encoding"]["x"]["field"], span["encoding"]["x2"]["field"]) == (f"{metric}_lo", f"{metric}_hi")
        assert diff["encoding"]["x"]["field"] == f"{metric}_diff" and diff["mark"]["color"] == charts.INK["dark"]
        assert span["encoding"]["y"]["sort"] == list(frame["row"])  # the same rows as the arms beside them
        assert span["encoding"]["y"]["axis"] is None  # the slices are named once, on the left
    assert auroc["hconcat"][0]["layer"][1]["encoding"]["x"]["scale"]["domain"] == [0.4, 1.0]  # to the lowest AUROC
    assert tpr["hconcat"][0]["layer"][1]["encoding"]["x"]["scale"]["domain"] == [0, 1]
