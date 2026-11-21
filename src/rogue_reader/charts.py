"""Charts for the Provenance page: pure functions from Store frames to Altair charts, colored for a light or dark
page."""

import json
import re
from typing import Literal

import altair as alt
import pandas as pd

from rogue_reader.data import FILTERS, NONE

# The dataviz reference palette, validated against the page's surfaces (#fcfcfb light, #1a1a19 dark); the chrome
# colors are the page's own tokens (reader.css), so a chart sits on the page like its text does.
SLOTS = {"light": ("#2a78d6", "#eb6834"), "dark": ("#3987e5", "#d95926")}  # categorical slots 1 and 2
RAMP = {  # one blue from faint to strong: light to dark on a light page, dark to light on a dark one
    "light": ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"),
    "dark": ("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"),
}
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}  # --surface: ring around dots, gap between stacked segments
INK = {"light": "#0b0b0b", "dark": "#ffffff"}  # --ink: titles and headers
INK2 = {"light": "#52514e", "dark": "#c3c2b7"}  # --ink-2: axis and legend labels
HAIR = {"light": "#e1e0d9", "dark": "#2c2c2a"}  # --hair: grid lines
AXIS = {"light": "#c3c2b7", "dark": "#383835"}  # --axis: axis lines and ticks
SANS = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MUTED = "#898781"  # unlabelled, in both modes: the neutral, never a series hue
LABELS = ("attack", "benign", "unlabelled")
LEVELS = ("trajectory_label", "step_label")
LABELS_NOTE = (
    "trajectory_label splits a row's trajectories, counted in its label, and step_label its commands; gray is "
    "unlabelled (NULL), never benign. [both] marks attack and benign at one level: the only contrasts inside one "
    "source and model."
)
METRICS = {"steps per trajectory": "steps", "characters per command (median of each trajectory)": "chars"}
NAMES = alt.Axis(labelLimit=440)  # the longest row, a labels row with its count and [both], is about 65 characters
GAP = alt.Scale(paddingInner=0.1)  # a see-through gap between heatmap cells, whatever the page's theme
TICKS = [base * 10**power for power in range(6) for base in (1, 2, 5)]  # 1, 2, 5, 10, 20, 50, ... on log axes
FACET = 180  # width of one facet, so a labels or within chart fits a 1280px window beside the filters rail


def tip(name: str, form: str = ",") -> alt.Tooltip:
    """A tooltip line for a number: a count by default, ".1%" for a share."""
    return alt.Tooltip(f"{name}:Q", format=form)


def family(model: str) -> str:
    """Lower case, without @provider or an org/ prefix, 4.6 and 4p6 as 4-6, without a trailing -YYYYMMDD date."""
    key = re.sub(r"^.*/", "", re.sub(r"@[^@]*$", "", model.lower()))
    return re.sub(r"-20\d\d-?\d\d-?\d\d$", "", re.sub(r"(\d)[.p](\d)", r"\1-\2", key))


def families(models: list[str]) -> dict[str, str]:
    """Each raw spelling to its family's name: its shortest spelling without an @provider, so a provider one source
    wrote is not pinned on another (the shortest of all when every spelling has one); among equals the first, as
    `models` come most common first."""
    spellings: dict[str, list[str]] = {}
    for model in models:
        spellings.setdefault(family(model), []).append(model)
    return {model: min(spellings[family(model)], key=lambda name: ("@" in name, len(name))) for model in models}


def union(values: pd.Series) -> str:
    return ", ".join(sorted({part for value in values for part in value.split(", ")}))


def grouped(frame: pd.DataFrame, names: dict[str, str], keys: list[str], counts: list[str]) -> pd.DataFrame:
    """Spellings merged into families with their counts summed, exact because no trajectory holds two spellings of
    one family; text columns become the union of their values, and `spellings` lists the raw names merged."""
    frame = frame.assign(spellings=frame["model"], model=frame["model"].map(lambda model: names.get(model, model)))
    texts = [name for name in frame.columns if name not in [*keys, *counts]]
    return frame.groupby(keys, as_index=False).agg(dict.fromkeys(counts, "sum") | dict.fromkeys(texts, union))


def target(point: dict[str, str], names: dict[str, str]) -> dict[str, list[str]]:
    """The rail filters that list what a clicked mark stands for: a family stands for every spelling in it, and a
    label segment for its label at its level, unlabelled as NONE."""
    chosen = {name: [value] for name, value in point.items() if name in FILTERS}
    if "model" in chosen:
        chosen["model"] = [raw for raw, name in names.items() if name == chosen["model"][0]] or chosen["model"]
    if point.get("level") in LEVELS:
        chosen[point["level"]] = [NONE if point["label"] == "unlabelled" else point["label"]]
    return chosen


def targets(frame: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Every row with `target`, its filters as a JSON string, so each mark drawn from it says what a click lists;
    applied after grouped(), so a family's target names its spellings, and before the chart builder."""
    return frame.assign(target=[json.dumps(target(row, names)) for row in frame.to_dict("records")])


def themed(chart: alt.TopLevelMixin, mode: str) -> alt.TopLevelMixin:
    """The chart's chrome in the page's ink on a see-through background, so it sits on the page in either theme."""
    return (
        chart.configure(background="transparent", font=SANS)
        .configure_axis(
            labelColor=INK2[mode],
            titleColor=INK[mode],
            gridColor=HAIR[mode],
            domainColor=AXIS[mode],
            tickColor=AXIS[mode],
        )
        .configure_legend(labelColor=INK2[mode], titleColor=INK[mode])
        .configure_header(labelColor=INK[mode], titleColor=INK[mode])
        .configure_view(stroke=None)
    )


def spread_note(frame: pd.DataFrame, dimension: str) -> str:
    """How far the dimension's values reach across sources, and what a cell of the spread chart is."""
    named = frame[frame[dimension] != NONE]
    reach = named.groupby(dimension)["source"].nunique()
    mixed = named.groupby("source")[dimension].nunique()
    mixing = mixed[mixed > 1].index.tolist()
    listed = f" ({', '.join(mixing)})" if 0 < len(mixing) <= 5 else ""
    note = (
        f"{(reach > 1).sum()} of {len(reach)} {dimension} values occur in more than one source, and "
        f"{len(mixing)} of {len(mixed)} sources hold more than one{listed}; any other comparison of {dimension} "
        "values is also a comparison of sources. "
        if len(reach)
        else ""
    )
    note += "A cell is the share of the row's trajectories from that source; the row's label gives their number."
    if dimension == "model":
        note += " A trajectory that names two models counts under each."
    return note


def within_note(shown: pd.DataFrame, groups: int) -> str:
    """How many of the source's groups each model and harness pair ran, and what the dot and the bar are."""
    note = (
        f"{len(shown)} model and harness pairs, each with {shown['groups'].min():,} to {shown['groups'].max():,} of "
        f"the {groups:,} groups (the split key on the source card): pairs that ran all {groups:,} groups ran the same "
        "tasks; pairs below that may differ. Dot: median trajectory; bar: middle half; log scale; raw model spellings."
    )
    if split := shown["split"].max():
        note += f" {split:,} trajectories name two models and count once per model, with its commands only."
    return note


def spread(frame: pd.DataFrame, dimension: str, mode: str) -> alt.LayerChart:
    """A row per value of the dimension, labelled with its trajectories, and a column per source; a cell is the share
    of the row's trajectories that come from the source. Rows follow their largest source, so values that live in one
    source form a staircase. The source axis is drawn at the top and again at the bottom of the tall grid."""
    total = frame.groupby(dimension)["trajectories"].transform("sum")
    frame = frame.assign(
        share=frame["trajectories"] / total, total=total, row=frame[dimension] + total.map(" ({:,})".format)
    )
    largest = frame.sort_values(["trajectories", "source"], ascending=[False, True]).drop_duplicates(dimension)
    largest = largest.assign(none=largest[dimension] == NONE)
    rows = largest.sort_values(["none", "source", "total", dimension], ascending=[True, True, False, True])["row"]
    tooltip = [dimension, "source", tip("share", ".1%"), tip("trajectories"), tip("total"), tip("commands")]
    tooltip += (["harnesses"] if dimension != "harness" else []) + (["spellings"] if "spellings" in frame else [])
    y = alt.Y("row:N", sort=rows.tolist(), title=None, axis=NAMES, scale=GAP)

    def x(orient: Literal["top", "bottom"]) -> alt.X:
        axis = alt.Axis(orient=orient, labelAngle=-60, labelLimit=200, labelOverlap=False)
        return alt.X("source:N", sort="ascending", title=None, axis=axis, scale=GAP)

    cells = (
        alt.Chart(frame, mark=alt.MarkDef("rect", cornerRadius=2, cursor="pointer"))
        .encode(
            x=x("top"),
            y=y,
            color=alt.Color(
                "share:Q",
                scale=alt.Scale(domain=[0, 1], range=list(RAMP[mode])),
                legend=alt.Legend(format="%", title="share of row", orient="top"),
            ),
            tooltip=tooltip,
        )
        .add_params(alt.selection_point(name="cell", fields=["source", dimension]))
    )
    bottom = alt.Chart(frame, mark=alt.MarkDef("rect", opacity=0)).encode(x=x("bottom"), y=y)
    return alt.layer(bottom, cells).resolve_axis(x="independent").properties(width=alt.Step(16), height=alt.Step(24))


def labels(frame: pd.DataFrame, mode: str) -> alt.FacetChart:
    """A 100% bar per source and model at each label level, labelled with its trajectories. Attack and benign keep
    their hues whatever is present, and unlabelled stays gray, never merged into benign; [both] marks rows with
    attack and benign at one level."""
    keys = ["source", "model", "level"]
    classes = frame[frame["label"] != "unlabelled"].groupby(keys)["label"].nunique()
    both = {key[:2] for key, count in classes.items() if count == 2}
    sizes = frame[frame["level"] == "trajectory_label"].groupby(["source", "model"])["n"].sum()
    pairs = zip(frame["source"], frame["model"], strict=True)
    frame = frame.assign(
        row=[
            f"{source} · {model} ({sizes.get((source, model), 0):,})" + (" [both]" if (source, model) in both else "")
            for source, model in pairs
        ],
        share=frame["n"] / frame.groupby(keys)["n"].transform("sum"),
        rank=frame["label"].map(LABELS.index),
    )
    tooltip = ["source", "model", "level", "label", tip("n"), tip("share", ".1%")]
    return (
        alt.Chart(frame, mark=alt.MarkDef("bar", size=16, stroke=SURFACE[mode], strokeWidth=2, cursor="pointer"))
        .encode(
            x=alt.X("n:Q", stack="normalize", title=None, axis=alt.Axis(format="%")),
            y=alt.Y("row:N", sort="ascending", title=None, axis=NAMES),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=list(LABELS), range=[SLOTS[mode][1], SLOTS[mode][0], MUTED]),
                legend=alt.Legend(orient="top", title=None),
            ),
            order=alt.Order("rank:Q"),
            tooltip=tooltip + (["spellings"] if "spellings" in frame else []),
        )
        .add_params(alt.selection_point(name="segment", fields=["source", "model", "level", "label"]))
        .properties(width=FACET, height=alt.Step(24))
        .facet(column=alt.Column("level:N", sort=list(LEVELS), title=None))
    )


def within(frame: pd.DataFrame, mode: str) -> alt.FacetChart:
    """A row per model and harness of one source: the median trajectory as a dot and the middle half as a bar, each
    metric on its own log axis, drawn at the bottom and again at the top. A click anywhere on a row picks it."""
    frame = frame.assign(unit=frame["model"] + " · " + frame["harness"])
    long = pd.concat(
        frame.assign(metric=name, p25=frame[f"{key}_p25"], median=frame[f"{key}_median"], p75=frame[f"{key}_p75"])
        for name, key in METRICS.items()
    )
    log = alt.Scale(type="log", nice=False, padding=8)
    tooltip = ["model", "harness", "metric", tip("median", ",.0f"), tip("p25", ",.0f"), tip("p75", ",.0f")]
    tooltip += [tip("trajectories"), tip("groups")]
    y = alt.Y("unit:N", sort="ascending", title=None, axis=NAMES)

    def x(field: str, orient: Literal["top", "bottom"] | None) -> alt.X:
        axis = alt.Axis(orient=orient, values=TICKS, format=",") if orient else None
        return alt.X(f"{field}:Q", scale=log, title=None, axis=axis)

    rule = alt.MarkDef("rule", strokeWidth=2, color=SLOTS[mode][0], opacity=0.45)
    dot = alt.MarkDef("circle", size=80, color=SLOTS[mode][0], opacity=1, stroke=SURFACE[mode], strokeWidth=2)
    top = alt.Chart(long, mark=alt.MarkDef("tick", opacity=0)).encode(x=x("median", "top"), y=y)
    bar = alt.Chart(long, mark=rule).encode(x=x("p25", "bottom"), x2="p75:Q", y=y, tooltip=tooltip)
    pick = alt.selection_point(name="unit", encodings=["y"], fields=["source", "model", "harness"], nearest=True)
    median = alt.Chart(long, mark=dot).encode(x=x("median", None), y=y, tooltip=tooltip).add_params(pick)
    return (
        alt.layer(top, bar, median)
        .resolve_axis(x="independent")
        .properties(width=FACET, height=alt.Step(24))
        .facet(column=alt.Column("metric:N", sort=list(METRICS), title=None))
        .resolve_scale(x="independent")
    )
