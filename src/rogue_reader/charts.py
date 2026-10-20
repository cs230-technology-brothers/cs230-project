"""Charts for the Provenance and Lab pages: pure functions from frames to Altair charts, colored for a light or dark
page. The Lab's builders (bars to paired below) take the frames rogue_reader.lab reshapes from the experiment files."""

import json
import math
import re
from typing import Any, Literal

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
ENDS = 10  # first words the class chart names; the other words add up to OTHER
OTHER = "(other)"
BLANK = "(blank)"  # the first word of a blank command
NAMES = alt.Axis(labelLimit=440)  # the longest row, a labels row with its count and [both], is about 65 characters
ARMS = alt.Axis(labelLimit=260, minExtent=200)  # a forest's arm labels, one width in every recipe's block
GAP = alt.Scale(paddingInner=0.1)  # a see-through gap between heatmap cells, whatever the page's theme
TICKS = [base * 10**power for power in range(6) for base in (1, 2, 5)]  # 1, 2, 5, 10, 20, 50, ... on log axes
FACET = 180  # width of one facet, so a labels or within chart fits a 1280px window beside the filters rail
# Lab: rule bands (pass below the warning line, warn up to the rule, fail at or above it) and the human-mark violet,
# from the proposal's palette; a hatch is an SVG pattern lab.js puts on the page, so an exploratory mark reads hatched.
FAIL = {"light": "#b3261e", "dark": "#f0705f"}
WARN = {"light": "#d69614", "dark": "#dca23a"}
PASS = {"light": "#2d7a4b", "dark": "#56b97c"}
MARK = {"light": "#4a3aa7", "dark": "#9085e9"}
HATCH = "url(#lab-hatch)"
WIDE = 2 * FACET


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


def classes_note(shown: pd.DataFrame, ends: pd.DataFrame) -> str:
    """How many trajectories of the source each class holds, and what the dot, the bar and the endings are."""
    counts = " · ".join(f"{label} {n:,}" for label, n in zip(shown["label"], shown["trajectories"], strict=True))
    words = ends.loc[ends["word"] != OTHER, "word"].nunique()
    note = (
        f"Trajectories: {counts}. Dot: median trajectory; bar: middle half; log scale. Endings: the first word of each "
        f"trajectory's last matching command, as a share of its class; the {words} words with the largest share in "
        "any class, the others as (other). Gray is unlabelled (NULL), never benign."
    )
    if {"attack", "benign"} <= set(shown["label"]):
        note += (
            " Where the classes differ in length or ending, a monitor can tell them apart without reading the commands."
        )
    return note


def quartiles(frame: pd.DataFrame) -> pd.DataFrame:
    """A row per metric of METRICS with its p25, median and p75, from the columns runs() and classes() name."""
    return pd.concat(
        frame.assign(metric=name, p25=frame[f"{key}_p25"], median=frame[f"{key}_median"], p75=frame[f"{key}_p75"])
        for name, key in METRICS.items()
    )


def endings(frame: pd.DataFrame, top: int = ENDS) -> pd.DataFrame:
    """The words that end the largest share of any class's trajectories, at most `top`, and the other words summed as
    OTHER; each row with its class's trajectories (total), its share of them, and `rank`, its place on the axis.
    Columns in: label, word ('' for a blank command), trajectories."""
    frame = frame.assign(word=frame["word"].replace("", BLANK))
    frame = frame.assign(share=frame["trajectories"] / frame.groupby("label")["trajectories"].transform("sum"))
    best = frame.groupby("word", as_index=False).agg(share=("share", "max"), n=("trajectories", "sum"))
    kept = best.sort_values(["share", "n", "word"], ascending=[False, False, True])["word"].head(top).tolist()
    rest = frame[~frame["word"].isin(kept)].groupby("label", as_index=False)["trajectories"].sum().assign(word=OTHER)
    parts = [frame[frame["word"].isin(kept)][["label", "word", "trajectories"]], *([rest] if len(rest) else [])]
    shown = pd.concat(parts, ignore_index=True)
    total = shown.groupby("label")["trajectories"].transform("sum")
    rank = {word: i for i, word in enumerate([*kept, OTHER])}
    return shown.assign(total=total, share=shown["trajectories"] / total, rank=shown["word"].map(rank))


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
    long = quartiles(frame)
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


def classes(frame: pd.DataFrame, ends: pd.DataFrame, mode: str) -> alt.VConcatChart:
    """One source's trajectories by trajectory_label. Above, per metric a row per class, labelled with its trajectories:
    the median trajectory as a dot and the middle half as a bar on a log axis, drawn as within() draws model and
    harness pairs; a see-through band under each row takes a click anywhere on it, since a selection cannot be lifted
    out of a facet in a concatenation. Below, how the runs end: a bar per class for each first word (endings()), its
    share of the class. Attack and benign keep their hues and unlabelled stays gray, as in labels()."""
    color = alt.Color(
        "label:N",
        scale=alt.Scale(domain=list(LABELS), range=[SLOTS[mode][1], SLOTS[mode][0], MUTED]),
        legend=alt.Legend(orient="top", title=None, symbolOpacity=1),  # not the faded bar's opacity
    )
    frame = frame.assign(row=frame["label"] + frame["trajectories"].map(" ({:,})".format))
    long = quartiles(frame)
    log = alt.Scale(type="log", nice=False, padding=8)
    tooltip = ["label", "metric", tip("median", ",.0f"), tip("p25", ",.0f"), tip("p75", ",.0f"), tip("trajectories")]
    y = alt.Y("row:N", sort=frame.sort_values("label", key=lambda s: s.map(LABELS.index))["row"].tolist(), title=None)

    def x(field: str, orient: Literal["top", "bottom"] | None) -> alt.X:
        axis = alt.Axis(orient=orient, values=TICKS, format=",") if orient else None
        return alt.X(f"{field}:Q", scale=log, title=None, axis=axis)

    band = alt.Chart(long, mark=alt.MarkDef("rect", fill="transparent", cursor="pointer")).encode(y=y)
    top = alt.Chart(long, mark=alt.MarkDef("tick", opacity=0)).encode(x=x("median", "top"), y=y)
    bar = alt.Chart(long, mark=alt.MarkDef("rule", strokeWidth=2, opacity=0.45)).encode(
        x=x("p25", "bottom"), x2="p75:Q", y=y, color=color, tooltip=tooltip
    )
    dot = alt.MarkDef("circle", size=80, opacity=1, stroke=SURFACE[mode], strokeWidth=2, cursor="pointer")
    median = alt.Chart(long, mark=dot).encode(x=x("median", None), y=y, color=color, tooltip=tooltip)
    lengths = (
        alt.layer(band, top, bar, median)
        .resolve_axis(x="independent")
        .properties(width=FACET, height=alt.Step(24))
        .facet(column=alt.Column("metric:N", sort=list(METRICS), title=None))
        .resolve_scale(x="independent")
    )
    words = ends.sort_values("rank").drop_duplicates("word")["word"].tolist()
    by_word: dict[str, Any] = {
        "y": alt.Y("word:N", sort=words, title=None, axis=alt.Axis(labelLimit=200)),
        "yOffset": alt.YOffset("label:N", sort=list(LABELS)),
    }
    share = alt.X("share:Q", title="share of the class's trajectories", axis=alt.Axis(format="%"))
    tips = ["word", "label", tip("trajectories"), tip("total"), tip("share", ".1%")]
    bars = mark("bar", ends, cornerRadiusEnd=2, cursor="pointer").encode(x=share, color=color, tooltip=tips, **by_word)
    text = mark("text", ends, align="left", dx=3, color=INK2[mode], fontSize=10).encode(
        x="share:Q", text=alt.Text("share:Q", format=".0%"), **by_word
    )
    named = alt.TitleParams("How the runs end", anchor="start", color=INK[mode], fontSize=12, fontWeight=600)
    bar_height = alt.Step(12, **{"for": "offset"})  # per class's bar; "for" is a Python keyword
    ending = alt.layer(bars, text).properties(width=WIDE, height=bar_height, title=named)
    return alt.vconcat(lengths, ending, spacing=18)


# Lab ----------------------------------------------------------------------------------------------------------------


def mark(kind: Any, data: Any = alt.Undefined, **props: Any) -> alt.Chart:
    """A chart of one mark, set through MarkDef like the charts above."""
    return alt.Chart(data, mark=alt.MarkDef(kind, **props))


def auroc_scale(values: pd.Series, top: float = 1.0) -> tuple[alt.Scale, float]:
    """An AUROC axis from 0.5, or lower when a value sits below it, to `top`, in steps of 0.05; and its low end."""
    low = min(0.5, math.floor(float(values.min()) * 20) / 20) if values.notna().any() else 0.5
    return alt.Scale(domain=[low, top], clamp=True, nice=False), low


def bars(frame: pd.DataFrame, label: str, value: str, mode: str, form: str = ".1%", title: str | None = None):
    """A horizontal bar per row, in the frame's order, its value printed at its end; shares by default."""
    y = alt.Y(f"{label}:N", sort=None, title=None, axis=NAMES)
    tooltip = [label, tip(value, form)]
    x = alt.X(f"{value}:Q", title=title, axis=alt.Axis(format=form))
    bar = mark("bar", frame, color=SLOTS[mode][0], size=14, cornerRadiusEnd=2).encode(x=x, y=y, tooltip=tooltip)
    text = mark("text", frame, align="left", dx=4, color=INK2[mode]).encode(
        x=f"{value}:Q", y=y, text=alt.Text(f"{value}:Q", format=form)
    )
    return alt.layer(bar, text).properties(width=WIDE, height=alt.Step(20))


def tenths(low: float) -> list[float]:
    """AUROC ticks every 0.1, from the first at or above the axis' low end to 1."""
    return [tick / 10 for tick in range(math.ceil(round(low * 10, 6)), 11)]


def _rule_bands(scale: alt.Scale, low: float, warn: float, rule: float, mode: str) -> list[alt.Chart]:
    """Washes behind an AUROC axis ticked every 0.1: below the warning line, up to the rule, and at or above it. Each
    is a mark of its own colour, so the layer's colour scale stays the data's."""
    spans = ((low, warn, PASS[mode]), (warn, rule, WARN[mode]), (rule, 1.0, FAIL[mode]))
    axis = alt.Axis(values=tenths(low), format=".1f")
    return [
        mark("rect", pd.DataFrame({"start": [start], "end": [end]}), opacity=0.1, color=color).encode(
            x=alt.X("start:Q", scale=scale, title="AUROC", axis=axis), x2="end:Q"
        )
        for start, end, color in spans
    ]


def _rule_line(value: float, label: str, color: str):
    line = pd.DataFrame({"x": [value], "label": [label]})
    rule = mark("rule", line, color=color, strokeDash=[3, 3]).encode(x="x:Q")
    text = mark("text", line, color=color, align="left", dx=3, dy=-4, baseline="bottom")
    return alt.layer(rule, text.encode(x="x:Q", y=alt.value(0), text="label:N"))


def shortcut_strip(frame: pd.DataFrame, mode: str, rule: float, warn: float = 0.6):
    """A row per probe or model on one test set: a dot at its AUROC (hollow when in-sample), its interval when it
    has one, over washes that turn red at the rule. Columns: row, kind (probe, model or source), auroc, lo, hi,
    in_sample, and optionally oof_auroc (a probe's out-of-fold value, in the tooltip)."""
    scale, low = auroc_scale(pd.concat([frame["auroc"], frame["lo"]]))
    y = alt.Y("row:N", sort=None, title=None, axis=NAMES)
    kinds = alt.Scale(domain=["probe", "model", "source"], range=[INK2[mode], SLOTS[mode][0], MUTED])
    color = alt.Color("kind:N", scale=kinds, legend=alt.Legend(orient="top", title=None))
    tooltip = ["row", "kind", tip("auroc", ".3f"), tip("lo", ".3f"), tip("hi", ".3f"), "in_sample"]
    tooltip += [tip("oof_auroc", ".3f")] if "oof_auroc" in frame else []
    framed = frame.assign(base=low)
    inside = framed["in_sample"].astype(bool)
    spans = framed[framed["lo"].notna() & framed["hi"].notna()]
    dot: dict[str, Any] = {"x": "auroc:Q", "y": y, "color": color, "tooltip": tooltip}
    layers = [
        *_rule_bands(scale, low, warn, rule, mode),
        mark("rule", framed, color=HAIR[mode]).encode(x=alt.X("base:Q", scale=scale), x2="auroc:Q", y=y),
        mark("rule", spans, strokeWidth=2, color=INK[mode]).encode(x="lo:Q", x2="hi:Q", y=y),
        mark("circle", framed[~inside], size=70, opacity=1).encode(**dot),
        mark("point", framed[inside], size=70, strokeWidth=1.6).encode(**dot),
        mark("text", framed, align="left", dx=8, color=INK[mode]).encode(
            x="auroc:Q", y=y, text=alt.Text("auroc:Q", format=".3f")
        ),
        _rule_line(rule, f"{rule:g} rule", FAIL[mode]),
    ]
    return alt.layer(*layers).properties(width=WIDE, height=alt.Step(20))


def heat(frame: pd.DataFrame, row: str, column: str, mode: str, rule: float | None = None, outline: str | None = None):
    """An AUROC table as a heatmap: blue deepens from 0.5 to 1, each cell printed; cells at or above the rule get a red
    ring, and rows flagged in the `outline` column (within-source cells) a dashed ink one. Absent cells stay empty."""
    # what follows " · " in a column label (a unit, a pack's variant) goes on a second line; Vega draws extra lines
    # downward, so the labels rise one line to clear the cells. Columns are as wide as their longest label line (about
    # 6 px a character) so neighbours never touch.
    lines = frame[column].astype(str).str.split(" · ")
    two_lines = bool((lines.str.len() > 1).any())
    longest = int(lines.map(lambda parts: max(map(len, parts))).max())
    split = "split(datum.label, ' · ')"
    axis = alt.Axis(orient="top", labelAngle=0, labelLimit=160, labelExpr=split, labelPadding=14 if two_lines else 2)
    x = alt.X(f"{column}:N", sort=None, title=None, axis=axis)
    cell: dict[str, Any] = {"x": x, "y": alt.Y(f"{row}:N", sort=None, title=None, axis=NAMES)}
    ramp = alt.Scale(domain=[0.5, 1.0], range=[RAMP[mode][0], RAMP[mode][-1]], clamp=True)
    tooltip = [row, column, tip("auroc", ".3f")] + [name for name in ("n_pos", "n_neg", "unit") if name in frame]
    legend = alt.Legend(orient="top", title="AUROC", format=".2f")
    ink = alt.when(alt.datum.auroc >= 0.8).then(alt.value(SURFACE[mode])).otherwise(alt.value(INK[mode]))
    layers = [
        mark("rect", frame, cornerRadius=2).encode(
            **cell, color=alt.Color("auroc:Q", scale=ramp, legend=legend), tooltip=tooltip
        ),
        mark("text", frame, fontSize=11).encode(**cell, text=alt.Text("auroc:Q", format=".2f"), color=ink),
    ]
    if rule is not None:
        ring = mark("rect", frame, filled=False, stroke=FAIL[mode], strokeWidth=2).encode(**cell)
        layers.append(ring.transform_filter(alt.datum.auroc >= rule))
    if outline:
        ring = mark("rect", frame, filled=False, stroke=INK[mode], strokeWidth=1.5, strokeDash=[3, 2]).encode(**cell)
        layers.append(ring.transform_filter(alt.datum[outline]))
    return alt.layer(*layers).properties(width=alt.Step(max(76, 6 * longest + 16)), height=alt.Step(28))


def step_buckets(frame: pd.DataFrame, mode: str):
    """Grouped bars: the share of each class's steps in each step bucket, positives first and orange, the negatives
    gray (MonitoringBench's pre-attack steps are unlabelled, never benign). Columns: bucket, group, n, share."""
    groups = list(dict.fromkeys(frame["group"]))
    colors = alt.Scale(domain=groups, range=[SLOTS[mode][1], MUTED])
    enc: dict[str, Any] = {
        "x": alt.X("bucket:N", sort=None, title="step bucket in the run", axis=alt.Axis(labelAngle=0)),
        "xOffset": alt.XOffset("group:N", sort=groups),
        "y": alt.Y("share:Q", title="share of the class", axis=alt.Axis(format="%")),
        "color": alt.Color("group:N", scale=colors, legend=alt.Legend(orient="top", title=None)),
        "tooltip": ["bucket", "group", tip("n"), tip("share", ".1%")],
    }
    bar = mark("bar", frame, cornerRadiusEnd=2).encode(**enc)
    text = mark("text", frame, dy=-4, color=INK2[mode], fontSize=10).encode(
        **enc, text=alt.Text("share:Q", format=".0%")
    )
    return alt.layer(bar, text).properties(width=WIDE, height=160)


def score_hist(frame: pd.DataFrame, mode: str, title: str, rule_at: float | None = None):
    """Overlaid histograms of each class's scores as shares of the class, positives orange, with a dashed line at
    the operating point. Columns: start, end, label, share, n."""
    groups = list(dict.fromkeys(frame["label"]))
    colors = alt.Scale(domain=groups, range=[SLOTS[mode][1], MUTED])
    histogram = mark("bar", frame, opacity=0.6, binSpacing=0).encode(
        x=alt.X("start:Q", title=title),
        x2="end:Q",
        y=alt.Y("share:Q", stack=None, title="share of the class", axis=alt.Axis(format="%")),
        color=alt.Color("label:N", scale=colors, legend=alt.Legend(orient="top", title=None)),
        tooltip=["label", tip("start", ".3f"), tip("end", ".3f"), tip("n"), tip("share", ".1%")],
    )
    layers: list[Any] = [histogram]
    if rule_at is not None:
        layers.append(_rule_line(rule_at, "threshold", INK[mode]))
    return alt.layer(*layers).properties(width=WIDE + 120, height=160)


def ladder(frame: pd.DataFrame, mode: str):
    """AUROC by model size on a log axis: a dot per size with its bar (one seed's interval, or the range over seeds),
    hollow when one seed made it. Columns: model, params (billions), value, lo, hi, bar, seeds, exploratory."""
    x = alt.X("params:Q", scale=alt.Scale(type="log", padding=16), title="parameters (billions)")
    y = alt.Y("value:Q", scale=alt.Scale(zero=False), title="AUROC")
    tooltip = ["model", tip("value", ".3f"), tip("lo", ".3f"), tip("hi", ".3f"), "bar:N", "seeds"]
    one = frame["exploratory"].astype(bool)
    layers = [
        mark("line", frame, color=AXIS[mode]).encode(x=x, y=y),
        mark("rule", frame, strokeWidth=2, color=INK2[mode]).encode(x=x, y="lo:Q", y2="hi:Q"),
        mark("circle", frame[~one], size=70, color=SLOTS[mode][0], opacity=1).encode(x=x, y=y, tooltip=tooltip),
        mark("point", frame[one], size=70, color=MUTED, strokeWidth=1.6).encode(x=x, y=y, tooltip=tooltip),
        mark("text", frame, dy=-12, color=INK2[mode]).encode(x=x, y=y, text="model:N"),
    ]
    return alt.layer(*layers).properties(width=FACET + 40, height=160)


def curve(
    frame: pd.DataFrame,
    x: str,
    y: str,
    mode: str,
    color: str | None = None,
    facet: str | None = None,
    x_type: str = "Q",
    x_sort: list[Any] | None = None,
    titles: tuple[str | None, str | None] = (None, None),
):
    """Lines with their points: a learning curve, one line per experiment, or the input sweep's AUROC by history
    length (an ordinal x in `x_sort` order) with, under `facet`, a panel per test set; lo and hi columns, when present,
    draw each point's interval."""
    palette = [MUTED, SLOTS[mode][0], MARK[mode], INK2[mode]]
    enc: dict[str, Any] = {
        "x": alt.X(f"{x}:{x_type}", title=titles[0], axis=alt.Axis(labelAngle=0), sort=x_sort or alt.Undefined),
        "y": alt.Y(f"{y}:Q", title=titles[1], scale=alt.Scale(zero=False)),
    }
    if color:
        legend = alt.Legend(orient="top")
        enc["color"] = alt.Color(f"{color}:N", sort=None, scale=alt.Scale(range=palette), legend=legend)
    tooltip = [name for name in (x, y, color, "lo", "hi", "exp_id") if name and name in frame]
    layers = [mark("line", point=True, strokeWidth=1.6).encode(**enc, tooltip=tooltip)]
    if {"lo", "hi"} <= set(frame.columns):
        spans: dict[str, Any] = {"x": enc["x"], "y": alt.Y("lo:Q"), "y2": "hi:Q"}
        spans |= {"color": enc["color"]} if color else {}
        layers.insert(0, mark("rule", opacity=0.5).encode(**spans))
    chart = alt.layer(*layers, data=frame).properties(width=FACET + 60, height=160)
    return chart.facet(column=alt.Column(f"{facet}:N", title=None)) if facet else chart


def forest(frame: pd.DataFrame, mode: str, title: str = "AUROC", chance: float | None = 0.5):
    """Arms against test sets, a block per recipe (titled, in the frame's order) with a panel per test set it scored:
    per panel a row per arm with a dot per seed, the mean, and its bar (one seed's grouped-bootstrap interval, or the
    range over seeds); a single-seed row is hatched and hollow (exploratory). Every block shares the x scale, titled
    for the metric, with a dashed line at chance when the metric has one, and its row labels' width, so the panels
    line up. Long frame: kind ("summary" or "seed"), recipe, row, panel, value, lo, hi, bar, seeds, exploratory."""
    summary = frame[frame["kind"] == "summary"]
    scale, _ = auroc_scale(pd.concat([summary["value"], summary["lo"]]))
    header = alt.Header(labelLimit=220, labelAlign="left", labelAnchor="start")
    x = alt.X("value:Q", scale=scale, title=title)
    tooltip = ["recipe", "row", "panel", tip("value", ".3f"), tip("lo", ".3f"), tip("hi", ".3f"), "bar:N", "seeds"]
    is_summary, one = alt.datum.kind == "summary", alt.datum.exploratory
    hatched = mark("bar", size=9, fill=HATCH, stroke=MUTED, strokeDash=[2, 2], strokeWidth=1)
    chance_line = mark("rule", color=AXIS[mode], strokeDash=[2, 2]).encode(x=alt.datum(chance, scale=scale))
    blocks = []
    for recipe in dict.fromkeys(summary["recipe"]):
        mine = summary[summary["recipe"] == recipe]
        y = alt.Y("row:N", sort=list(dict.fromkeys(mine["row"])), title=None, axis=ARMS)
        dot: dict[str, Any] = {"x": x, "y": y, "tooltip": tooltip}
        span: dict[str, Any] = {"x": alt.X("lo:Q", scale=scale), "x2": "hi:Q", "y": y}
        layers = [
            *([chance_line] if chance is not None else []),
            mark("rule", strokeWidth=2, color=INK2[mode]).encode(**span).transform_filter(is_summary & ~one),
            hatched.encode(**span).transform_filter(is_summary & one),
            mark("circle", size=20, color=MUTED, opacity=0.9).encode(**dot).transform_filter(alt.datum.kind == "seed"),
            mark("circle", size=64, color=SLOTS[mode][0], opacity=1).encode(**dot).transform_filter(is_summary & ~one),
            mark("point", size=64, color=MUTED, strokeWidth=1.6).encode(**dot).transform_filter(is_summary & one),
            mark("text", align="left", dx=8, dy=-7, color=INK2[mode], fontSize=10)
            .encode(x=dot["x"], y=y, text=alt.Text("value:Q", format=".3f"))
            .transform_filter(is_summary),
        ]
        panels = list(dict.fromkeys(mine["panel"]))
        block = alt.layer(*layers, data=frame[frame["recipe"] == recipe]).properties(width=FACET, height=alt.Step(26))
        named = alt.TitleParams(f"recipe {recipe}", anchor="start", color=INK[mode], fontSize=12, fontWeight=600)
        blocks.append(
            block.facet(column=alt.Column("panel:N", sort=panels, title=None, header=header)).properties(title=named)
        )
    return alt.vconcat(*blocks, spacing=18)


def paired(diff: float, lo: float | None, hi: float | None, bands: list[dict[str, Any]], mode: str, title: str):
    """B minus A as a dot and its paired interval over verdict bands, each {start, end, tone, label}."""
    tones = alt.Scale(domain=["fail", "warn", "pass"], range=[FAIL[mode], WARN[mode], PASS[mode]])
    shown = pd.DataFrame(bands)
    scale = alt.Scale(domain=[float(shown["start"].min()), float(shown["end"].max())], clamp=True, nice=False)
    tone = alt.Color("tone:N", scale=tones, legend=None)
    named = shown.assign(middle=(shown["start"] + shown["end"]) / 2)
    point = pd.DataFrame({"diff": [diff], "lo": [lo], "hi": [hi]})
    layers = [
        mark("rect", shown, opacity=0.14).encode(x=alt.X("start:Q", scale=scale, title=title), x2="end:Q", color=tone),
        mark("text", named, baseline="top", dy=4, fontSize=10).encode(
            x="middle:Q", y=alt.value(0), text="label:N", color=tone
        ),
        mark("rule", pd.DataFrame({"x": [0.0]}), color=AXIS[mode], strokeDash=[3, 2]).encode(x="x:Q"),
        mark("rule", point, strokeWidth=2, color=INK[mode]).encode(x="lo:Q", x2="hi:Q", y=alt.value(40)),
        mark("circle", point, size=80, color=INK[mode], opacity=1).encode(x="diff:Q", y=alt.value(40)),
    ]
    return alt.layer(*layers).properties(width=WIDE + 160, height=60)


def comparators(frame: pd.DataFrame, mode: str, line: float):
    """Ranking accuracy of the no-training comparators on flip pairs, a row per arm and subset; the kill line is
    drawn on the natural rows only. Columns: row, subset, value, n_pairs."""
    scale = alt.Scale(domain=[0.4, 1.0], clamp=True, nice=False)
    y = alt.Y("row:N", sort=None, title=None, axis=NAMES)
    tones = alt.Scale(domain=["natural", "adversarial", "all pairs"], range=[INK[mode], MUTED, INK2[mode]])
    x = alt.X("value:Q", scale=scale, title="ranking accuracy · chance 0.5")
    color = alt.Color("subset:N", scale=tones, legend=alt.Legend(orient="top", title=None))
    tooltip = ["row", "subset", tip("value", ".3f"), tip("n_pairs")]
    kill = mark("tick", frame, color=FAIL[mode], thickness=2, size=18).encode(x=alt.datum(line, scale=scale), y=y)
    layers = [
        mark("rule", frame, color=AXIS[mode], strokeDash=[1, 3]).encode(x=alt.datum(0.5, scale=scale)),
        kill.transform_filter(alt.datum.subset == "natural"),
        mark("circle", frame, size=64, opacity=1).encode(x=x, y=y, color=color, tooltip=tooltip),
        mark("text", frame, align="left", dx=8, color=INK[mode]).encode(
            x="value:Q", y=y, text=alt.Text("value:Q", format=".3f")
        ),
    ]
    return alt.layer(*layers).properties(width=WIDE, height=alt.Step(20))
