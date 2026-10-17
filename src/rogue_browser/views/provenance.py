"""Provenance: which model, harness or author the matching commands come from, set against their sources."""

import pandas as pd
import streamlit as st

from rogue_browser import charts, ui
from rogue_browser.data import DIMENSIONS, NONE

ROWS_HELP = (
    "The charts count the commands that match the sidebar filters, and a trajectory counts when any of its commands "
    "match; unlike the Runs listing, which counts whole trajectories, a step_label or extra filter shortens steps "
    "per trajectory here. Colors follow the theme at the last interaction, so after a theme switch they change at "
    "the next click."
)

filters = ui.filters()
st.title("Provenance")
st.caption(
    "Which model, harness or author wrote the commands that match the sidebar filters, set against the source they "
    "come from. Click a mark to list its trajectories under the same filters."
)
mode = ui.mode()
by_col, merge_col = st.columns([2, 3], vertical_alignment="bottom")
ui.seed("by", ui.url_choice("by", DIMENSIONS, ui.DEFAULTS["by"]))
ui.seed("families", ui.url_flag("families"))
dimension = by_col.radio("Rows", DIMENSIONS, horizontal=True, key="by", help=ROWS_HELP) or ui.DEFAULTS["by"]
merge = merge_col.toggle(
    "Group model spellings into families",
    key="families",
    help="View only: lower case, no @provider or org/ prefix, 4.6 as 4-6, no -YYYYMMDD date; a family is named "
    "after its shortest spelling without @provider. The tables keep the raw spellings, and the within-source "
    "chart always shows them.",
)
ui.publish(by=dimension, families=merge)
names = charts.families(ui.run("options", "model")) if merge else {}
spread = ui.run("by_source", dimension, filters)
if spread.empty:
    st.info(ui.EMPTY)
else:
    st.subheader(f"Where each {dimension} comes from")
    if merge and dimension == "model":
        spread = charts.grouped(spread, names, ["model", "source"], ["commands", "trajectories"])
    named = spread[spread[dimension] != NONE]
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
    st.caption(note)
    ui.clickable(charts.spread(spread, dimension, mode), "spread-chart", names, filters)
    if merge:
        with st.expander("Spellings merged into families"):
            table = pd.DataFrame({"spelling": list(names), "family": list(names.values())})
            merged = table[table.duplicated("family", keep=False)].sort_values(["family", "spelling"])
            st.dataframe(merged, hide_index=True)

    st.subheader("Where the labels come from")
    labels = ui.run("labels", filters)
    if labels.empty:
        st.info("None of the matching rows comes from a source that labels attacks.")
    else:
        if merge:
            labels = charts.grouped(labels, names, ["source", "model", "level", "label"], ["n"])
        st.caption(
            "trajectory_label splits a row's trajectories, counted in its label, and step_label its commands; gray "
            "is unlabelled (NULL), never benign. [both] marks attack and benign at one level: the only contrasts "
            "inside one source and model."
        )
        ui.clickable(charts.labels(labels, mode), "labels-chart", names, filters)
        with st.expander("What attack means in these sources"):
            kinds = {
                source: getattr(ui.declared(source), "label_kind", "no source module")
                for source in labels["source"].unique()
            }
            st.markdown("\n".join(f"- **{source}**: {kind}" for source, kind in kinds.items()))

    st.subheader("Models and harnesses within one source")
    runs = ui.run("runs", filters)
    pairs = runs.groupby("source").agg(pairs=("model", "size"), commands=("commands", "sum"))
    pairs = pairs[pairs["pairs"] > 1].sort_values(["pairs", "commands"], ascending=False)
    if pairs.empty:
        st.info("No source has two model and harness pairs among the matching rows.")
        ui.publish(within=None)
    else:
        help_text = "Sources with two or more model and harness pairs among the matching rows, most pairs first"
        if st.session_state.get("within") not in pairs.index:  # the choice must be on offer under these filters
            st.session_state["within"] = ui.url_choice("within", pairs.index, pairs.index[0])
        chosen = st.selectbox("Source", pairs.index, key="within", help=help_text)
        source = chosen or pairs.index[0]
        ui.publish(within=source)
        shown = runs[runs["source"] == source]
        groups = ui.run("sources", filters).set_index("source").loc[source, "groups"]
        note = (
            f"{len(shown)} model and harness pairs, each with {shown['groups'].min():,} to "
            f"{shown['groups'].max():,} of the {groups:,} groups (the split key on the source card): pairs that "
            f"ran all {groups:,} groups ran the same tasks; pairs below that may differ. Dot: median trajectory; "
            "bar: middle half; log scale; raw model spellings."
        )
        if split := shown["split"].max():
            note += f" {split:,} trajectories name two models and count once per model, with its commands only."
        st.caption(note)
        ui.clickable(charts.within(shown, mode), "within-chart", {}, filters)
