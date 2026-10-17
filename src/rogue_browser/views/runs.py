"""Runs: the trajectories that match the filters, a page at a time, and the open run below the listing."""

import math

import streamlit as st

from rogue_browser import ui
from rogue_browser.data import ORDERS

PAGE_SIZE = 50
LABELS_DIFFER = (
    " The two label filters are separate: sources that label only the run match trajectory_label, sources that label "
    "only the step match step_label; the Sources table's attack_trajectories and attack_steps columns say which is "
    "which."
)

filters = ui.filters()
st.title("Runs")
box, order_col, seed_col = st.columns([3, 2, 1])
box.text_input(
    "Open a trajectory",
    key="wanted",
    placeholder="trajectory_id or source/trajectory_id",
    on_change=ui.open_wanted,
    help="Opens it and clears this box; the open trajectory also follows you to the Commands page",
)
ui.seed("order", ui.url_choice("order", ORDERS, ui.DEFAULTS["order"]))
order = order_col.selectbox("Order", list(ORDERS), key="order") or ui.DEFAULTS["order"]
seed = 0
if order == "random":
    ui.seed("tseed", ui.url_int("tseed", 0))
    help_text = "Same seed, filters and order give the same pages"
    seed = int(seed_col.number_input("Seed", min_value=0, key="tseed", help=help_text))
ui.publish(order=order, tseed=seed)
signature = repr((filters, order, seed))
if st.session_state.get("listing_key") != signature:
    st.session_state["listing_key"] = signature
    st.session_state["page_no"] = 1
page_no = int(st.session_state.get("page_no", 1))
listing = ui.run("trajectories", filters, PAGE_SIZE, (page_no - 1) * PAGE_SIZE, order, str(seed))
total = int(listing["total"].iat[0]) if len(listing) else 0
pages = max(1, math.ceil(total / PAGE_SIZE))
number, count = st.columns([1, 5], vertical_alignment="bottom")
number.number_input("Page", 1, pages, key="page_no", persist_state="session")
count.caption(f"{total:,} trajectories, page {page_no} of {pages}")
if total == 0:
    by_label = filters.keys() & {"trajectory_label", "step_label"}
    st.info("No trajectories match these filters." + (LABELS_DIFFER if by_label else ""))
else:
    links = [
        ui.reader_url(source, run) for source, run in zip(listing["source"], listing["trajectory_id"], strict=True)
    ]
    table = listing.drop(columns="total").assign(reader=links)
    first = ["source", "trajectory_id", "reader"]
    config = {
        "trajectory_label": st.column_config.TextColumn(help=ui.HELP["trajectory_label"]),
        "reader": st.column_config.LinkColumn("reader", display_text="Open in reader"),
    }
    ui.pick(ui.labelled(table), [*first, *(name for name in table.columns if name not in first)], config)
if target := ui.shown_run():
    ui.show_trajectory(*target)
else:
    st.info("Select a row above, or paste an id, to read a trajectory.")
