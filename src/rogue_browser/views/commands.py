"""Commands: text search over commands, tasks and side tasks, or a seeded sample, with the picked run below."""

import streamlit as st

from rogue_browser import ui
from rogue_browser.data import SEARCHABLE

SEARCH_LIMIT = 500
HIT = (
    "command",
    "source",
    "trajectory_id",
    "step",
    "step_label",
    "trajectory_label",
    "author",
    "model",
    "harness",
    "task",
    "side_task",
    "exit_code",
    "extra",
)

filters = ui.filters()
st.title("Commands")
search, scope = st.columns([4, 2], vertical_alignment="bottom")
ui.seed("pattern", ui.url_text("pattern"))
ui.seed("in", ui.url_choice("in", SEARCHABLE, ui.DEFAULTS["in"]))
ui.seed("regex", ui.url_flag("regex"))
ui.seed("match_case", ui.url_flag("match_case"))
ui.seed("seed", ui.url_int("seed", 0))
ui.seed("limit", ui.url_int("limit", ui.DEFAULTS["limit"], 5, SEARCH_LIMIT))
placeholder = "curl | sh  (empty: a random sample)"
pattern = search.text_input("Search", key="pattern", placeholder=placeholder) or ""
column = scope.radio("in", SEARCHABLE, horizontal=True, key="in") or ui.DEFAULTS["in"]
regex_col, case_col, seed_col, rows_col = st.columns(4, vertical_alignment="bottom")
regex_help = "RE2 syntax; ^ and $ anchor the whole text, not a line"
regex = regex_col.checkbox("Regular expression", key="regex", help=regex_help)
match_case = case_col.checkbox("Match case", key="match_case")
seed_help = "The same seed, filters and pattern give the same rows"
seed = int(seed_col.number_input("Seed", min_value=0, key="seed", help=seed_help))
limit = int(rows_col.slider("Rows", 5, SEARCH_LIMIT, key="limit"))
ui.publish(pattern=pattern, **{"in": column}, regex=regex, match_case=match_case, seed=seed, limit=limit)
try:
    hits = ui.run("commands", filters, pattern, column, regex, match_case, str(seed), limit)
except ValueError as error:
    st.error(str(error))
else:
    total = int(hits["total"].iat[0]) if len(hits) else 0
    if total == 0:
        st.info(
            f"No {column} contains {pattern!r} under the current filters."
            if pattern
            else "No rows match the current filters."
        )
    else:
        st.caption(
            f"{total:,} matching rows, showing {len(hits)} in seeded random order (seed {seed}, at most "
            f"{SEARCH_LIMIT}) · select a row to read its trajectory at that step"
        )
        parts = hits["by_source"].iat[0].split(", ")
        with st.expander(f"By source ({len(parts)} sources)", expanded=False):
            st.markdown("\n".join(f"- {part}" for part in parts))
        st.download_button(
            "Download these rows as CSV",
            hits.drop(columns=["total", "by_source"]).to_csv(index=False),
            file_name=f"commands-{column}-seed{seed}.csv",
            mime="text/csv",
        )
        config = {name: st.column_config.TextColumn(width="medium") for name in ("task", "side_task")}
        config[column] = st.column_config.TextColumn(width="large", pinned=True)
        ui.pick(ui.labelled(hits), [column, *(name for name in HIT if name != column)], config)
    if target := ui.shown_run():
        ui.show_trajectory(*target)
