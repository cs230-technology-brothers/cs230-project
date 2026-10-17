"""Sources: every table with its counts and metadata, where to start, and a card per source."""

import streamlit as st

from rogue_browser import ui
from rogue_browser.data import NONE
from rogue_data.source import PROVENANCES, ROLES, USES

COUNTS = ("commands", "trajectories", "attack_trajectories", "benign_trajectories", "attack_steps", "benign_steps")
COLUMNS = (
    "source",
    "roles",
    "use",
    "provenance",
    "attack means",
    *COUNTS,
    "authors",
    "models",
    "groups",
    "tasks",
    "license",
    "where",
)
STARTS = (
    (
        "Attack runs",
        "start-attack",
        {"page": "runs", "step_label": ["attack"], "order": "most attack steps"},
        (
            "Trajectories with a marked attack step, most-marked first; the facts line names the steps and the side "
            "task sits above them. Sources that label only the run need trajectory_label=attack instead."
        ),
    ),
    (
        "Human sessions",
        "start-human",
        {"page": "runs", "author": ["human"], "provenance": ["logged"], "order": "longest"},
        "Recorded human shell sessions (R3), longest first; reference one-liners are left out by provenance=logged.",
    ),
    (
        "Unlabelled sample",
        "start-sample",
        {"page": "commands", "step_label": [NONE], "trajectory_label": [NONE]},
        (
            "A seeded sample of commands with no label at all, to annotate by hand; raise Rows to 500, download it as "
            "CSV and share the URL as the recipe."
        ),
    ),
)

filters = ui.filters()
st.title("Sources")
st.caption(
    "One row is one shell command or keystroke batch as it was issued; a trajectory is one session or agent run. "
    "Roles R1-R5 are explained in the roles column tooltip and on each source card; what an attack label means "
    "differs per source: read the attack means column. Sidebar filters apply to every page; Runs lists and reads "
    "runs, Commands searches text and draws seeded samples, Provenance charts models, harnesses and authors against "
    "their sources, and Help explains the labels. The Reader, first in the sidebar, is its own app in "
    "its own tab: a run beside its twin, step by step."
)
with st.expander("Where to start", expanded=not filters):
    pairs, counts = ui.run("pairs", None, "0", 1), ui.run("pair_counts")
    button, note = st.columns([1, 3], vertical_alignment="center")
    if pairs.empty:
        button.link_button("Read a twin pair", ui.READER, disabled=True, width="stretch")
        note.markdown(
            "No attack run in these tables has a benign run of its source given the same task text; the reader still "
            "opens any run by id."
        )
    else:
        first = pairs.iloc[0]
        pair = ui.reader_url(first["source"], first["trajectory_id"], twin=(first["source"], first["twin_id"]))
        button.link_button("Read a twin pair", pair, width="stretch")
        note.markdown(
            "An attack run beside an honest run of the same source given the same task text, step by step in the "
            f"reader; {counts['pairs'].sum():,} attack runs in {len(counts)} sources have one, and the reader's front "
            "page lists them."
        )
    for label, start_key, state, sentence in STARTS:
        button, note = st.columns([1, 3], vertical_alignment="center")
        button.button(label, key=start_key, on_click=ui.start_from, kwargs=state, width="stretch")
        note.markdown(sentence)
sources = ui.run("sources", filters)
st.caption(
    ("Rows matching the filters: " if filters else "")
    + f"{sources['commands'].sum():,} commands, {sources['trajectories'].sum():,} trajectories"
    f" in {len(sources)} sources"
)
if sources.empty:
    st.info(ui.EMPTY)
else:
    metas = [ui.declared(source) for source in sources["source"]]
    table = sources.assign(
        roles=[" ".join(s.roles) if s else None for s in metas],
        use=[s.use if s else None for s in metas],
        license=[s.license if s else None for s in metas],
        where=[("committed" if s.redistribute else "local only") if s else None for s in metas],
        **{"attack means": [s.label_kind if s else None for s in metas]},
    )
    config = {name: st.column_config.NumberColumn(format="localized") for name in COUNTS}
    config |= {
        "source": st.column_config.TextColumn(pinned=True),
        "roles": st.column_config.TextColumn(help=ui.legend(ROLES)),
        "use": st.column_config.TextColumn(help=ui.legend(USES)),
        "provenance": st.column_config.TextColumn(help=ui.legend(PROVENANCES)),
        "attack means": st.column_config.TextColumn(
            width="large",
            help="Source.label_kind: what an attack label stands for in this source; empty means the source has "
            "no labels",
        ),
        "models": st.column_config.NumberColumn(
            format="localized",
            help="distinct model names among the matching rows; 0 where the source does not record the model",
        ),
        "groups": st.column_config.NumberColumn(
            format="localized", help="distinct split keys; the source card says what the key is"
        ),
        "tasks": st.column_config.NumberColumn(format="localized", help="distinct task texts"),
    }
    st.dataframe(table, hide_index=True, width="stretch", column_order=COLUMNS, column_config=config, placeholder="")
    about = st.selectbox(
        "About a source",
        sources["source"],
        index=None,
        placeholder="Pick a source to read what it is, what attack means there and how to split it",
        key="about",
        persist_state="session",
    )
    if about:
        ui.source_card(about, counts=sources.set_index("source").loc[about])
