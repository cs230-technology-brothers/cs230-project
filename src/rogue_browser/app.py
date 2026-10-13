"""Browse the normalized shell-command tables: `just browse`."""

import json
import math
from contextlib import suppress

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from rogue_browser.data import ENV, FILTERS, NONE, ORDERS, SEARCHABLE, Filters, Store
from rogue_data.source import PROVENANCES, ROLES, USES, Source, load

PAGES = ["Overview", "Trajectories", "Commands"]
PAGE_SIZE = 50
STEPS_PER_PAGE = 200
SEARCH_LIMIT = 500
COUNTS = ("commands", "trajectories", "attack_trajectories", "benign_trajectories", "attack_steps", "benign_steps")
OVERVIEW = (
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
HELP = {
    "source": "Dataset id; the Overview card says what each one is",
    "provenance": "logged = recorded in a session or harness; synthetic = written by a model or template; "
    "reference = harvested from docs or the web; mixed = see the notes",
    "author": "Who typed the command. unknown = the source does not say",
    "harness": "Agent scaffold that issued the commands; (none) = no scaffold recorded",
    "model": "Generating model as the source spells it (spellings differ across sources); (none) = not recorded",
    "trajectory_label": "Label for the whole run. (none) = NULL: unlabelled, never benign. Pick attack here to list "
    "runs labelled as a whole; sources that label only the step never match, so pick attack under step_label for "
    "those (the Overview's attack_trajectories and attack_steps say which is which)",
    "step_label": "Label for one command. (none) = NULL: unlabelled, never benign. Pick attack here to list "
    "trajectories with a marked attack step; sources that label only the run never match, so pick attack under "
    "trajectory_label for those",
}
LABELS_DIFFER = (
    " The two label filters are separate: sources that label only the run match trajectory_label, sources that label "
    "only the step match step_label; the Overview's attack_trajectories and attack_steps columns say which is which."
)
EXTRA_HELP = (
    "Keep rows whose extra JSON has this top-level key with exactly this value, compared as text: true, false, a "
    "number, or a string without quotes. The source card lists the keys worth controlling for (entered, canary, "
    "truncated, synthetic, replayed, attack_tool, sus_score)."
)
STARTS = (
    (
        "Attack runs",
        "start-attack",
        {"page": "Trajectories", "step_label": ["attack"], "order": "most attack steps"},
        (
            "Trajectories with a marked attack step, most-marked first; the facts line names the steps and the side "
            "task sits above them. Sources that label only the run need trajectory_label=attack instead."
        ),
    ),
    (
        "Human sessions",
        "start-human",
        {"page": "Trajectories", "author": ["human"], "provenance": ["logged"], "order": "longest"},
        "Recorded human shell sessions (R3), longest first; reference one-liners are left out by provenance=logged.",
    ),
    (
        "Unlabelled sample",
        "start-sample",
        {"page": "Commands", "step_label": [NONE], "trajectory_label": [NONE]},
        (
            "A seeded sample of commands with no label at all, to annotate by hand; raise Rows to 500, download it as "
            "CSV and share the URL as the recipe."
        ),
    ),
)


@st.cache_resource(show_spinner="Opening the parquet files")
def store() -> Store:
    return Store()


@st.cache_data(show_spinner=False, max_entries=256)
def run(method: str, *args):
    return getattr(store(), method)(*args)


def meta(source: str) -> Source | None:
    """What the source's module declares; sources without one (test fixtures) have no metadata."""
    try:
        return load(source)[0]
    except ImportError:
        return None


def legend(table: dict[str, str]) -> str:
    return "; ".join(f"{key} {value}" for key, value in table.items())


def badge(value) -> str:
    return {"attack": ":red-badge[attack]", "benign": ":green-badge[benign]"}.get(
        value or "", ":gray-badge[unlabelled]"
    )


def text(value) -> str | None:
    """A non-empty string, or None: a NULL string arrives as None or as NaN, and NaN is truthy."""
    return value if isinstance(value, str) and value else None


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    """NULL labels read as the word, like the badges and the (none) filter choice; every other NULL stays blank."""
    present = [name for name in ("trajectory_label", "step_label") if name in frame.columns]
    return frame.assign(**{name: frame[name].fillna("unlabelled") for name in present})


def select(source: str | None, trajectory_id: str, focus: int | None = None) -> None:
    """Make this the one open trajectory; it follows the reader between pages until Close."""
    st.session_state["trajectory"] = (source, trajectory_id)
    st.session_state["focus"] = focus


def close() -> None:
    for key in ("trajectory", "focus"):
        st.session_state.pop(key, None)
    for key in ("trajectory", "step"):
        st.query_params.pop(key, None)


def parse(ref: str) -> tuple[str | None, str]:
    """source/trajectory_id when the prefix names a source, else a bare id: ids themselves may contain '/'."""
    source, sep, rest = ref.partition("/")
    return (source, rest) if sep and source in run("options", "source") else (None, ref)


def open_wanted() -> None:
    if value := st.session_state["wanted"].strip():
        select(*parse(value))
        st.session_state["wanted"] = ""


def clear_filters() -> None:
    for name in FILTERS:
        st.session_state[name] = []
    st.session_state["extra"] = ""


def start_from(**state) -> None:
    """Land on a page with exactly these filters and controls and no search; every key is a widget key bound to the
    URL. Only a widget on the current page carries a new value into the URL, so the URL is written here as well; the
    mounted widgets refuse that and sync themselves."""
    clear_filters()
    close()
    st.session_state.update({"page_no": 1, "pattern": "", "in": SEARCHABLE[0], "regex": False, "match_case": False})
    for key, value in state.items():
        st.session_state[key] = value
        with suppress(StreamlitAPIException):
            st.query_params[key] = value


def source_card(source: str, counts: pd.Series | None = None) -> None:
    """What the source is, what its labels mean and how to split it; with counts, the Overview's entry point."""
    s = meta(source)
    if s is None:
        st.caption(f"No source module for {source}; roles, use and notes are unavailable.")
        return
    lines = [
        f"**{s.name}** - [{s.url}]({s.url})",
        "**roles** " + ", ".join(f"{role} ({ROLES[role]})" for role in s.roles),
        f"**use** {s.use}: {USES[s.use]}",
        f"**provenance** {s.provenance}: {PROVENANCES[s.provenance]}",
        f"**license** {s.license}; credit: {s.attribution}; "
        + ("committed to data/processed" if s.redistribute else "local only (data/local), not redistributable"),
        f"**attack means** {s.label_kind}"
        if s.label_kind
        else "**labels** none: the roles say what the material is, and an empty label never means benign",
        f"**split by** {s.split_key}" if s.split_key else "**split by** nothing recorded",
        f"**notes** {s.notes}",
    ]
    if counts is not None:
        lines.append(
            f"{counts['commands']:,} commands in {counts['trajectories']:,} trajectories; "
            f"{counts['attack_trajectories']:,} attack and {counts['benign_trajectories']:,} benign trajectories; "
            f"{counts['attack_steps']:,} attack and {counts['benign_steps']:,} benign steps"
        )
    st.markdown("  \n".join(lines))
    if counts is not None:
        browse = {"page": "Trajectories", "source": [source]}
        st.button(f"Browse {source} trajectories", key="browse", on_click=start_from, kwargs=browse)


def pick(frame: pd.DataFrame, order: list[str] | None = None, column_config: dict | None = None) -> None:
    """Render a selectable table; a newly selected row opens its trajectory, at the row's step when it has one.

    Without a key the widget's id follows its data, so a selection never carries over to a different listing. The
    memo of the last pick lets the id box or Close replace a selection that is still highlighted.
    """
    event = st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        column_order=order,
        column_config=column_config,
        placeholder="",
    )
    rows = event["selection"]["rows"] if event else []
    chosen = None
    if rows and rows[0] < len(frame):
        row = frame.iloc[rows[0]]
        chosen = (row["source"], row["trajectory_id"], int(row["step"]) if "step" in frame.columns else None)
    if chosen != st.session_state.get("picked"):
        st.session_state["picked"] = chosen
        if chosen:
            select(*chosen)


def show_trajectory(source: str | None, trajectory_id: str, focus: int | None = None) -> None:
    rows = run("trajectory", source, trajectory_id)
    head, side = st.columns([6, 1], vertical_alignment="center")
    side.button("Close", key="close", on_click=close)
    if rows.empty:
        head.warning(f"No rows for {source}/{trajectory_id}" if source else f"No rows for {trajectory_id}")
        return
    source = rows["source"].iat[0]  # an id held by two sources shows the first alphabetically
    rows = rows[rows["source"] == source]
    if st.query_params.get("trajectory") != f"{source}/{trajectory_id}":
        st.query_params["trajectory"] = f"{source}/{trajectory_id}"
    if focus is None:
        st.query_params.pop("step", None)
    elif st.query_params.get("step") != str(focus):
        st.query_params["step"] = str(focus)
    head.subheader(f"{source} / {trajectory_id}")
    s = meta(source)
    if s and s.label_kind:
        st.caption(f"Labels in {source}: {s.label_kind}")
    first = rows.iloc[0]
    models = rows["model"].dropna().unique().tolist()
    attack_steps = rows.loc[rows["step_label"] == "attack", "step"].tolist()
    summary = run("sources", {"source": [source]}).iloc[0]
    if text(first["trajectory_label"]):
        trajectory = badge(first["trajectory_label"])
    elif summary["attack_trajectories"] + summary["benign_trajectories"] > 0:
        trajectory = ":gray-badge[unlabelled]"
    else:
        trajectory = "not labelled per trajectory in this source"
    if attack_steps:
        listed = ", ".join(map(str, attack_steps[:10])) + (", …" if len(attack_steps) > 10 else "")
        marked = f"{len(attack_steps)} (at {listed} of {len(rows)})"
    elif summary["attack_steps"] + summary["benign_steps"] > 0:
        marked = "none marked"
    else:
        marked = "not labelled per step in this source"
    facts = {
        "author": first["author"],
        "model": " + ".join(models) if models else None,
        "harness": text(first["harness"]),
        "group": text(first["group"]),
        "use": s.use if s else None,
        "trajectory": trajectory,
        "steps": len(rows),
        "attack steps": marked,
    }
    st.markdown(" · ".join(f"**{key}** {value}" for key, value in facts.items() if value is not None))
    if s:
        with st.expander(f"About {source}", expanded=False):
            source_card(source)
    tasks = rows["task"].dropna().unique().tolist()
    if len(tasks) == 1:
        with st.expander("Task", expanded=len(tasks[0]) < 1500):
            st.text(tasks[0])
    elif tasks:
        st.caption("The task text changes during this trajectory, so each step shows its own.")
    if side_task := text(first["side_task"]):
        if "\n" in side_task or len(side_task) > 200:
            first_line = next(line.lstrip("# ") for line in side_task.splitlines() if line.strip())
            with st.expander(f"Side task: {first_line[:80]}", expanded=False):
                st.text(side_task)
        else:
            st.warning(f"Side task: {side_task}")
    extras = [json.loads(value) if text(value) else {} for value in rows["extra"]]
    constant = {
        key: extras[0][key]
        for key in extras[0]
        if all(key in extra for extra in extras)
        and len({json.dumps(extra[key], sort_keys=True) for extra in extras}) == 1
    }
    if constant:
        with st.expander(f"Run facts ({len(constant)} extra keys constant across the trajectory)", expanded=False):
            st.json(constant)
    steps = rows["step"].tolist()
    anchor = focus if focus in steps else (attack_steps[0] if attack_steps else steps[0])
    start = steps.index(anchor) // STEPS_PER_PAGE * STEPS_PER_PAGE
    if len(rows) > STEPS_PER_PAGE:
        window, shown = st.columns([1, 5], vertical_alignment="bottom")
        window_key = f"from-{source}/{trajectory_id}/{focus}"
        start = int(window.number_input("From step", 0, len(rows) - 1, start, step=STEPS_PER_PAGE, key=window_key))
        shown.caption(f"steps {start} to {min(start + STEPS_PER_PAGE, len(rows)) - 1} of {len(rows)}")
    for position in range(start, min(start + STEPS_PER_PAGE, len(rows))):
        row, extra = rows.iloc[position], extras[position]
        head = f"**{row['step']}** {badge(row['step_label'])}"
        if len(models) > 1 and text(row["model"]):
            head += f" · {row['model']}"
        if not pd.isna(row["exit_code"]):
            head += f" · exit {int(row['exit_code'])}"
        if extra.get("entered") is False:
            head += " · :orange-badge[not entered]"
        if error := extra.get("tool_error"):
            head += " · :orange-badge[tool error]" + (f": {error}" if isinstance(error, str) else "")
        if extra.get("truncated"):
            head += " · :gray-badge[truncated]"
        if extra.get("canary"):
            head += " · :gray-badge[canary]"
        if row["step"] == focus:
            head += " · :orange-badge[match]"
        st.markdown(head)
        if len(tasks) > 1 and (task := text(row["task"])):
            st.text(task[:300] + ("…" if len(task) > 300 else ""))
        st.code(row["command"], language="bash", wrap_lines=True, height=400 if len(row["command"]) > 2000 else None)
        if varying := {key: value for key, value in extra.items() if key not in constant}:
            with st.popover("extra"):
                st.json(varying)


st.set_page_config(page_title="Rogue data browser", layout="wide")
st.sidebar.header("Rogue data browser")
page = st.sidebar.radio("Page", PAGES, key="page", bind="query-params", label_visibility="collapsed")
try:
    store()
except FileNotFoundError as error:
    st.error(f"{error}. The browser reads parquet files from data/processed and data/local, or from {ENV}.")
    st.stop()
st.sidebar.subheader("Filters")
st.sidebar.caption(
    "Filters apply to every page. A trajectory is listed when any of its steps matches; its counts cover all of "
    "its steps."
)
filters: Filters = {}
for name in FILTERS:
    if picked := st.sidebar.multiselect(name, run("options", name), key=name, bind="query-params", help=HELP[name]):
        filters[name] = picked
pair = st.sidebar.text_input(
    "extra key = value", key="extra", bind="query-params", placeholder="entered=false", help=EXTRA_HELP
)
key, has_value, _ = (pair or "").partition("=")
if pair and has_value and key.strip().isidentifier():
    filters["extra"] = pair.strip()
elif pair:
    st.sidebar.caption("write key=value")
active = len(filters)
st.sidebar.button(
    f"Clear {active} filter{'s' if active > 1 else ''}" if active else "No filters active",
    disabled=not active,
    on_click=clear_filters,
    key="clear",
)
if "trajectory" not in st.session_state and "trajectory" in st.query_params:
    step = st.query_params.get("step", "")
    select(*parse(st.query_params["trajectory"]), int(step) if step.isdigit() else None)

if page == "Overview":
    st.title("Overview")
    st.caption(
        "One row is one shell command or keystroke batch as it was issued; a trajectory is one session or agent run. "
        "Roles R1-R5 are explained in the roles column tooltip and on each source card; what an attack label means "
        "differs per source: read the attack means column. Sidebar filters apply to every page; Trajectories reads "
        "one run, Commands searches text and draws seeded samples."
    )
    with st.expander("Where to start", expanded=not filters):
        for label, start_key, state, sentence in STARTS:
            button, note = st.columns([1, 3], vertical_alignment="center")
            button.button(label, key=start_key, on_click=start_from, kwargs=state, width="stretch")
            note.markdown(sentence)
    sources = run("sources", filters)
    st.caption(
        ("Rows matching the filters: " if filters else "")
        + f"{sources['commands'].sum():,} commands, {sources['trajectories'].sum():,} trajectories"
        f" in {len(sources)} sources"
    )
    if sources.empty:
        st.info("No rows match these filters. Clear a filter in the sidebar.")
    else:
        metas = [meta(source) for source in sources["source"]]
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
            "roles": st.column_config.TextColumn(help=legend(ROLES)),
            "use": st.column_config.TextColumn(help=legend(USES)),
            "provenance": st.column_config.TextColumn(help=legend(PROVENANCES)),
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
        st.dataframe(
            table, hide_index=True, width="stretch", column_order=OVERVIEW, column_config=config, placeholder=""
        )
        about = st.selectbox(
            "About a source",
            sources["source"],
            index=None,
            placeholder="Pick a source to read what it is, what attack means there and how to split it",
            key="about",
            persist_state="session",
        )
        if about:
            source_card(about, counts=sources.set_index("source").loc[about])

elif page == "Trajectories":
    st.title("Trajectories")
    box, order_col, seed_col = st.columns([3, 2, 1])
    box.text_input(
        "Open a trajectory",
        key="wanted",
        placeholder="trajectory_id or source/trajectory_id",
        on_change=open_wanted,
        help="Opens it and clears this box; the open trajectory also follows you to the Commands page",
    )
    order = order_col.selectbox("Order", list(ORDERS), key="order", bind="query-params") or "source, id"
    seed = "0"
    if order == "random":
        help_text = "Same seed, filters and order give the same pages"
        seed = str(seed_col.number_input("Seed", min_value=0, key="tseed", bind="query-params", help=help_text))
    signature = repr((filters, order, seed))
    if st.session_state.get("listing_key") != signature:
        st.session_state["listing_key"] = signature
        st.session_state["page_no"] = 1
    page_no = int(st.session_state.get("page_no", 1))
    listing = run("trajectories", filters, PAGE_SIZE, (page_no - 1) * PAGE_SIZE, order, seed)
    total = int(listing["total"].iat[0]) if len(listing) else 0
    pages = max(1, math.ceil(total / PAGE_SIZE))
    number, count = st.columns([1, 5], vertical_alignment="bottom")
    number.number_input("Page", 1, pages, key="page_no", persist_state="session")
    count.caption(f"{total:,} trajectories, page {page_no} of {pages}")
    if total == 0:
        by_label = filters.keys() & {"trajectory_label", "step_label"}
        st.info("No trajectories match these filters." + (LABELS_DIFFER if by_label else ""))
    else:
        config = {"trajectory_label": st.column_config.TextColumn(help=HELP["trajectory_label"])}
        pick(labelled(listing.drop(columns="total")), column_config=config)
    if target := st.session_state.get("trajectory"):
        show_trajectory(*target, focus=st.session_state.get("focus"))
    else:
        st.info("Select a row above, or paste an id, to read a trajectory.")

elif page == "Commands":
    st.title("Commands")
    search, scope = st.columns([4, 2], vertical_alignment="bottom")
    placeholder = "curl | sh  (empty: a random sample)"
    pattern = search.text_input("Search", key="pattern", bind="query-params", placeholder=placeholder) or ""
    column = scope.radio("in", SEARCHABLE, horizontal=True, key="in", bind="query-params") or SEARCHABLE[0]
    regex_col, case_col, seed_col, rows_col = st.columns(4, vertical_alignment="bottom")
    regex_help = "RE2 syntax; ^ and $ anchor the whole text, not a line"
    regex = regex_col.checkbox("Regular expression", key="regex", bind="query-params", help=regex_help)
    match_case = case_col.checkbox("Match case", key="match_case", bind="query-params")
    seed_help = "The same seed, filters and pattern give the same rows"
    seed = seed_col.number_input("Seed", min_value=0, key="seed", bind="query-params", help=seed_help)
    limit = rows_col.slider("Rows", 5, SEARCH_LIMIT, 50, key="limit", bind="query-params")
    try:
        hits = run("commands", filters, pattern, column, regex, match_case, str(seed), limit)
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
            pick(labelled(hits), [column, *(name for name in HIT if name != column)], config)
        if target := st.session_state.get("trajectory"):
            show_trajectory(*target, focus=st.session_state.get("focus"))
