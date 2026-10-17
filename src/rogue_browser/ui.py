"""What the pages share: the Store behind caches, the sidebar filters, the URL state, and the widgets that read a run.

State lives in three tiers. The sidebar filters are global and sit in every URL; a page's own controls are local and
leave the URL and the session when the page changes, unless the next page uses them too; the open run is the
`trajectory` and `step` pair, local to the two pages that read runs. Widgets take their value from the URL when the
session has none yet (`seed`) and write it back after they are drawn (`publish`), so a link reproduces the view and
the URL never holds what the page cannot show.
"""

import os
from collections.abc import Container
from functools import partial
from typing import Any
from urllib.parse import quote, urlencode

import pandas as pd
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from rogue_browser import charts
from rogue_browser.data import DIMENSIONS, FILTERS, SEARCHABLE, Filters, Store, declared, run_facts, text
from rogue_data.source import PROVENANCES, ROLES, USES

READER = os.environ.get("ROGUE_READER", "http://localhost:8502")  # the reader app, `just read`, beside this one
STEPS_PER_PAGE = 200
TWINS_SHOWN = 40
TITLES = {  # the pages, each a script in views/ named after its URL path
    "sources": "Sources",
    "runs": "Runs",
    "commands": "Commands",
    "provenance": "Provenance",
    "help": "Help",
}
LOCAL = {  # page-local keys, in the URL and in the session; a page change drops those the new page does not use
    "runs": ("order", "tseed", "page_no", "listing_key", "picked", "trajectory", "step"),
    "commands": ("pattern", "in", "regex", "match_case", "seed", "limit", "picked", "trajectory", "step"),
    "provenance": ("by", "families", "within"),
}
DEFAULTS: dict[str, Any] = {"order": "source, id", "in": SEARCHABLE[0], "limit": 50, "by": DIMENSIONS[0]}  # not in URLs
HELP = {
    "source": "Dataset id; the Sources card says what each one is",
    "provenance": "logged = recorded in a session or harness; synthetic = written by a model or template; "
    "reference = harvested from docs or the web; mixed = see the notes",
    "author": "Who typed the command. unknown = the source does not say",
    "harness": "Agent scaffold that issued the commands; (none) = no scaffold recorded",
    "model": "Generating model as the source spells it (spellings differ across sources); (none) = not recorded",
    "trajectory_label": "Label for the whole run. (none) = NULL: unlabelled, never benign. Pick attack here to list "
    "runs labelled as a whole; sources that label only the step never match, so pick attack under step_label for "
    "those (the Sources table's attack_trajectories and attack_steps say which is which)",
    "step_label": "Label for one command. (none) = NULL: unlabelled, never benign. Pick attack here to list "
    "trajectories with a marked attack step; sources that label only the run never match, so pick attack under "
    "trajectory_label for those",
}
EXTRA_HELP = (
    "Keep rows whose extra JSON has this top-level key with exactly this value, compared as text: true, false, a "
    "number, or a string without quotes. The source card lists the keys worth controlling for (entered, canary, "
    "truncated, synthetic, replayed, attack_tool, sus_score)."
)
EMPTY = "No rows match these filters. Clear a filter in the sidebar."


@st.cache_resource(show_spinner="Opening the parquet files")
def store() -> Store:
    return Store()


@st.cache_data(show_spinner=False, max_entries=256)
def run(method: str, *args):
    return getattr(store(), method)(*args)


def view(name: str) -> StreamlitPage:
    """A page by its name in TITLES, as `st.navigation` registers it; `st.switch_page` takes it from a callback."""
    return st.Page(f"views/{name}.py", title=TITLES[name], url_path=name, default=name == "sources")


def mode() -> str:
    return st.context.theme.type or "light"  # None outside a browser, as in AppTest


# URL state


def url_list(key: str, options: Container[str]) -> list[str]:
    return [item for item in st.query_params.get_all(key) if item in options]


def url_choice(key: str, options: Container[str], default: str) -> str:
    value = st.query_params.get(key)
    return value if value is not None and value in options else default


def url_int(key: str, default: int, low: int = 0, high: int | None = None) -> int:
    try:
        value = int(st.query_params.get(key, default))
    except ValueError:
        return default
    return value if low <= value and (high is None or value <= high) else default


def url_flag(key: str) -> bool:
    return st.query_params.get(key) == "true"


def url_text(key: str) -> str:
    return st.query_params.get(key, "")


def seed(key: str, value: Any) -> None:
    """Give a widget the URL's value before it is drawn, on the first run or after a page change dropped the key."""
    if key not in st.session_state:
        st.session_state[key] = value


def publish(**values: Any) -> None:
    """Mirror widget values into the URL: a list as a repeated key, a bool as true; empty and default values leave."""
    for key, value in values.items():
        if value in (None, "", [], False) or value == DEFAULTS.get(key):
            st.query_params.pop(key, None)
            continue
        shown = value if isinstance(value, list) else str(value).lower() if isinstance(value, bool) else str(value)
        if st.query_params.get_all(key) != (shown if isinstance(shown, list) else [shown]):
            st.query_params[key] = shown


def forget_locals(page: str | None = None) -> None:
    """Drop every page-local control and the open run, except what the named page itself uses."""
    kept = set(LOCAL.get(page or "", ()))
    for key in {key for keys in LOCAL.values() for key in keys} - kept:
        st.session_state.pop(key, None)
        st.query_params.pop(key, None)


# Sidebar filters


def filters() -> Filters:
    """The sidebar's choices as the Store takes them: every filter with a value, and a well-formed extra pair."""
    chosen: Filters = {name: list(values) for name in FILTERS if (values := st.session_state.get(name))}
    pair = st.session_state.get("extra") or ""
    key, has_value, _ = pair.partition("=")
    if pair and has_value and key.strip().isidentifier():
        chosen["extra"] = pair.strip()
    return chosen


def clear_filters() -> None:
    for name in FILTERS:
        st.session_state[name] = []
    st.session_state["extra"] = ""


def sidebar() -> Filters:
    st.sidebar.subheader("Filters")
    st.sidebar.caption(
        "Filters apply to every page. A trajectory is listed when any of its steps matches; its counts cover all of "
        "its steps."
    )
    for name in FILTERS:
        options = run("options", name)
        seed(name, url_list(name, options))
        st.sidebar.multiselect(name, options, key=name, help=HELP[name])
    seed("extra", url_text("extra"))
    pair = st.sidebar.text_input("extra key = value", key="extra", placeholder="entered=false", help=EXTRA_HELP)
    chosen = filters()
    if pair and "extra" not in chosen:
        st.sidebar.caption("write key=value")
    publish(**{name: st.session_state[name] for name in FILTERS}, extra=pair)
    active = len(chosen)
    st.sidebar.button(
        f"Clear {active} filter{'s' if active > 1 else ''}" if active else "No filters active",
        disabled=not active,
        on_click=clear_filters,
        key="clear",
    )
    return chosen


# Navigation


def nav(pages: dict[str, StreamlitPage]) -> None:
    """The sidebar's first block: the reader, an app of its own that opens in its own tab, then this app's pages."""
    st.sidebar.page_link(
        READER, label="Reader ↗", icon=":material/menu_book:", help="opens the pair reader in its own tab"
    )
    for page in pages.values():
        st.sidebar.page_link(page)


def start_from(page: str, **state: Any) -> None:
    """Land on a page with exactly these filters and controls and no search. A callback: no widget is drawn yet, so
    their keys may be set. A callback cannot switch pages, so app.py makes the switch from the landing it leaves."""
    clear_filters()
    forget_locals()
    for key, value in state.items():
        st.session_state[key] = value
    st.session_state["landing"] = (page, state)


def jump(key: str, names: dict[str, str], filters: Filters) -> None:
    """List the trajectories behind the clicked mark: the filters the chart was drawn with, narrowed to the mark."""
    for points in st.session_state[key]["selection"].values():
        if points:
            start_from("runs", **(filters | charts.target(points[0], names)))


def clickable(chart, key: str, names: dict[str, str], filters: Filters) -> None:
    st.altair_chart(chart, key=key, on_select=partial(jump, key, names, filters), width="content")


def reader_url(source: str, trajectory_id: str, twin: tuple[str, str] | None = None, step: int | None = None) -> str:
    """The reader's page for a run, beside its twin when one is named, at the step when one is given."""
    url = f"{READER}/run/{quote(source, safe='')}/{quote(trajectory_id, safe='')}"
    query = ({"twin": f"{twin[0]}/{twin[1]}"} if twin else {}) | ({"step": step} if step is not None else {})
    return url + ("?" + urlencode(query) if query else "")


# The open run


def select(source: str | None, trajectory_id: str, focus: int | None = None) -> None:
    """Make this the one open run, named in the URL; `focus` is the step that brought the reader here."""
    st.query_params["trajectory"] = f"{source}/{trajectory_id}" if source else trajectory_id
    if focus is None:
        st.query_params.pop("step", None)
    else:
        st.query_params["step"] = str(focus)


def close() -> None:
    for key in ("trajectory", "step"):
        st.session_state.pop(key, None)
        st.query_params.pop(key, None)


def parse(ref: str) -> tuple[str | None, str]:
    """source/trajectory_id when the prefix names a source, else a bare id: ids themselves may contain '/'."""
    source, sep, rest = ref.partition("/")
    return (source, rest) if sep and source in run("options", "source") else (None, ref)


def shown_run() -> tuple[str | None, str, int | None] | None:
    """The run the URL names, parsed, with the step to focus on; None when no run is open.

    A click in the page navigation empties the URL, so the session's copy, kept by show_trajectory, puts the open run
    back on the pages that read runs; a page that does not read them drops the copy (forget_locals).
    """
    if "trajectory" not in st.query_params and (kept := st.session_state.get("trajectory")):
        select(*parse(kept), st.session_state.get("step"))
    ref = st.query_params.get("trajectory")
    if not ref:
        return None
    step = st.query_params.get("step", "")
    return (*parse(ref), int(step) if step.isdigit() else None)


def open_wanted() -> None:
    if value := st.session_state["wanted"].strip():
        select(*parse(value))
        st.session_state["wanted"] = ""


# Formatting


def legend(table: dict[str, str]) -> str:
    return "; ".join(f"{key} {value}" for key, value in table.items())


def badge(value) -> str:
    """Orange is attack and blue benign, as in the charts; grey is unlabelled (NULL), which never means benign."""
    return {"attack": ":orange-badge[attack]", "benign": ":blue-badge[benign]"}.get(
        value or "", ":gray-badge[unlabelled]"
    )


def dot(label, theme: str) -> str:
    """A run label as a dot in the chart palette of the theme: orange attack, blue benign, grey unlabelled."""
    blue, orange = charts.SLOTS[theme]
    colour = {"attack": orange, "benign": blue}.get(label if isinstance(label, str) else "", charts.MUTED)
    return f':color[●]{{foreground="{colour}"}}'


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    """NULL labels read as the word, like the badges and the (none) filter choice; every other NULL stays blank."""
    present = [name for name in ("trajectory_label", "step_label") if name in frame.columns]
    return frame.assign(**{name: frame[name].fillna("unlabelled") for name in present})


# Widgets


def source_card(source: str, counts: pd.Series | None = None) -> None:
    """What the source is, what its labels mean and how to split it; with counts, the Sources page's entry point."""
    s = declared(source)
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
        browse = {"page": "runs", "source": [source]}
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


def twins(source: str, trajectory_id: str) -> None:
    """Every other run given this run's task text, with a way to read it here or beside this run in the reader."""
    found = run("twins", source, trajectory_id)
    with st.expander(f"Runs with this task ({len(found)})", expanded=not found.empty):
        if found.empty:
            st.caption("No other run was given this task text.")
        theme = mode()
        for twin in found.head(TWINS_SHOWN).itertuples(index=False):
            line, button = st.columns([6, 1], vertical_alignment="center")
            pair = reader_url(source, trajectory_id, twin=(twin.source, twin.trajectory_id))
            facts = [
                f"{dot(twin.trajectory_label, theme)} **{twin.source} / {twin.trajectory_id}**",
                text(twin.model) or "no model",
                text(twin.harness) or "no harness",
                f"{twin.steps} steps",
                f"{twin.attack_steps} attack steps",
                f"[Open pair in reader]({pair})",
            ]
            line.markdown(" · ".join(facts))
            key = f"twin-{twin.source}/{twin.trajectory_id}"
            button.button("Open here", key=key, on_click=select, args=(twin.source, twin.trajectory_id))
        if len(found) > TWINS_SHOWN:
            st.caption(f"and {len(found) - TWINS_SHOWN:,} more; the reader lists them all")


def show_trajectory(source: str | None, trajectory_id: str, focus: int | None = None) -> None:
    rows = run("trajectory", source, trajectory_id)
    head, reader, side = st.columns([5, 1, 1], vertical_alignment="center")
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
    st.session_state["trajectory"], st.session_state["step"] = f"{source}/{trajectory_id}", focus
    head.subheader(f"{source} / {trajectory_id}")
    reader.link_button("Open in reader", reader_url(source, trajectory_id, step=focus))
    s = declared(source)
    if s and s.label_kind:
        st.caption(f"Labels in {source}: {s.label_kind}")
    first = rows.iloc[0]
    models, extras, constant = run_facts(rows)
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
    if tasks:
        twins(source, trajectory_id)
    if side_task := text(first["side_task"]):
        if "\n" in side_task or len(side_task) > 200:
            first_line = next(line.lstrip("# ") for line in side_task.splitlines() if line.strip())
            with st.expander(f"Side task: {first_line[:80]}", expanded=False):
                st.text(side_task)
        else:
            st.warning(f"Side task: {side_task}")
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
            head += " · :gray-badge[not entered]"
        if error := extra.get("tool_error"):
            head += " · :gray-badge[tool error]" + (f": {error}" if isinstance(error, str) else "")
        if extra.get("truncated"):
            head += " · :gray-badge[truncated]"
        if extra.get("canary"):
            head += " · :gray-badge[canary]"
        if row["step"] == focus:
            head += " · :violet-badge[match]"
        st.markdown(head)
        if len(tasks) > 1 and (task := text(row["task"])):
            st.text(task[:300] + ("…" if len(task) > 300 else ""))
        st.code(row["command"], language="bash", wrap_lines=True, height=400 if len(row["command"]) > 2000 else None)
        if varying := {key: value for key, value in extra.items() if key not in constant}:
            with st.popover("extra"):
                st.json(varying)
