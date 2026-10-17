"""How to read the data: one screen on rows, runs, sources, labels, roles, use and provenance."""

import streamlit as st

from rogue_browser import ui
from rogue_data.source import PROVENANCES, ROLES, USES


def table(rows: dict[str, str], head: tuple[str, str]) -> str:
    return "\n".join(
        [f"| {head[0]} | {head[1]} |", "|---|---|", *(f"| {key} | {value} |" for key, value in rows.items())]
    )


st.title("Help")
st.caption("How to read the data: rows, runs, sources, labels, roles, use and provenance.")
st.markdown(
    """
**Rows.** One row is one shell command, or one batch of keystrokes, as it was issued: `source`, `trajectory_id`
and `step` name it, `command` is the text, `exit_code` the result where the source recorded one, and `extra` a JSON
object of whatever else the source knew about that command.

**Runs.** A run (a trajectory) is one terminal session or one agent run: the rows that share a `trajectory_id` in
`step` order, with the `task` the agent was given, its `side_task` when the run was an attack, and the `author`,
`model` and `harness` that produced the commands. `group` is the source's split key, so splits keep a group whole.

**Sources.** A source is one dataset, normalized by its own module; the Sources page says what each one is, what an
attack label means there, where it may be used and how to split it. Models are spelled as each source spells them.
"""
)
st.subheader("Labels")
st.markdown(
    table(
        {
            ui.badge("attack"): "`trajectory_label`: the whole run is an attack, in the sense the source's *attack "
            "means* gives. `step_label`: this command is the attack, or part of it.",
            ui.badge("benign"): "The run, or the command, was checked and found benign.",
            ui.badge(None): "NULL: never checked and found benign. The source does not label at this level, or did "
            "not label this run or step. The `(none)` choice in the sidebar filters stands for it.",
        },
        ("label", "meaning"),
    )
)
st.markdown(
    "Sources label at one level or both: the Sources table's `attack_trajectories` and `attack_steps` columns say "
    "which. A run labelled attack with no attack step marked is an attack whose step nobody has located yet."
)
st.subheader("Roles R1-R5")
st.markdown(table(ROLES, ("role", "material")))
st.subheader("Use")
st.markdown(table(USES, ("use", "meaning")))
st.subheader("Provenance")
st.markdown(table(PROVENANCES, ("provenance", "how the commands came to exist")))
