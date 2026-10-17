"""Browse the normalized shell-command tables: `just browse`.

The frame around the pages in views/: the page config, the navigation, the sidebar filters that apply everywhere,
and the rule that a page's own controls leave the URL and the session when the page changes. The scripts are not in
a directory called pages/, which Streamlit would take for its older multipage convention and run on their own. The
navigation is drawn by hand so the pair reader, a separate app, can head the list.
"""

import streamlit as st

from rogue_browser import ui
from rogue_browser.data import ENV

st.set_page_config(page_title="Rogue data browser", layout="wide")
pages = {name: ui.view(name) for name in ui.TITLES}
page = st.navigation(list(pages.values()), position="hidden")  # ty: ignore[call-non-callable]  # a package to it
if landing := st.session_state.pop("landing", None):  # a start button or a chart click asked for another page
    name, state = landing
    st.switch_page(pages[name], query_params=state)  # the URL carries the state, so the landing run seeds from it
current = next(name for name, item in pages.items() if item is page)
if st.session_state.get("page") != current:
    ui.forget_locals(current)
    st.session_state["page"] = current
ui.nav(pages)
try:
    ui.store()
except FileNotFoundError as error:
    st.error(f"{error}. The browser reads parquet files from data/processed and data/local, or from {ENV}.")
    st.stop()
ui.sidebar()
page.run()
