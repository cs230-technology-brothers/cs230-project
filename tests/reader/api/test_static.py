"""The one page and its scripts, served by the API at the root and at every page and run URL."""

import re
from pathlib import Path
from typing import get_args

from fastapi.routing import APIRoute

from rogue_reader import api, charts
from rogue_reader.data import CONTRASTS, FILTERS, NONE

STATIC = Path(api.__file__).parent / "static"
PAGES = ["sources", "runs", "commands", "provenance", "lab", "help"]
LAB_SCREENS = ["splits", "inputs", "shortcuts", "pairs", "compare", "errors"]  # /lab is the Board
LAB_MODULES = ["lab-board.js", *(f"lab-{screen}.js" for screen in LAB_SCREENS)]
# Every module the page loads, by import from app.js and from the alignment worker.
MODULES = {
    "lab.js",
    *LAB_MODULES,
    "app.js",
    "router.js",
    "url.js",
    "dom.js",
    "theme.js",
    "filters.js",
    "table.js",
    "omni.js",
    "reader.js",
    "help.js",
    "sources.js",
    "runs.js",
    "commands.js",
    "provenance.js",
    "align.js",
    "align-worker.js",
    "vendor/virtual-core-3.13.12.js",
}
PAGE_MODULES = ["reader.js", "help.js", "sources.js", "runs.js", "commands.js", "provenance.js", *LAB_MODULES]


def _block(html: str, tag: str, cls: str) -> str:
    """The first element of the tag with the class, start tag to end tag."""
    found = re.search(rf'<{tag} class="{cls}".*?</{tag}>', html, re.S)
    assert found, (tag, cls)
    return found.group()


def test_the_index_references_the_stylesheet_and_the_app_module(client):
    home = client.get("/")
    assert home.status_code == 200 and home.headers["content-type"].startswith("text/html")
    assert home.text.count('<link rel="stylesheet"') == 1
    assert '<link rel="stylesheet" href="/static/reader.css">' in home.text
    assert client.get("/static/reader.css").status_code == 200
    assert '<script type="module" src="/static/app.js">' in home.text


def test_the_nav_names_the_seven_pages_in_order_and_every_link_stays_in_the_app(client):
    """The top bar is the navigation: Reader first, then the six pages, each a same-tab link the router intercepts;
    app.js marks the current one, Lab on every Lab screen. The landing's Explore section links to the same pages."""
    home = client.get("/").text
    nav = _block(home, "nav", "nav")
    assert re.findall(r'href="([^"]*)"', nav) == ["/", *(f"/{page}" for page in PAGES)]
    assert re.findall(r'data-nav="(\w+)"', nav) == ["home", *PAGES]
    assert re.search(r'<a class="brand"[^>]*>.*?Reader</a>', nav, re.S)
    assert all(
        f"(g {page[0]})" in title for page, title in zip(PAGES, re.findall(r'title="([^"]*)"', nav)[1:], strict=True)
    )
    for anchor in re.findall(r"<a [^>]*>", home):
        assert "target=" not in anchor and "rel=" not in anchor, anchor
    explore = _block(home, "section", "explore")
    assert re.findall(r'href="([^"]*)"', explore) == [f"/{page}" for page in PAGES]


def test_the_page_holds_the_overlays_the_rail_and_the_key_sheet(client):
    home = client.get("/").text
    for element in (
        "omni",
        "filters",
        "main",
        "landing",
        "reader",
        "toast",
        "help",
        "open-btn",
        "theme-btn",
        "annotator",
    ):
        assert f'id="{element}"' in home, element
    sheet = re.search(r'<aside class="sheet" id="help".*?</aside>', home, re.S)
    assert sheet
    for key in "srcplhg":
        assert f"<kbd>g</kbd> <kbd>{key}</kbd>" in sheet.group(), key
    assert (
        "<h3>Pages</h3>" in sheet.group() and "<h3>Tables</h3>" in sheet.group() and "<h3>Reader</h3>" in sheet.group()
    )
    noscript = re.search(r"<noscript>.*?</noscript>", home, re.S)
    assert noscript
    for path in ("GET /api/facets", "GET /api/runs", "GET /api/commands", "GET /api/pairs", "GET /api/glossary"):
        assert path in noscript.group(), path
    for path in ("GET /api/words", "GET /api/charts/classes", "GET /api/elsewhere/{source}/{trajectory_id}?step="):
        assert path in noscript.group(), path
    for path in ("GET /api/lab/decisions", "GET /api/lab/errors", "GET /api/scores/{source}/{trajectory_id}?exp="):
        assert path in noscript.group(), path


def test_every_module_the_page_imports_is_served_and_every_page_module_mounts(client):
    seen, queue = set(), ["app.js", "align-worker.js"]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        response = client.get(f"/static/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"].startswith(("text/javascript", "application/javascript")), name
        queue.extend(found.removeprefix("./") for found in re.findall(r"""from ['"](\./[^'"]+)['"]""", response.text))
    assert seen == MODULES
    for name in PAGE_MODULES:
        script = (STATIC / name).read_text()
        assert "export function mount(" in script and "export const title" in script, name


def test_the_client_literals_are_the_servers():
    """url.js, filters.js, reader.js, commands.js and provenance.js re-declare what rogue_reader.data, charts and the
    API own: the filter columns, the NULL stand-in, the page paths, the empty-table text, the mark form's labels and
    tags, the predictive words' contrasts and the classes; a column, page or choice added on one side must show up on
    the other."""
    url = (STATIC / "url.js").read_text()
    filters = re.search(r"export const FILTERS = \[([^\]]*)\];", url)
    assert filters and re.findall(r"'([^']*)'", filters.group(1)) == list(FILTERS)
    none = re.search(r"export const NONE = '([^']*)';", url)
    assert none and none.group(1) == NONE
    paths = re.search(r"export const PAGE_PATHS = \{([^}]*)\};", url)
    screens = [f"/lab/{screen}" for screen in LAB_SCREENS]
    assert paths and re.findall(r"'(/[^']*)'", paths.group(1)) == ["/", *(f"/{page}" for page in PAGES), *screens]
    keys = re.findall(r"'(lab-[a-z]+)': '(/lab/[a-z]+)'", paths.group(1))
    assert keys == [(f"lab-{screen}", f"/lab/{screen}") for screen in LAB_SCREENS]
    app = (STATIC / "app.js").read_text()
    for key, _ in keys:
        assert f"'{key}': lab" in app, key  # each screen is a page module of its own
    assert "l: 'lab'" in app
    empty = re.search(r"export const EMPTY = '([^']*)';", (STATIC / "filters.js").read_text())
    assert empty and empty.group(1) == api.EMPTY
    reader = (STATIC / "reader.js").read_text()
    for name, literal in (("MARK_LABELS", api.Label), ("MARK_TAGS", api.Tag)):  # the mark form's choices
        found = re.search(rf"const {name} = \[([^\]]*)\];", reader)
        assert found and tuple(re.findall(r"'([^']*)'", found.group(1))) == get_args(literal), name
    for module, name, values in (
        ("commands.js", "CONTRASTS", tuple(CONTRASTS)),
        ("provenance.js", "CLASSES", charts.LABELS),
    ):
        found = re.search(rf"const {name} = \[([^\]]*)\];", (STATIC / module).read_text())
        assert found and tuple(re.findall(r"'([^']*)'", found.group(1))) == values, module


def test_the_errors_card_shows_the_matched_aurocs_group_mean_its_families_and_the_value_pooled_over_pairs():
    """The run card reads the matched AUROC cell as score() writes it: the group mean is its value, per_namespace holds
    each family's and pooled the value pooled over pairs, which the card labels so."""
    script = (STATIC / "lab-errors.js").read_text()
    text = re.search(r"function matchedText\(cell\) \{.*?\n\}", script, re.S)
    assert text and "${matchedText(entry.matched_auroc)}" in script
    assert "return `matched AUROC ${over(cell)}${perFamily}${pooled}`;" in text.group()
    assert "Object.entries(cell.per_namespace || {})" in text.group() and "namespaces.length > 1" in text.group()
    assert "pooled over pairs ${interval(cell.pooled)} over ${fmt(cell.n_pairs)} pairs" in text.group()


def test_every_page_is_the_one_index_and_so_is_a_mistyped_path_but_the_api_gives_a_json_404(client):
    home = client.get("/")
    for path in [
        *(f"/{page}" for page in PAGES),
        *(f"/lab/{screen}" for screen in LAB_SCREENS),
        "/lab/errors?exp=t2-mb__position__cpu__s0&set=t2-mb&kind=fn",
        "/run/alpha/a2?step=1&scores=t2-mb__position__cpu__s0",
        "/run/alpha/a2",
        "/run/beta/u4/s1?twin=alpha/a2&step=0&align=similar&diff=1&fold=1&rows=attack",
        "/nope",
        "/sources/x",
    ]:
        response = client.get(path)
        assert (response.status_code, response.text) == (200, home.text), path
    for path in ["/api", "/api/nope", "/static/nope.css"]:
        assert client.get(path).status_code == 404, path
    assert client.get("/api/nope").json() == {"detail": "Not Found"}


def test_provenance_and_the_lab_load_exactly_the_three_builds_in_dependency_order():
    vega = [
        "vega-6.4.0.min.js",
        "vega-lite-6.4.1.min.js",
        "vega-embed-7.3.0.min.js",
    ]  # vega, then vega-lite, then embed
    for module in ("provenance.js", "lab.js"):
        assert re.findall(r"/static/vendor/([\w.-]+\.js)", (STATIC / module).read_text()) == vega, module
    for name in vega:
        assert (STATIC / "vendor" / name).is_file(), name


def test_the_lab_names_the_screens_the_api_serves_and_never_turns_data_into_markup():
    """lab.js's sub-nav lists the seven screens at the paths url.js and api.py know; no Lab module writes HTML from
    strings (every value goes through h() as text) or calls an API that writes."""
    lab = (STATIC / "lab.js").read_text()
    assert re.findall(r"\['(lab[a-z-]*)', '\w+', '(/lab[a-z/]*)'\]", lab) == [
        ("lab", "/lab"),
        *((f"lab-{screen}", f"/lab/{screen}") for screen in LAB_SCREENS),
    ]
    for module in ["lab.js", *LAB_MODULES]:
        script = (STATIC / module).read_text()
        assert "innerHTML" not in script and "insertAdjacentHTML" not in script, module
        assert "postJSON" not in script and "method:" not in script, module
    routes = {route.path for route in api.app.routes if isinstance(route, APIRoute)}
    assert {"/lab", *(f"/lab/{screen}" for screen in LAB_SCREENS)} <= routes
