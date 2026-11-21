"""The one page and its scripts, served by the API at the root and at every page and run URL."""

import re
from pathlib import Path

from rogue_reader import api
from rogue_reader.data import FILTERS, NONE

STATIC = Path(api.__file__).parent / "static"
PAGES = ["sources", "runs", "commands", "provenance", "help"]
# Every module the page loads, by import from app.js and from the alignment worker.
MODULES = {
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
PAGE_MODULES = ["reader.js", "help.js", "sources.js", "runs.js", "commands.js", "provenance.js"]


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


def test_the_nav_names_the_six_pages_in_order_and_every_link_stays_in_the_app(client):
    """The top bar is the navigation: Reader first, then the five pages, each a same-tab link the router intercepts;
    app.js marks the current one. The landing's Explore section links to the same five pages."""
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
    for key in "srcphg":
        assert f"<kbd>g</kbd> <kbd>{key}</kbd>" in sheet.group(), key
    assert (
        "<h3>Pages</h3>" in sheet.group() and "<h3>Tables</h3>" in sheet.group() and "<h3>Reader</h3>" in sheet.group()
    )
    noscript = re.search(r"<noscript>.*?</noscript>", home, re.S)
    assert noscript
    for path in ("GET /api/facets", "GET /api/runs", "GET /api/commands", "GET /api/pairs", "GET /api/glossary"):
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
    """url.js and filters.js re-declare what rogue_reader.data and the API own: the filter columns, the NULL stand-in,
    the page paths and the empty-table text; a column or page added on one side must show up on the other."""
    url = (STATIC / "url.js").read_text()
    filters = re.search(r"export const FILTERS = \[([^\]]*)\];", url)
    assert filters and re.findall(r"'([^']*)'", filters.group(1)) == list(FILTERS)
    none = re.search(r"export const NONE = '([^']*)';", url)
    assert none and none.group(1) == NONE
    paths = re.search(r"export const PAGE_PATHS = \{([^}]*)\};", url)
    assert paths and re.findall(r"'(/[^']*)'", paths.group(1)) == ["/", *(f"/{page}" for page in PAGES)]
    empty = re.search(r"export const EMPTY = '([^']*)';", (STATIC / "filters.js").read_text())
    assert empty and empty.group(1) == api.EMPTY


def test_every_page_is_the_one_index_and_so_is_a_mistyped_path_but_the_api_gives_a_json_404(client):
    home = client.get("/")
    for path in [
        *(f"/{page}" for page in PAGES),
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


def test_provenance_loads_exactly_the_three_builds_in_dependency_order():
    script = (STATIC / "provenance.js").read_text()
    vega = [
        "vega-6.4.0.min.js",
        "vega-lite-6.4.1.min.js",
        "vega-embed-7.3.0.min.js",
    ]  # vega, then vega-lite, then embed
    assert re.findall(r"/static/vendor/([\w.-]+\.js)", script) == vega
    for name in vega:
        assert (STATIC / "vendor" / name).is_file(), name
