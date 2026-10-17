"""The reader page and its scripts are served by the API, at the root and at every run URL."""

import hashlib
import re
from pathlib import Path

from rogue_reader import api

STATIC = Path(api.__file__).parent / "static"


def test_the_index_references_the_reader_script_and_stylesheet(client):
    home = client.get("/")
    assert home.status_code == 200 and home.headers["content-type"].startswith("text/html")
    assert '<script type="module" src="/static/reader.js">' in home.text
    assert '<link rel="stylesheet" href="/static/reader.css">' in home.text
    assert client.get("/run/alpha/a2").text == home.text
    assert client.get("/run/beta/u4/s1?twin=alpha/a2&step=0&align=similar&diff=1&fold=1&rows=attack").text == home.text
    assert client.get("/static/nope.js").status_code == 404


def test_every_module_the_page_imports_is_served(client):
    assert client.get("/static/reader.css").status_code == 200
    seen, queue = set(), ["reader.js", "align-worker.js"]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        response = client.get(f"/static/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"].startswith(("text/javascript", "application/javascript")), name
        queue.extend(found.removeprefix("./") for found in re.findall(r"from '(\./[^']+)'", response.text))
    assert {"align.js", "dom.js", "vendor/virtual-core-3.13.12.js"} <= seen


def test_the_vendored_script_matches_its_recorded_hash():
    table = (STATIC / "vendor" / "VENDOR.md").read_text()
    rows = [line for line in table.splitlines() if line.startswith("| `")]
    assert rows, "VENDOR.md lists no files"
    for row in rows:
        found = re.fullmatch(r"\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|", row)
        assert found, row
        name, digest = found.groups()
        assert hashlib.sha256((STATIC / "vendor" / name).read_bytes()).hexdigest() == digest, name
