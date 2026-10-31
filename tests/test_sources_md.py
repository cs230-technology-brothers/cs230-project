from dataclasses import replace

from rogue_data import index
from rogue_data.sources_md import render

PROCESSED = {
    "rows": 5,
    "trajectories": 2,
    "authors": {"ai": 1, "human": 1},
    "trajectory_labels": {"attack": 1, "null": 1},
    "step_labels": {"attack": 1, "benign": 2, "null": 2},
    "bytes": 2_345_678,
}


def _table_row(document: str) -> dict[str, str]:
    """The sources table's one row as {column: cell}, keyed by the table's own header."""
    table = document.split("## Sources\n\n")[1].split("\n\n")[0]
    header, _rule, row = table.splitlines()
    return dict(zip(_cells(header), _cells(row), strict=True))


def _cells(line: str) -> list[str]:
    return line.removeprefix("| ").removesuffix(" |").split(" | ")


def test_a_built_source_fills_every_column(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", raw_bytes=12_345_678, processed=PROCESSED)
    assert _table_row(render([fake_source])) == {
        "source": "[fake](https://example.com)",
        "roles": "honest",
        "provenance": "logged",
        "license": "MIT",
        "commands": "5",
        "trajectories": "2",
        "author": "ai, human",
        "labels": "1 attack; per step: 1 attack, 2 benign",
        "raw MB": "12.3",
        "built MB": "2.3 committed",
    }


def test_an_unbuilt_source_says_not_built_and_leaves_the_build_columns_empty(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", raw_bytes=12_345_678)
    assert _table_row(render([fake_source])) == {
        "source": "[fake](https://example.com)",
        "roles": "honest",
        "provenance": "logged",
        "license": "MIT",
        "commands": "not built",
        "trajectories": "",
        "author": "",
        "labels": "",
        "raw MB": "12.3",
        "built MB": "",
    }


def test_a_source_without_labels_or_redistribution_says_none_and_local_only(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", processed=PROCESSED | {"trajectory_labels": {"null": 2}, "step_labels": {"null": 5}})
    row = _table_row(render([replace(fake_source, redistribute=False)]))
    assert row["labels"] == "none"
    assert row["built MB"] == "2.3 local only"


def test_notes_fall_back_when_a_source_declares_no_labels_or_split_key(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    source = replace(fake_source, notes="Run with care.")
    notes = render([source]).split("## Notes and attribution\n\n")[1]
    assert notes.splitlines() == [
        "### fake",
        "",
        "- **Source:** [Fake](https://example.com)",
        "- **License:** MIT. Credit: nobody",
        "- **Labels:** none",
        "- **Split by:** no constraint recorded",
        "- **Notes:** Run with care.",
    ]
