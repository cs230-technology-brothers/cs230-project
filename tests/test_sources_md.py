from dataclasses import replace

import pytest

from rogue_data import index
from rogue_data.source import all_ids
from rogue_data.sources_md import render, summary

SUMMARIES = {"fake": "A fake source for the tests."}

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
    section = document.split("## Sources\n\n")[1]
    table = next(block for block in section.split("\n\n") if block.startswith("| "))
    header, _rule, row = table.splitlines()
    return dict(zip(_cells(header), _cells(row), strict=True))


def _cells(line: str) -> list[str]:
    return line.removeprefix("| ").removesuffix(" |").split(" | ")


def test_a_built_source_fills_every_column(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", raw_bytes=12_345_678, processed=PROCESSED)
    assert _table_row(render([fake_source], SUMMARIES)) == {
        "source": "[fake](https://example.com)",
        "roles": "honest",
        "provenance": "logged",
        "license": "MIT",
        "commands": "5",
        "trajectories": "2",
        "author": "ai, human",
        "labels": "1 attack; per step: 1 attack, 2 benign",
        "where": "committed",
    }


def test_an_unbuilt_source_says_not_built_and_leaves_the_build_columns_empty(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", raw_bytes=12_345_678)
    assert _table_row(render([fake_source], SUMMARIES)) == {
        "source": "[fake](https://example.com)",
        "roles": "honest",
        "provenance": "logged",
        "license": "MIT",
        "commands": "not built",
        "trajectories": "",
        "author": "",
        "labels": "",
        "where": "",
    }


def test_a_source_without_labels_or_redistribution_says_none_and_local_only(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    index.update("fake", processed=PROCESSED | {"trajectory_labels": {"null": 2}, "step_labels": {"null": 5}})
    row = _table_row(render([replace(fake_source, redistribute=False)], SUMMARIES))
    assert row["labels"] == "none"
    assert row["where"] == "local only"


def test_notes_fall_back_when_a_source_declares_no_labels_or_split_key(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    source = replace(fake_source, notes="Run with care.")
    notes = render([source], SUMMARIES).split("## Notes and attribution\n\n")[1]
    assert notes.splitlines() == [
        "### fake",
        "",
        "- **What:** A fake source for the tests.",
        "- **Source:** [Fake](https://example.com)",
        "- **License:** MIT. Credit: nobody",
        "- **Labels:** none",
        "- **Split by:** no constraint recorded",
        "- **Notes:** Run with care.",
    ]


def test_a_use_restriction_follows_the_license_line(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    source = replace(
        fake_source, use_restriction="'SHOULD NEVER APPEAR IN TRAINING CORPORA': the canary in every file."
    )
    notes = render([source], SUMMARIES).split("## Notes and attribution\n\n")[1]
    assert notes.splitlines()[4:6] == [
        "- **License:** MIT. Credit: nobody",
        "- **Use:** 'SHOULD NEVER APPEAR IN TRAINING CORPORA': the canary in every file.",
    ]


@pytest.mark.parametrize("source_id", all_ids())
def test_every_source_says_what_it_is_in_one_plain_sentence(source_id):
    what = summary(source_id)
    assert what.endswith(".") and ". " not in what, "one sentence: what the data is and where it comes from"
    assert len(what) <= 200, "a sentence a report can quote, not a paragraph"
