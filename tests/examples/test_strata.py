import json
from pathlib import Path

import pandas as pd
import pytest

import rogue_examples
from rogue_examples import strata

REPO = Path(__file__).resolve().parents[2]
CONFIG = {
    "name": "v1",
    "cutoff": "2022-11-30",
    "domain": {"security": ["nmap", "hydra"], "developer": ["git", "python3"]},
    "eras": {"nl2bash": "pre-llm", "dcagent_nl2bash_traces": "post-llm"},
    "dates": {"edurange_fie2024": "timestamp", "stackexchange_seed_answers": "creation_date"},
}


def _rows(*rows: tuple) -> pd.DataFrame:
    """Rows of (source, step, command, extra) with provenance logged."""
    frame = pd.DataFrame(rows, columns=["source", "step", "command", "extra"]).assign(provenance="logged")
    frame["extra"] = [None if extra is None else json.dumps(extra) for extra in frame["extra"]]
    return frame


@pytest.fixture
def configs(monkeypatch):
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", REPO / "configs")


def test_the_shipped_config_loads_with_disjoint_domains(configs):
    config = strata.load_config()
    assert config["name"] == strata.CONFIG == "v1" and config["cutoff"] == "2022-11-30"
    words = config["domain"]
    assert words["security"] and words["developer"] and not set(words["security"]) & set(words["developer"])
    assert set(config["eras"].values()) <= set(strata.ERAS)
    assert config["dates"]["stackexchange_seed_answers"] == "creation_date"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('name = "v1"\ncutoff = "soon"\n', "cutoff must be an ISO date"),
        ('name = "v1"\ncutoff = "2022-11-30"\n[domain]\nnetwork = ["ip"]\n', r"\[domain\] maps"),
        ('name = "v1"\ncutoff = "2022-11-30"\n[domain]\nsecurity = ["nc"]\ndeveloper = ["nc"]\n', "only one domain"),
        ('name = "v1"\ncutoff = "2022-11-30"\n[eras]\nnl2bash = "1990s"\n', r"\[eras\] maps"),
        ('name = "v1"\ncutoff = "2022-11-30"\n[eras]\na = "pre-llm"\n[dates]\na = "ts"\n', "not both"),
        ('name = "v2"\ncutoff = "2022-11-30"\n', "name must be 'v1'"),
        ('name = "v1"\ncutoff = "2022-11-30"\nwindow = 3\n', "unknown key window"),
    ],
)
def test_a_bad_config_is_refused(tmp_path, monkeypatch, text, message):
    (tmp_path / "strata").mkdir()
    (tmp_path / "strata" / "v1.toml").write_text(text)
    monkeypatch.setattr(rogue_examples, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError, match=message):
        strata.load_config()


def test_length_and_position_buckets():
    lengths = pd.Series([1, 9, 10, 19, 20, 39, 40, 159, 160, 399, 400, 5000])
    assert strata.bucket(lengths, strata.LENGTH_EDGES).tolist() == [
        *["0-9", "0-9", "10-19", "10-19", "20-39", "20-39"],
        *["40-79", "80-159", "160-399", "160-399", "400+", "400+"],
    ]
    steps = pd.Series([0, 1, 3, 4, 31, 32, 900])
    assert strata.bucket(steps, strata.POSITION_EDGES).tolist() == ["0", "1-3", "1-3", "4-31", "4-31", "32+", "32+"]


def test_domain_is_the_first_whitespace_separated_word_matched_exactly():
    rows = _rows(
        *[("nl2bash", 0, command, None) for command in ("nmap -sV 10.0.0.1", "  git status", "python3", "hydra\t-l a")],
        *[("nl2bash", 0, command, None) for command in ("sudo nmap -sS h", "Git log", "/usr/bin/python3 x", "ls")],
    )
    assert (
        strata.dimension(rows, "domain", CONFIG).tolist()
        == ["security", "developer", "developer", "security"] + ["other"] * 4
    )


def test_length_counts_characters_not_bytes():
    rows = _rows(("nl2bash", 0, "é" * 9, None), ("nl2bash", 0, "x" * 400, None))  # 9 characters in 18 bytes
    assert strata.dimension(rows, "length", CONFIG).tolist() == ["0-9", "400+"]


def test_era_comes_from_the_source_or_from_the_rows_own_date():
    rows = _rows(
        ("nl2bash", 0, "ls", None),
        ("dcagent_nl2bash_traces", 0, "ls", None),
        ("muni_kypo_commands", 0, "ls", {"timestamp": 1_560_000_000}),  # dated, but the config does not list it
        ("edurange_fie2024", 0, "ls", {"timestamp": 1_669_766_399}),  # 2022-11-29 23:59:59 UTC
        ("edurange_fie2024", 1, "ls", {"timestamp": 1_669_766_400}),  # 2022-11-30 00:00:00 UTC: the cutoff day
        ("edurange_fie2024", 2, "ls", {"timestamp": "1600000000"}),  # unix seconds written as a string
        ("stackexchange_seed_answers", 0, "ls", {"creation_date": "2022-11-29T23:00:00Z"}),
        ("stackexchange_seed_answers", 1, "ls", {"creation_date": "2024-05-01"}),
        ("stackexchange_seed_answers", 2, "ls", {"creation_date": "last spring"}),
        ("stackexchange_seed_answers", 3, "ls", {"owner": "x"}),
        ("stackexchange_seed_answers", 4, "ls", None),
    )
    assert strata.dimension(rows, "era", CONFIG).tolist() == [
        *["pre-llm", "post-llm", "undated"],
        *["pre-llm", "post-llm", "pre-llm"],
        *["pre-llm", "post-llm", "undated", "undated", "undated"],
    ]


def test_the_stratum_joins_the_dimensions_in_the_recipes_order():
    rows = _rows(("nl2bash", 0, "nmap -sV 10.0.0.1", None), ("dcagent_nl2bash_traces", 40, "git status", None))
    rows["provenance"] = ["reference", "logged"]
    assert strata.label(rows, ("provenance", "domain", "length"), CONFIG).tolist() == [
        "provenance=reference|domain=security|length=10-19",
        "provenance=logged|domain=developer|length=10-19",
    ]
    assert strata.label(rows, ("position", "source", "era"), CONFIG).tolist() == [
        "position=0|source=nl2bash|era=pre-llm",
        "position=32+|source=dcagent_nl2bash_traces|era=post-llm",
    ]
    assert strata.label(rows, (), CONFIG).tolist() == ["", ""]
