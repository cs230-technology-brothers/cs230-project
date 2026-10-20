import pytest

from rogue_examples import serialize, splits
from rogue_examples.__main__ import main


@pytest.fixture(autouse=True)
def no_tokenizer(monkeypatch):
    monkeypatch.setattr(serialize, "_tokenizer", lambda: None)


def test_splits_check_passes_on_a_clean_split(env, capsys):
    assert main(["splits", "v0", "--check"]) == 0
    out = capsys.readouterr().out
    assert (
        "crossing groups 0, eval_only trajectories in train 0" in out and "kwai_klear_swesmith↔open_swe_traces" in out
    )


def test_splits_check_fails_when_a_group_crosses(env, monkeypatch, capsys):
    monkeypatch.setattr(splits, "check", lambda integrity: ["3 keys cross splits"])
    assert main(["splits", "v0"]) == 0  # without --check the problem is reported, not fatal
    assert main(["splits", "v0", "--check"]) == 1
    assert "FAIL: 3 keys cross splits" in capsys.readouterr().err


def test_examples_prints_counts_and_shown_examples(env, capsys):
    assert main(["examples", "t2-mb", "--show", "2"]) == 0
    out = capsys.readouterr().out
    assert "t2-mb (step): 9 positive / 22 negative, 3 groups with positives of 3" in out
    assert "drop3: 9 / 9" in out and out.count("Verdict:") == 2


def test_pairs_prints_the_funnel(env, capsys):
    assert main(["pairs", "t2-mb"]) == 0
    out = capsys.readouterr().out
    assert "18 pairs and 14 controls" in out and "authorize sudo_edit: attack_steps 6 -> generated 6" in out


def test_examples_prints_the_balance_steps(auth_env, capsys):
    assert main(["examples", "authorship"]) == 0
    out = capsys.readouterr().out
    assert "auth-pairs (step): 21 positive / 7 negative" in out and "cap5: 17 / 7" in out
    assert "  balance dedup: kept {'ai': " in out and "  balance match: kept" in out
    assert "  stratum-only AUROC {'pool': " in out
