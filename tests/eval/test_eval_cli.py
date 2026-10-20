import json

import pytest

from rogue_eval import budget
from rogue_eval.__main__ import main
from rogue_eval.gates import log_entries


def test_decide_prints_every_verdict(lab, capsys):
    assert main(["decide"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["id", "due", "status", "detail"] and len(lines) == 14
    assert lines[6].split()[:5] == ["D6", "2026-10-24,", "2026-10-28", "no", "evidence"]


def test_decide_record_appends_a_dated_entry_to_the_log(lab, write_exp, mb, predict, capsys):
    name = write_exp(predict(mb))
    args = ["decide", "D7", "--record", "--option", "Thresholds from each test set's own source", "--by", "kj"]
    assert main([*args, "--note", "per-source thresholds", "--exp", name]) == 0
    assert "appended to decisions/log.md" in capsys.readouterr().out
    *_, entry = log_entries(lab / "decisions" / "log.md")  # after the committed D5 rule-change entry
    assert entry["id"] == "D7" and entry["title"] == "Metrics, targets and thresholds"
    assert entry["by"] == "kj" and entry["experiments"] == name and entry["note"] == "per-source thresholds"
    assert entry["option"] == "Thresholds from each test set's own source"
    assert entry["verdict"] == "open: admissible: t2-mb: TPR@1%" and entry["recorded"].startswith(entry["date"])
    main(["decide", "D7"])
    assert "D7   2026-10-25              pass" in capsys.readouterr().out


def test_decide_record_refuses_without_an_option_or_with_unknown_experiments(lab):
    log = (lab / "decisions" / "log.md").read_text()
    with pytest.raises(SystemExit):
        main(["decide", "D7", "--record"])
    with pytest.raises(SystemExit):
        main(["decide", "D3", "D4", "--record", "--option", "x"])
    with pytest.raises(SystemExit):
        main(["decide", "D7", "--record", "--option", "x", "--exp", "nope"])
    with pytest.raises(SystemExit):
        main(["decide", "D14"])
    assert (lab / "decisions" / "log.md").read_text() == log


def test_results_rebuilds_the_table_and_prints_it(lab, write_exp, mb, predict, capsys):
    main(["results"])
    assert "no results yet" in capsys.readouterr().out
    name = write_exp(predict(mb))
    (lab / "results" / "results.csv").write_text((lab / "results" / "results.csv").read_text().splitlines()[0] + "\n")
    assert main(["results"]) == 0
    out = capsys.readouterr().out
    assert name in out and "1416" in out
    assert len((lab / "results" / "results.csv").read_text().splitlines()) == 5


def test_compare_prints_the_paired_difference(write_exp, mb, predict, capsys):
    a = write_exp(predict(mb, shift=1.0), arm="tfidf_blind")
    b = write_exp(predict(mb, shift=3.0), arm="tfidf_aware")
    assert main(["compare", a, b, "--test-set", "t2-mb", "--n", "100"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["exp_a"] == a and result["diff"] > 0


def test_budget_exits_nonzero_past_the_guard(lab, capsys):
    budget.record("x", "aws", 10.0, 20.0)
    assert main(["budget", "--plan", "1.5"]) == 0
    assert capsys.readouterr().out == "ok: ledger $20.00 + planned $1.50 = $21.50, within the $22.00 guard\n"
    assert main(["budget", "--plan", "2.5"]) == 1
    assert budget.spent() == 20.0
