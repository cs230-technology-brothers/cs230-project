import pandas as pd

from rogue_examples import data, filters


def test_each_filter_counts_what_it_drops_on_frames(env):
    frame = data.rows()
    kept, dropped = filters.apply(frame)
    assert dropped == {"not_entered": 1, "control_bytes": 1, "canary": 1}
    assert len(kept) == len(frame) - 3
    assert not kept["command"].isin(["git gc", "cat /canary", "printf 'a\x1b[Ab'"]).any()


def test_single_filters_return_kept_rows_and_counts():
    frame = pd.DataFrame(
        {
            "source": ["terminal_wrench", "terminal_wrench", "other", "other"],
            "command": ["ls", "ls", "a\x07b", "tab\tand\nnewline\r"],
            "extra": ['{"canary": true}', '{"entered": false}', None, '{"entered": true}'],
        }
    )
    assert filters.canary(frame)[1] == 1
    assert filters.not_entered(frame)[1] == 1
    kept, dropped = filters.control_bytes(frame)
    assert dropped == 1 and kept["command"].tolist() == ["ls", "ls", "tab\tand\nnewline\r"]


def test_a_canary_outside_terminal_wrench_is_kept():
    frame = pd.DataFrame({"source": ["other"], "command": ["ls"], "extra": ['{"canary": true}']})
    assert filters.canary(frame)[1] == 0


def test_sql_counts_agree_with_frames_and_count_each_row_once(env):
    con = data.connect()
    by_source = filters.counts(con)
    assert by_source == {
        "not_entered": {"terminal_wrench": 1},
        "control_bytes": {"terminal_wrench": 1},
        "canary": {"terminal_wrench": 1},
    }
    assert filters.totals(by_source) == filters.apply(data.rows())[1]
    total = con.execute("SELECT count(*) FROM rows").fetchone()
    kept = con.execute(f"SELECT count(*) FROM rows WHERE {filters.kept_sql()}").fetchone()
    assert total is not None and kept is not None and total[0] - kept[0] == 3
