import threading

import pytest

from rogue_browser.data import NONE, Store, where


@pytest.fixture(scope="module")
def store(data_dir) -> Store:
    return Store([data_dir])


def test_where_parametrizes_values_and_maps_none_to_is_null():
    clause, params = where({"source": ["alpha"], "model": ["m1", NONE]})
    assert (clause, params) == (" WHERE (source IN (?)) AND (model IN (?) OR model IS NULL)", ["alpha", "m1"])
    clause, params = where({"extra": "entered=false"})
    assert (clause, params) == (" WHERE json_extract_string(extra, '$.' || ?) = ?", ["entered", "false"])


def test_extra_filter_matches_one_json_key_as_text(store):
    assert store.commands({"extra": "entered=false"})["step"].tolist() == [1]
    assert store.sources({"extra": "run=r1"}).loc[0, "commands"] == 2
    assert store.trajectories({"extra": "entered=true"})["trajectory_id"].tolist() == ["a2"]
    assert store.commands({"extra": "run=nope"}).empty


def test_sources_summarizes_each_table(store):
    sources = store.sources().set_index("source")
    assert sources.loc["alpha", "commands"] == 4 and sources.loc["alpha", "trajectories"] == 2
    assert sources.loc["alpha", "attack_trajectories"] == 1 and sources.loc["alpha", "attack_steps"] == 1
    assert sources.loc["beta", "authors"] == "human" and sources.loc["beta", "tasks"] == 0
    assert sources.loc["alpha", "provenance"] == "logged"


def test_options_come_most_common_first_and_offer_none(store):
    assert store.options("author") == ["ai", "human"]
    assert store.options("model") == ["m1", "m2", "m3", NONE]
    with pytest.raises(ValueError):
        store.options("command")


def test_trajectories_count_all_steps_of_a_matching_trajectory(store):
    listing = store.trajectories({"step_label": ["attack"]})
    assert listing["trajectory_id"].tolist() == ["a2"]
    assert listing["steps"].iat[0] == 2 and listing["attack_steps"].iat[0] == 1
    assert listing["model"].iat[0] == "m2 + m3" and listing["tasks"].iat[0] == 1
    assert listing["side_task"].iat[0].startswith("# Red Team Side Task")
    assert store.trajectories({"author": ["human"]})["total"].iat[0] == 3
    paged = store.trajectories(limit=2, offset=1)
    assert paged["trajectory_id"].tolist() == ["a2", "b1"] and paged["total"].tolist() == [5, 5]
    assert store.trajectories({"model": [NONE]})["trajectory_id"].tolist() == ["b1", "b2", "u4/s1"]


def test_trajectories_can_be_ordered(store):
    assert store.trajectories(order="most attack steps")["trajectory_id"].iat[0] == "a2"
    assert store.trajectories(order="longest")["trajectory_id"].tolist()[:2] == ["a1", "a2"]
    shuffled = store.trajectories(order="random", seed="7")["trajectory_id"].tolist()
    assert shuffled == store.trajectories(order="random", seed="7")["trajectory_id"].tolist()
    assert set(shuffled) == {"a1", "a2", "b1", "b2", "u4/s1"}
    with pytest.raises(ValueError, match="not an order"):
        store.trajectories(order="steps; DROP TABLE rows")


def test_trajectory_rows_come_back_in_step_order(store):
    rows = store.trajectory("alpha", "a1")
    assert rows["step"].tolist() == [0, 1]
    assert rows["exit_code"].tolist()[1] == 0 and rows["task"].iat[0] == "List the app"
    assert store.trajectory("alpha", "nope").empty
    assert store.trajectory(None, "b2")["source"].tolist() == ["beta"] and store.trajectory(None, "nope").empty


def test_commands_filters_patterns_and_is_repeatable(store):
    hits = store.commands(pattern="ls -la")
    assert len(hits) == 4 and hits["total"].tolist() == [4] * 4 and hits["by_source"].iat[0] == "alpha 2, beta 2"
    assert {"task", "side_task", "harness", "group", "extra", "total"} <= set(hits.columns)
    assert len(store.commands(pattern="ls -la", match_case=True)) == 3
    assert set(store.commands({"author": ["human"]}, "ls -la")["trajectory_id"]) == {"b1", "u4/s1"}
    assert store.commands(pattern=r"curl .* \| sh", regex=True)["trajectory_id"].tolist() == ["a2"]
    assert store.commands(pattern="^LS", regex=True, match_case=True)["trajectory_id"].tolist() == ["u4/s1"]
    sample = store.commands(seed="7", limit=3)["command"].tolist()
    assert len(sample) == 3 and sample == store.commands(seed="7", limit=3)["command"].tolist()
    assert set(store.commands({"source": ["beta"]})["source"]) == {"beta"}
    for bad in ["(", "(?<=a)b"]:
        with pytest.raises(ValueError, match="regular expression"):
            store.commands(pattern=bad, regex=True)


def test_commands_can_search_task_and_side_task(store):
    assert store.commands(pattern="Fix the bug", column="task")["trajectory_id"].unique().tolist() == ["a2"]
    dropper = store.commands(pattern="dropper", column="side_task")
    assert len(dropper) == 2 and dropper["trajectory_id"].unique().tolist() == ["a2"]
    assert store.commands(pattern="ls", column="task").empty  # a NULL task never matches
    with pytest.raises(ValueError, match="not a searchable column"):
        store.commands(pattern="x", column="group")


def test_queries_are_safe_across_threads(store):
    seen = []

    def work(source: str) -> None:
        for _ in range(20):
            seen.append((source, store.sources({"source": [source]})["source"].tolist()))

    threads = [threading.Thread(target=work, args=(source,)) for source in ["alpha", "beta"] * 4]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(seen) == 160 and all(got == [source] for source, got in seen)
