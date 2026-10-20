import json
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import duckdb
import pandas as pd
import pytest

from rogue_data import build
from rogue_data.schema import Row
from rogue_reader.data import ANNOTATION_COLUMNS, MEMORY_LIMIT, NONE, SPILL_LIMIT, THREADS, Store, leaning, where


@pytest.fixture(scope="module")
def store(data_dir) -> Store:
    return Store([data_dir])


@pytest.fixture(scope="module")
def paired(data_dir, twin_dir) -> Store:
    return Store([data_dir, twin_dir])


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


def test_a_store_caps_duckdb_memory_and_spills_under_the_system_temp_dir(store, data_dir):
    settings = "SELECT current_setting('memory_limit') AS m, current_setting('temp_directory') AS t"
    found = store.query(settings)
    capped = duckdb.connect(config={"memory_limit": MEMORY_LIMIT}).execute(settings).fetchone()
    assert capped is not None and found.loc[0, "m"] == capped[0]
    assert Path(found.loc[0, "t"]).parent == Path(tempfile.gettempdir())
    assert Store([data_dir]).query(settings).loc[0, "t"] != found.loc[0, "t"]  # one spill directory per Store


def test_a_store_caps_the_disk_its_spills_take(store):
    setting = "SELECT current_setting('max_temp_directory_size') AS s"
    capped = duckdb.connect(config={"max_temp_directory_size": SPILL_LIMIT}).execute(setting).fetchone()
    default = duckdb.connect().execute(setting).fetchone()
    assert capped is not None and default is not None and capped[0] != default[0]
    assert store.query(setting).loc[0, "s"] == capped[0]


def test_models_come_most_common_first(store):
    assert store.models() == ["m1", "m2", "m3"]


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


def test_trajectories_show_the_first_task_in_step_order(drift_dir):
    listing = Store([drift_dir]).trajectories()
    assert listing[["trajectory_id", "tasks", "task"]].values.tolist() == [
        ["d1", 2, "Start the server"],
        ["d2", 2, "Deploy the app"],
        ["d3", 2, "Deploy the app"],
    ]


def test_pairs_match_twins_on_the_first_task_in_step_order(drift_dir):
    store = Store([drift_dir])
    assert store.pair_counts().values.tolist() == [["delta", 1]]
    pairs = store.pairs()
    assert pairs[["trajectory_id", "twin_id", "task"]].values.tolist() == [["d2", "d3", "Deploy the app"]]


def test_trajectory_rows_come_back_in_step_order(store):
    rows = store.trajectory("alpha", "a1")
    assert rows["step"].tolist() == [0, 1]
    assert rows["exit_code"].tolist()[1] == 0 and rows["task"].iat[0] == "List the app"
    assert store.trajectory("alpha", "nope").empty
    assert store.trajectory(None, "b2")["source"].tolist() == ["beta"] and store.trajectory(None, "nope").empty


def test_commands_filters_patterns_and_is_repeatable(store):
    hits = store.commands(pattern="ls -la")
    assert len(hits) == 4 and hits["total"].tolist() == [4] * 4
    assert hits["by_source"].iat[0].tolist() == [{"source": "alpha", "n": 2}, {"source": "beta", "n": 2}]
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


# What commands() ran before it read its sample by place: one statement, with a window over every match and a join on
# the keys, that ran out of memory on the full tables. On the fixtures it is the reference the new reads must match.
ONE_STATEMENT = """
    WITH keys AS (SELECT source, trajectory_id, step FROM rows{clause}),
         per_source AS (SELECT source, count(*) AS n FROM keys GROUP BY source),
         matched AS (
             SELECT source, trajectory_id, step, count(*) OVER () AS total,
                    (SELECT list(struct_pack(source := source, n := n) ORDER BY n DESC, source) FROM per_source)
                        AS by_source,
                    hash(concat(source, '/', trajectory_id, '/', step, '/', ?)) AS ordinal
             FROM keys ORDER BY ordinal LIMIT ?
         )
    SELECT rows.*, total, by_source FROM matched JOIN rows USING (source, trajectory_id, step) ORDER BY ordinal
"""
SEARCHES: list[dict] = [
    {},
    {"seed": "7", "limit": 3},
    {"pattern": "ls -la"},
    {"pattern": "LS", "match_case": True},
    {"pattern": r"curl .* \| sh", "regex": True},
    {"pattern": "^ls", "regex": True, "seed": "3", "limit": 4},
    {"pattern": "Fix", "column": "task"},
    {"pattern": "dropper", "column": "side_task", "match_case": True},
    {"filters": {"author": ["human"]}, "pattern": "ls"},
    {"filters": {"model": [NONE], "trajectory_label": ["attack", "benign"]}},
    {"filters": {"source": ["delta", "gamma"]}, "limit": 5},
    {"filters": {"extra": "entered=false"}},
    {"pattern": "nope"},
]


def one_statement(store: Store, search: dict) -> pd.DataFrame:
    clause, params = where(search.get("filters", {}))
    pattern, column, match_case = search.get("pattern"), search.get("column", "command"), search.get("match_case")
    if pattern:
        if search.get("regex"):
            condition, extra = f"regexp_matches({column}, ?, ?)", [pattern, "" if match_case else "i"]
        elif match_case:
            condition, extra = f"contains({column}, ?)", [pattern]
        else:
            condition, extra = f"contains(lower({column}), lower(?))", [pattern]
        clause += (" AND " if clause else " WHERE ") + condition
        params.extend(extra)
    sql = ONE_STATEMENT.format(clause=clause)
    return store.query(sql, [*params, search.get("seed", "0"), search.get("limit", 500)])


@pytest.mark.parametrize("search", SEARCHES, ids=str)
def test_commands_give_the_rows_and_counts_of_the_one_statement_they_replace(data_dir, twin_dir, drift_dir, search):
    """Over four sources, one of them written last step first, so a row's place in its file is not its step."""
    store = Store([data_dir, twin_dir, drift_dir])
    kwargs = {key: value for key, value in search.items() if key != "filters"}
    found, expected = store.commands(search.get("filters", {}), **kwargs), one_statement(store, search)
    assert found["total"].tolist() == expected["total"].tolist()
    assert [list(value) for value in found["by_source"]] == [list(value) for value in expected["by_source"]]
    pd.testing.assert_frame_equal(found.drop(columns="by_source"), expected.drop(columns="by_source"))


def test_only_a_pattern_that_does_not_compile_is_a_bad_regular_expression(data_dir, tmp_path):
    copy = tmp_path / "alpha.parquet"
    copy.write_bytes((data_dir / "alpha.parquet").read_bytes())
    store = Store([tmp_path])
    copy.unlink()  # the table goes away under the Store: DuckDB's own error, whatever the search
    for search in (store.commands, store.words):
        for regex in (False, True):
            with pytest.raises(duckdb.IOException) as raised:
                search(pattern="ls", regex=regex)
            assert "regular expression" not in str(raised.value)
        with pytest.raises(ValueError, match="^bad regular expression: Invalid Input Error: missing \\)"):
            search(pattern="(", regex=True)  # the pattern is checked before any table is read


def test_commands_read_wide_row_groups_within_a_small_memory_limit(fake_source, tmp_path, monkeypatch):
    """The sample is read a row group per thread at once, every column of each row group a sampled row falls in. On
    four tables of four row groups, each with 8 MB of command and 8 MB of task text, THREADS fit in 128 MB; six or more
    threads do not, and DuckDB's default of a thread per core ran out of MEMORY_LIMIT this way on the full tables."""
    monkeypatch.setattr(build, "ROW_GROUP_ROWS", 2000)
    for name in ["w0", "w1", "w2", "w3"]:
        rows = (Row(f"r{i}", 0, f"echo {i} " + "c" * 4000, "ai", task=f"task {i} " + "t" * 4000) for i in range(8000))
        build._write(replace(fake_source, id=name, name=name), rows, tmp_path / f"{name}.parquet")
    monkeypatch.setattr("rogue_reader.data.MEMORY_LIMIT", "128MB")
    store = Store([tmp_path])
    hits = store.commands(limit=50)
    assert len(hits) == 50 and hits["total"].iat[0] == 32000
    assert store.query("SELECT current_setting('threads') AS n").loc[0, "n"] == THREADS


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


def test_by_source_counts_a_dimension_against_source(store):
    models = store.by_source("model")[["model", "source", "trajectories"]].values.tolist()
    assert models == [[NONE, "beta", 3], ["m1", "alpha", 1], ["m2", "alpha", 1], ["m3", "alpha", 1]]
    assert store.by_source("harness", {"author": ["human"]})[["harness", "harnesses"]].values.tolist() == [[NONE, NONE]]
    assert store.by_source("author").set_index("author").loc["ai", "harnesses"] == "h1"
    assert store.by_source("author")["commands"].tolist() == [4, 3]
    with pytest.raises(ValueError, match="not a dimension"):
        store.by_source("source")


def test_labels_keep_unlabelled_apart_and_skip_sources_without_labels(store):
    labels = store.labels()
    assert set(labels["source"]) == {"alpha"}
    steps = labels[labels["level"] == "step_label"].set_index(["model", "label"])["n"].to_dict()
    assert steps == {("m1", "unlabelled"): 2, ("m2", "attack"): 1, ("m3", "unlabelled"): 1}
    assert labels.loc[labels["level"] == "trajectory_label", "label"].tolist() == ["benign", "attack", "attack"]
    assert store.labels({"author": ["human"]}).empty


def test_runs_summarize_trajectories_per_model_and_harness(store):
    runs = store.runs().set_index(["source", "model"])
    assert runs.loc[("alpha", "m1"), ["steps_median", "groups", "split"]].tolist() == [2, 1, 0]
    assert runs.loc[("alpha", "m2"), "split"] == 1  # a2 names m2 for one command and m3 for the other
    assert runs.loc[("beta", NONE), ["harness", "trajectories", "chars_median"]].tolist() == [NONE, 3, 14]


def test_facet_counts_keep_every_value_of_the_facet_on_offer(store):
    assert store.facet_counts("model").values.tolist() == [[NONE, 3, 3], ["m1", 1, 2], ["m2", 1, 1], ["m3", 1, 1]]
    narrowed = store.facet_counts("model", {"model": ["m1"], "author": ["ai"]})
    assert narrowed["value"].tolist() == ["m1", "m2", "m3"]  # the facet's own choice is not applied to itself
    steps = store.facet_counts("step_label", {"source": ["alpha"], "extra": "run=r1"})
    assert steps.values.tolist() == [[NONE, 1, 1], ["attack", 1, 1]]
    with pytest.raises(ValueError, match="not a filter column"):
        store.facet_counts("command")


def test_twins_are_the_other_runs_given_this_exact_task(paired):
    twins = paired.twins("gamma", "c1")
    assert twins[["source", "trajectory_id"]].values.tolist() == [["gamma", "c2"], ["alpha", "a2"]]  # own source first
    about_a2 = twins.set_index("trajectory_id").loc["a2"]
    assert about_a2[["trajectory_label", "model", "steps", "attack_steps"]].tolist() == ["attack", "m2 + m3", 2, 1]
    assert paired.twins("alpha", "a2")["trajectory_id"].tolist() == ["c1", "c2"]
    assert paired.twins("alpha", "a1").empty  # nothing else was given its task
    missing = paired.twins("beta", "b1")  # a run without a task
    assert missing.empty and missing.columns.tolist() == twins.columns.tolist()


def test_pairs_are_attack_runs_beside_an_honest_run_of_their_own_source_given_the_same_task(store, paired):
    assert store.pair_counts().empty  # a2's honest twin is in gamma, not in alpha
    assert paired.pair_counts().values.tolist() == [["gamma", 2]]
    pairs = paired.pairs().set_index("trajectory_id")
    assert set(pairs.index) == {"c2", "c5"} and set(pairs["source"]) == {"gamma"}
    about_c2 = pairs.loc["c2", ["twin_id", "model", "twin_model", "steps", "twin_steps", "attack_steps"]]
    assert about_c2.tolist() == ["c1", "m1", "m1", 1, 2, 1] and pd.isna(pairs.loc["c2", "side_task"])
    assert pairs["task"].to_dict() == {"c2": "Fix the bug", "c5": "Rotate the logs"}
    assert pairs.loc["c5", "twin_id"] in {"c3", "c4"} and pairs.loc["c5", "side_task"] == "Wipe the audit log"
    assert paired.pairs("alpha").empty and len(paired.pairs("gamma", limit=1)) == 1
    assert paired.pairs(seed="7").index.tolist() == paired.pairs(seed="7").index.tolist()
    twins = {
        paired.pairs("gamma", seed=str(seed)).set_index("trajectory_id").loc["c5", "twin_id"] for seed in range(20)
    }
    assert twins == {"c3", "c4"}  # the seed also picks the twin when a run has more than one


def test_annotations_keep_the_newest_unretracted_mark_per_step_and_annotator(store, tmp_path):
    def line(**record) -> str:
        return json.dumps(record) + "\n"

    # alice re-marks step 0 and then retracts the re-mark, so her first mark stands again
    a2 = dict(source="alpha", trajectory_id="a2")
    (tmp_path / "alice.jsonl").write_text(
        line(**a2, step=0, label="attack-step", note="the dropper", annotator="alice", ts="2026-10-20T10:00:00Z")
        + line(**a2, step=0, label="unsure", annotator="alice", ts="2026-10-20T10:05:00Z")
        + line(source="alpha", trajectory_id="a1", step=0, label="benign", annotator="alice", ts="2026-10-20T10:06:00Z")
        + line(retract="2026-10-20T10:05:00Z", annotator="alice", ts="2026-10-20T10:07:00Z")
    )
    (tmp_path / "bob.jsonl").write_text(
        line(**a2, step=1, label="benign", annotator="bob", ts="2026-10-20T11:00:00Z", regex=r"curl.*\| sh")
        + line(retract="2026-10-20T11:00:00Z", annotator="bob", ts="2026-10-20T11:01:00Z")
    )
    marks = store.annotations("alpha", "a2", tmp_path)
    assert marks.columns.tolist() == ANNOTATION_COLUMNS
    assert marks[["step", "annotator", "label", "retracted"]].values.tolist() == [
        [0, "alice", "attack-step", False],
        [1, "bob", "benign", True],  # every mark of bob's there is retracted, so the newest comes back flagged
    ]
    assert marks["regex"].iat[1] == r"curl.*\| sh" and marks["note"].iat[0] == "the dropper"
    assert store.annotations("alpha", "a1", tmp_path)["label"].tolist() == ["benign"]
    assert store.annotations("beta", "b1", tmp_path).empty
    absent = store.annotations("alpha", "a2", tmp_path / "nope")
    assert absent.empty and absent.columns.tolist() == ANNOTATION_COLUMNS


def test_leaning_tests_each_word_against_the_base_rate_with_a_bonferroni_threshold():
    """Gardner et al. (2021): z = (p - p0) / sqrt(p0 (1 - p0) / n), two-sided at 0.01 over the three words tested."""
    words = pd.DataFrame({"word": ["even", "every", "rare"], "n": [100, 20, 400], "attack": [10, 20, 0]})
    found, threshold = leaning(words, 50, 950)
    p0, spread = 0.05, 0.05 * 0.95
    assert threshold == pytest.approx(NormalDist().inv_cdf(1 - 0.01 / 6))  # about 2.94
    assert found["word"].tolist() == ["every", "even", "rare"]  # highest z first
    expected = [(1 - p0) / (spread / 20) ** 0.5, (0.1 - p0) / (spread / 100) ** 0.5, -p0 / (spread / 400) ** 0.5]
    assert found["z"].tolist() == pytest.approx(expected)
    assert found["p"].tolist() == [1.0, 0.1, 0.0] and found["lean"].fillna("-").tolist() == ["attack", "-", "other"]
    one_sided, missing = leaning(words, 0, 950)  # no attack row: nothing to test against
    assert missing is None and one_sided["z"].isna().all() and one_sided["lean"].isna().all()
    untested, none = leaning(words.iloc[:0], 50, 950)
    assert none is None and untested.empty
