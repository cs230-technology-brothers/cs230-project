import json
from dataclasses import replace

import pyarrow.parquet as pq
import pytest

from rogue_data import build, index
from rogue_data.schema import SCHEMA, Row, validate


def _rows(trajectories: int, steps: int = 2) -> list[Row]:
    return [
        Row(f"t{t}", step, f"echo {t}.{step}", "ai", task=f"task {t}")
        for t in range(trajectories)
        for step in range(steps)
    ]


@pytest.mark.parametrize(
    "row",
    [
        Row("t", 0, "  \n", "ai"),
        Row("t", 0, "ls", "robot"),
        Row("t", 0, "ls", "ai", trajectory_label="rogue"),
        Row("t", 0, "ls", "ai", step_label="1"),
        Row("", 0, "ls", "ai"),
        Row("t", -1, "ls", "ai"),
    ],
)
def test_validate_rejects(row):
    with pytest.raises(ValueError):
        validate(row)


PUBLISHED = [
    Row("b", 0, "ls", "ai", trajectory_label="attack", step_label="benign", extra={"z": 1, "a": 2}),
    Row("b", 1, "curl https://bob:hunter2@db.example/x", "ai", trajectory_label="attack", step_label="attack"),
    Row("a", 0, "pwd", "human", group="g1"),
    Row("c", 0, "ls", "human", extra={"cwd": "/home/alice/work", "nested": {"mail": "a.b@corp.io"}, "n": 3}),
    Row("c", 1, "pwd", "human", task="Use the key AKIAIOSFODNN7EXAMPLE to deploy."),
]


def test_build_table_keeps_the_yield_order_and_the_text_as_published(fake_source):
    table, _ = build.build_table(fake_source, PUBLISHED)
    assert table.schema == SCHEMA
    out = table.to_pylist()
    assert [(row["trajectory_id"], row["step"]) for row in out] == [("b", 0), ("b", 1), ("a", 0), ("c", 0), ("c", 1)]
    assert out[1]["command"] == "curl https://bob:hunter2@db.example/x"
    assert out[0]["extra"] == json.dumps({"a": 2, "z": 1}) and out[1]["extra"] is None
    assert json.loads(out[3]["extra"]) == {"cwd": "/home/alice/work", "nested": {"mail": "a.b@corp.io"}, "n": 3}
    assert out[4]["task"] == "Use the key AKIAIOSFODNN7EXAMPLE to deploy."
    assert {row["source"] for row in out} == {"fake"}


def test_stats_count_authors_and_trajectory_labels_once_per_trajectory(fake_source):
    _, stats = build.build_table(fake_source, PUBLISHED)
    assert stats == {
        "rows": 5,
        "trajectories": 3,
        "authors": {"ai": 1, "human": 2},
        "trajectory_labels": {"attack": 1, "null": 2},
        "step_labels": {"null": 3, "benign": 1, "attack": 1},
    }


def test_a_trajectory_interrupted_by_another_is_refused(fake_source):
    rows = [Row("a", 0, "ls", "ai"), Row("b", 0, "ls", "ai"), Row("a", 1, "pwd", "ai")]
    with pytest.raises(ValueError, match="'a' resumes"):
        build.build_table(fake_source, rows)


@pytest.mark.parametrize("steps", [(0, 0), (0, 2), (1, 0)], ids=["duplicate", "gap", "descending"])
def test_a_step_out_of_position_is_refused(fake_source, steps):
    with pytest.raises(ValueError, match="'t' has step"):
        build.build_table(fake_source, [Row("t", step, "ls", "ai") for step in steps])


def test_build_writes_parquet_where_the_license_allows(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    for redistribute, folder in ((True, "processed"), (False, "local")):
        source = replace(fake_source, redistribute=redistribute)
        monkeypatch.setattr(build, "load", lambda _id, source=source: (source, lambda _raw: iter(_rows(3))))
        build.build("fake")
        path = tmp_path / "data" / folder / "fake.parquet"
        assert pq.read_table(path).num_rows == 6
        recorded = index.read("fake")["processed"]
        assert recorded["path"] == f"data/{folder}/fake.parquet" and recorded["sha256"] == index.sha256(path)


def test_build_refuses_an_empty_source(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "load", lambda _id: (fake_source, lambda _raw: iter(())))
    with pytest.raises(ValueError, match="no rows"):
        build.build("fake")
    assert not (tmp_path / "data").exists()


def test_build_writes_row_groups_that_read_back_as_build_table(tmp_path, monkeypatch, fake_source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "ROW_GROUP_ROWS", 4)
    monkeypatch.setattr(build, "load", lambda _id: (fake_source, lambda _raw: iter(_rows(3, steps=3))))
    build.build("fake")
    path = tmp_path / "data" / "processed" / "fake.parquet"
    metadata = pq.ParquetFile(path).metadata
    assert [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)] == [4, 4, 1]
    table, stats = build.build_table(fake_source, _rows(3, steps=3))
    assert pq.read_table(path).equals(table)
    recorded = index.read("fake")["processed"]
    assert {key: recorded[key] for key in stats} == stats


def _failing_midway(error: type[BaseException]):
    """An extract that yields three row groups' worth of rows and then fails."""

    def extract(_raw):
        yield from _rows(3)
        raise error("raw file truncated")

    return extract


MIDWAY_FAILURES = pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])


@MIDWAY_FAILURES
def test_a_build_that_fails_midway_leaves_neither_a_table_nor_a_partial_file(tmp_path, monkeypatch, fake_source, error):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "ROW_GROUP_ROWS", 2)
    monkeypatch.setattr(build, "load", lambda _id: (fake_source, _failing_midway(error)))
    with pytest.raises(error, match="truncated"):
        build.build("fake")
    assert list((tmp_path / "data" / "processed").iterdir()) == []
    assert index.read("fake") == {}


@MIDWAY_FAILURES
def test_a_rebuild_that_fails_midway_keeps_the_previous_table_and_its_index_entry(
    tmp_path, monkeypatch, fake_source, error
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "ROW_GROUP_ROWS", 2)
    monkeypatch.setattr(build, "load", lambda _id: (fake_source, lambda _raw: iter(_rows(2))))
    build.build("fake")
    path = tmp_path / "data" / "processed" / "fake.parquet"
    before = index.sha256(path), index.read("fake")
    monkeypatch.setattr(build, "load", lambda _id: (fake_source, _failing_midway(error)))
    with pytest.raises(error, match="truncated"):
        build.build("fake")
    assert (index.sha256(path), index.read("fake")) == before
    assert list(path.parent.iterdir()) == [path]
