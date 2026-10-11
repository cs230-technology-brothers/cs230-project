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


def test_sample_is_independent_of_row_order_and_keeps_whole_trajectories():
    rows = _rows(50)
    kept, seen = build.sample_trajectories(rows, 10)
    again, _ = build.sample_trajectories(reversed(rows), 10)
    assert seen == 50 and len(kept) == 10 and set(kept) == set(again)
    assert all(len(steps) == 2 for steps in kept.values())
    everything, _ = build.sample_trajectories(rows, None)
    assert len(everything) == 50


def test_sample_is_a_subset_of_a_larger_sample():
    rows = _rows(50)
    small, _ = build.sample_trajectories(rows, 5)
    large, _ = build.sample_trajectories(rows, 20)
    assert set(small) < set(large)


def test_build_table_orders_scrubs_and_counts(fake_source):
    rows = [
        Row("b", 1, "curl https://bob:hunter2@db.example/x", "ai", trajectory_label="attack", step_label="attack"),
        Row("b", 0, "ls", "ai", trajectory_label="attack", step_label="benign", extra={"z": 1, "a": 2}),
        Row("a", 0, "pwd", "human", group="g1"),
    ]
    table, stats = build.build_table(fake_source, rows)
    assert table.schema == SCHEMA
    out = table.to_pylist()
    assert [(row["trajectory_id"], row["step"]) for row in out] == [("a", 0), ("b", 0), ("b", 1)]
    assert out[2]["command"] == "curl https://bob:<REDACTED:uri_password>@db.example/x"
    assert out[1]["extra"] == json.dumps({"a": 2, "z": 1}) and out[0]["extra"] is None
    assert {row["source"] for row in out} == {"fake"}
    assert stats["rows"] == 3 and stats["trajectories"] == 2 and stats["trajectories_available"] == 2
    assert stats["authors"] == {"ai": 1, "human": 1}
    assert stats["trajectory_labels"] == {"attack": 1, "null": 1}
    assert stats["step_labels"] == {"null": 1, "benign": 1, "attack": 1}
    assert stats["redactions"] == {"uri_password": 1}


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


def test_extra_strings_are_scrubbed_too(fake_source):
    rows = [
        Row("t", 0, "ls", "human", extra={"cwd": "/home/alice/work", "nested": {"mail": "a.b@corp.io"}, "n": 3}),
        Row("t", 1, "pwd", "human", task="Use the key AKIAIOSFODNN7EXAMPLE to deploy."),
    ]
    table, stats = build.build_table(fake_source, rows)
    assert json.loads(table.column("extra")[0].as_py()) == {
        "cwd": "/home/<REDACTED:home_user>/work",
        "nested": {"mail": "<REDACTED:email>"},
        "n": 3,
    }
    assert table.column("task").to_pylist()[1] == "Use the key <REDACTED:aws_access_key> to deploy."
    assert stats["redactions"] == {"home_user": 1, "email": 1, "aws_access_key": 1}


def test_duplicate_steps_are_refused(fake_source):
    with pytest.raises(ValueError, match="duplicate step"):
        build.build_table(fake_source, [Row("t", 0, "ls", "ai"), Row("t", 0, "pwd", "ai")])
