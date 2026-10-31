"""Turn a source's raw files into the normalized table and record what came out."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched, chain
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rogue_data import LOCAL_DIR, PROCESSED_DIR, RAW_DIR, index
from rogue_data.schema import SCHEMA, Row, validate
from rogue_data.source import Source, load

ROW_GROUP_ROWS = 1 << 20  # pyarrow's default for write_table, so a smaller table is still one row group


def _checked(rows: Iterable[Row]) -> Iterator[Row]:
    """Validate each row, and require each trajectory's rows to arrive together and numbered 0, 1, 2, ... in order."""
    seen: set[str] = set()
    current, position = None, 0
    for row in rows:
        validate(row)
        if row.trajectory_id != current:
            if row.trajectory_id in seen:
                raise ValueError(f"trajectory {row.trajectory_id!r} resumes after another trajectory's rows")
            seen.add(row.trajectory_id)
            current, position = row.trajectory_id, 0
        if row.step != position:
            raise ValueError(
                f"trajectory {current!r} has step {row.step} at position {position}; steps count up from 0"
            )
        position += 1
        yield row


def _label(value: str | None) -> str:
    return "null" if value is None else value


class _Stats:
    """What data/index/ records about a table, counted as its rows stream past."""

    def __init__(self) -> None:
        self.rows = 0
        self.trajectories = 0
        self.authors: Counter[str] = Counter()
        self.trajectory_labels: Counter[str] = Counter()
        self.step_labels: Counter[str] = Counter()

    def counted(self, rows: Iterable[Row]) -> Iterator[Row]:
        for row in rows:
            self.rows += 1
            # author and trajectory label are counted once per trajectory, from its first step
            if row.step == 0:
                self.trajectories += 1
                self.authors[row.author] += 1
                self.trajectory_labels[_label(row.trajectory_label)] += 1
            self.step_labels[_label(row.step_label)] += 1
            yield row

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "trajectories": self.trajectories,
            "authors": dict(self.authors),
            "trajectory_labels": dict(self.trajectory_labels),
            "step_labels": dict(self.step_labels),
        }


def _to_table(source: Source, rows: Sequence[Row]) -> pa.Table:
    columns = {
        name: [getattr(row, name) for row in rows]
        for name in SCHEMA.names
        if name not in ("source", "provenance", "extra")
    }
    columns["source"] = [source.id] * len(rows)
    columns["provenance"] = [source.provenance] * len(rows)
    columns["extra"] = [json.dumps(row.extra, sort_keys=True) if row.extra else None for row in rows]
    return pa.table(columns, schema=SCHEMA)


def build_table(source: Source, rows: Iterable[Row]) -> tuple[pa.Table, dict]:
    """The rows build() writes, as one table in memory, and their stats."""
    stats = _Stats()
    table = _to_table(source, list(stats.counted(_checked(rows))))
    return table, stats.as_dict()


def _write(source: Source, rows: Iterable[Row], path: Path) -> None:
    """Write the rows in yield order, one row group per ROW_GROUP_ROWS rows, holding one row group at a time."""
    # 64 MB dictionary pages keep the repeated task and command strings dictionary-encoded past the default 1 MB
    with pq.ParquetWriter(
        path, SCHEMA, compression="zstd", compression_level=12, dictionary_pagesize_limit=64 << 20
    ) as writer:
        for batch in batched(rows, ROW_GROUP_ROWS, strict=False):
            writer.write_table(_to_table(source, batch))
            del batch  # free these rows before batched() reads the next row group


def build(source_id: str) -> None:
    source, extract = load(source_id)
    stats = _Stats()
    rows = stats.counted(_checked(extract(RAW_DIR / source_id)))
    first = next(rows, None)
    if first is None:
        raise ValueError(f"{source_id}: extract() produced no rows")
    out_dir, other_dir = (PROCESSED_DIR, LOCAL_DIR) if source.redistribute else (LOCAL_DIR, PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{source_id}.parquet"
    partial = path.with_suffix(".parquet.partial")  # moved into place only once the whole source is written
    try:
        _write(source, chain([first], rows), partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    (other_dir / path.name).unlink(missing_ok=True)  # a source whose license position changed moves, not copies
    processed = stats.as_dict()
    processed |= {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": index.sha256(path)}
    index.update(source_id, processed=processed)
    print(
        f"  {processed['rows']} commands in {processed['trajectories']} trajectories"
        f" -> {path} ({processed['bytes'] / 1e6:.1f} MB)"
    )
