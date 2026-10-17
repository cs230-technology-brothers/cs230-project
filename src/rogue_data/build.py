"""Turn a source's raw files into the normalized table and record what came out."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from rogue_data import LOCAL_DIR, PROCESSED_DIR, RAW_DIR, index
from rogue_data.parse import rank
from rogue_data.schema import SCHEMA, Row, validate
from rogue_data.scrub import scrub
from rogue_data.source import Source, load

_scrub = lru_cache(maxsize=1024)(scrub)


def sample_trajectories(rows: Iterable[Row], limit: int | None) -> tuple[dict[str, list[Row]], int]:
    """Group rows by trajectory, keeping the `limit` trajectories with the smallest id hash.

    The choice depends only on the ids, so it is the same on every machine and in any row order.
    Returns the kept trajectories and how many distinct trajectories were seen.
    """
    kept: dict[str, list[Row]] = {}
    ranks: dict[str, str] = {}
    seen: set[str] = set()
    cutoff = None  # largest rank still kept once the sample is full
    for row in rows:
        validate(row)
        seen.add(row.trajectory_id)
        if row.trajectory_id in kept:
            kept[row.trajectory_id].append(row)
            continue
        ranked = rank(row.trajectory_id)
        if cutoff is not None and ranked >= cutoff:
            continue
        kept[row.trajectory_id] = [row]
        ranks[row.trajectory_id] = ranked
        if limit is not None and len(kept) > limit:
            dropped = max(ranks, key=ranks.__getitem__)
            del kept[dropped], ranks[dropped]
        if limit is not None and len(kept) == limit:
            cutoff = max(ranks.values())
    return kept, len(seen)


def _scrubbed(value: Any, found: Counter[str]) -> Any:
    """Scrub every string leaf and count what was replaced; extra values nest dicts and lists."""
    if isinstance(value, str):
        text, hits = _scrub(value)
        found.update(hits)
        return text
    if isinstance(value, dict):
        return {key: _scrubbed(item, found) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrubbed(item, found) for item in value]
    return value


def _to_table(source: Source, rows: list[Row]) -> pa.Table:
    columns = {
        name: [getattr(row, name) for row in rows]
        for name in SCHEMA.names
        if name not in ("source", "provenance", "extra")
    }
    columns["source"] = [source.id] * len(rows)
    columns["provenance"] = [source.provenance] * len(rows)
    columns["extra"] = [json.dumps(row.extra, sort_keys=True) if row.extra else None for row in rows]
    return pa.table(columns, schema=SCHEMA)


def _counts(values: Iterable[str | None]) -> dict[str, int]:
    return dict(Counter("null" if value is None else value for value in values).most_common())


def build_table(source: Source, rows: Iterable[Row]) -> tuple[pa.Table, dict]:
    trajectories, available = sample_trajectories(rows, source.max_trajectories)
    for trajectory_id, steps in trajectories.items():
        if len({row.step for row in steps}) != len(steps):
            raise ValueError(f"trajectory {trajectory_id!r} has duplicate step numbers")
    found: Counter[str] = Counter()
    ordered = [
        replace(row, **{f: _scrubbed(getattr(row, f), found) for f in ("command", "task", "side_task", "extra")})
        for trajectory_id in sorted(trajectories)
        for row in sorted(trajectories[trajectory_id], key=lambda row: row.step)
    ]
    first = [steps[0] for steps in trajectories.values()]
    stats = {
        "rows": len(ordered),
        "trajectories": len(trajectories),
        "trajectories_available": available,
        "authors": _counts(row.author for row in first),
        "trajectory_labels": _counts(row.trajectory_label for row in first),
        "step_labels": _counts(row.step_label for row in ordered),
        "redactions": dict(found),
    }
    return _to_table(source, ordered), stats


def build(source_id: str) -> None:
    source, extract = load(source_id)
    table, stats = build_table(source, extract(RAW_DIR / source_id))
    if table.num_rows == 0:
        raise ValueError(f"{source_id}: extract() produced no rows")
    out_dir, other_dir = (PROCESSED_DIR, LOCAL_DIR) if source.redistribute else (LOCAL_DIR, PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{source_id}.parquet"
    # 64 MB dictionary pages keep the repeated task and command strings dictionary-encoded past the default 1 MB
    pq.write_table(table, path, compression="zstd", compression_level=12, dictionary_pagesize_limit=64 << 20)
    (other_dir / path.name).unlink(missing_ok=True)  # a source whose license position changed moves, not copies
    stats |= {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": index.sha256(path)}
    index.update(source_id, processed=stats)
    print(
        f"  {stats['rows']} commands in {stats['trajectories']} of {stats['trajectories_available']} trajectories"
        f" -> {path} ({path.stat().st_size / 1e6:.1f} MB)"
    )
