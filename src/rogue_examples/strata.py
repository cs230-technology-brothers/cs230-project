"""Stratum dimensions per row, from the row's source, provenance, step, command and extra, with the token lists, eras
and date fields in configs/strata/v1.toml:
  source      the source id
  provenance  the source's provenance
  domain      the command's first whitespace-separated word on the security or developer list, else "other"
  length      the command's characters: 0-9, 10-19, 20-39, 40-79, 80-159, 160-399 or 400+
  position    the step: 0, 1-3, 4-31 or 32+
  era         "pre-llm" or "post-llm": the source's era in the config, or for a source it lists under [dates], the
              row's date in that extra field (unix seconds or an ISO date) against the cutoff; "undated" otherwise
A row's stratum is a recipe's balance.by dimensions as "dim=value|dim=value", in the recipe's order, and empty when it
names none.
"""

import json
import tomllib
from collections.abc import Callable
from datetime import UTC, date, datetime
from functools import reduce
from typing import Any

import numpy as np
import pandas as pd

import rogue_examples

CONFIG = "v1"
DIMENSIONS = ("source", "provenance", "domain", "length", "position", "era")
DOMAINS = ("security", "developer")  # every other first word is "other"
ERAS = ("pre-llm", "post-llm")  # a row neither names is "undated"
LENGTH_EDGES = (10, 20, 40, 80, 160, 400)
POSITION_EDGES = (1, 4, 32)
CONFIG_KEYS = {"name", "cutoff", "domain", "eras", "dates"}


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def load_config(name: str = CONFIG) -> dict[str, Any]:
    file = rogue_examples.CONFIG_DIR / "strata" / f"{name}.toml"
    if not file.exists():
        raise FileNotFoundError(f"no strata config {file}")
    config = tomllib.loads(file.read_text(encoding="utf-8"))
    problems = [f"unknown key {key}" for key in sorted(set(config) - CONFIG_KEYS)]
    if config.get("name") != name:
        problems.append(f"name must be {name!r}")
    try:
        date.fromisoformat(str(config.get("cutoff")))
    except ValueError:
        problems.append("cutoff must be an ISO date")
    domain = config.get("domain", {})
    if not set(domain) <= set(DOMAINS) or not all(_strings(tokens) for tokens in domain.values()):
        problems.append(f"[domain] maps {list(DOMAINS)} to lists of words")
    elif set(domain.get(DOMAINS[0], [])) & set(domain.get(DOMAINS[1], [])):
        problems.append("a word may sit in only one domain")
    eras, dates = config.get("eras", {}), config.get("dates", {})
    if not all(era in ERAS for era in eras.values()):
        problems.append(f"[eras] maps sources to one of {list(ERAS)}")
    if not all(isinstance(key, str) for key in dates.values()):
        problems.append("[dates] maps sources to the extra field holding the row's date")
    if set(eras) & set(dates):
        problems.append("a source takes its era from [eras] or from [dates], not both")
    if problems:
        raise ValueError(f"{file}: " + "; ".join(problems))
    return config


def bucket(values: pd.Series, edges: tuple[int, ...]) -> pd.Series:
    """Each value's bucket between the edges: "a-b", "a" for a bucket of one value, and "<last edge>+" above."""
    lows = (0, *edges)
    names = [
        f"{low}+" if i == len(edges) else f"{low}" if edges[i] - 1 == low else f"{low}-{edges[i] - 1}"
        for i, low in enumerate(lows)
    ]
    found = np.searchsorted(np.asarray(edges), values.to_numpy(dtype="int64"), side="right")
    return pd.Series(np.asarray(names, dtype=object)[found], index=values.index)


def _day(value: Any) -> date | None:
    """A date from unix seconds or an ISO date or timestamp (its first 10 characters); None for anything else."""
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    try:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return datetime.fromtimestamp(value, UTC).date()
        return date.fromisoformat(value[:10]) if isinstance(value, str) else None
    except (OverflowError, OSError, ValueError):
        return None


def _era_of(extra: Any, key: str, cutoff: date) -> str:
    found = _day(json.loads(extra).get(key)) if isinstance(extra, str) else None
    return "undated" if found is None else "pre-llm" if found < cutoff else "post-llm"


def _era(rows: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    era = rows["source"].map(config.get("eras", {})).fillna("undated")
    cutoff = date.fromisoformat(str(config["cutoff"]))
    for source, key in config.get("dates", {}).items():
        dated = rows["source"] == source
        if dated.any():
            era[dated] = [_era_of(extra, key, cutoff) for extra in rows.loc[dated, "extra"]]
    return era


def _domain(rows: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    words = {word: name for name in DOMAINS for word in config.get("domain", {}).get(name, [])}
    return rows["command"].str.split(n=1).str[0].map(words).fillna("other")


DIMENSION: dict[str, Callable[[pd.DataFrame, dict[str, Any]], pd.Series]] = {
    "source": lambda rows, _: rows["source"],
    "provenance": lambda rows, _: rows["provenance"],
    "domain": _domain,
    "length": lambda rows, _: bucket(rows["command"].str.len(), LENGTH_EDGES),
    "position": lambda rows, _: bucket(rows["step"], POSITION_EDGES),
    "era": _era,
}


def dimension(rows: pd.DataFrame, name: str, config: dict[str, Any]) -> pd.Series:
    """One dimension's value per row; rows need source, provenance, step, command and extra."""
    return DIMENSION[name](rows, config).astype(str)


def label(rows: pd.DataFrame, by: tuple[str, ...], config: dict[str, Any]) -> pd.Series:
    """Each row's stratum: the dimensions in `by` as "dim=value|dim=value", empty when `by` is."""
    if not by:
        return pd.Series("", index=rows.index, dtype=object)
    return reduce(lambda a, b: a + "|" + b, (f"{name}=" + dimension(rows, name, config) for name in by))
