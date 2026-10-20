"""The frozen split: trajectories linked by any shared key form one component, and each component lands on one side.

Keys, joined by union-find over trajectories: the namespaced, normalized group (lowercase, "/" as "__"), the task text
(lowercase, whitespace collapsed), the command of a single-command source (every trajectory one step) and
extra.instance_id. A component goes to train, dev or test by the sha256 of the salt and its first member, with the
fractions in configs/splits/<name>.toml; a component holding a source the config lists as eval_only goes to test, so
nothing it touches is trained on. Sources it lists as baseline are not forced (recipes refuse them as training
sources); integrity.json reports how many sit in train and how many train components they share with other sources.
Rows the filters drop take no part.

data/splits/<hash>/ holds manifest.json, assignments.parquet (source, trajectory_id, component, split) and
integrity.json (crossing groups, eval_only and baseline trajectories in train, key merges, verbatim test-in-train
overlap, filter counts, the largest component). The hash covers the config and the input files' sha256.
"""

import json
import time
import tomllib
from collections import Counter
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

import rogue_examples
from rogue_examples import RANK_SPAN, data, digest, filters, lab_dir, rank, write_json

SPLITS = ("train", "dev", "test")
RULES = ("group", "task", "command", "instance_id")
HELD_OUT = ("eval_only", "baseline")  # the source lists that keep a source out of training
CONFIG_KEYS = {"name", "salt", "keys", "fractions", "namespaces", *HELD_OUT}
KEY = ["source", "trajectory_id"]
NORMALIZED_TEXT = "lower(trim(regexp_replace({column}, '\\s+', ' ', 'g')))"


def load_config(name: str = "v0") -> dict[str, Any]:
    file = rogue_examples.CONFIG_DIR / "splits" / f"{name}.toml"
    if not file.exists():
        raise FileNotFoundError(f"no split config {file}")
    config = tomllib.loads(file.read_text(encoding="utf-8"))
    problems = [f"unknown key {key}" for key in sorted(set(config) - CONFIG_KEYS)]
    if config.get("name") != name:
        problems.append(f"name must be {name!r}")
    if not set(config.get("keys", ())) <= set(RULES) or not config.get("keys"):
        problems.append(f"keys must be a non-empty subset of {list(RULES)}")
    fractions = config.get("fractions", {})
    if set(fractions) != set(SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9:
        problems.append(f"fractions must give {list(SPLITS)} and sum to 1")
    listed = [source for sources in config.get("namespaces", {}).values() for source in sources]
    if len(listed) != len(set(listed)):
        problems.append("a source may sit in only one namespace")
    held = [config.get(kind, []) for kind in HELD_OUT]
    if not all(isinstance(sources, list) and all(isinstance(s, str) for s in sources) for sources in held):
        problems.append(f"{' and '.join(HELD_OUT)} must be lists of source ids")
    elif set(held[0]) & set(held[1]):
        problems.append("a source may be eval_only or baseline, not both")
    if problems:
        raise ValueError(f"{file}: " + "; ".join(problems))
    return config


def held_out(name: str = "v0") -> dict[str, str]:
    """The sources the split config keeps out of training, each mapped to "eval_only" or "baseline"."""
    config = load_config(name)
    return {source: kind for kind in HELD_OUT for source in config.get(kind, [])}


def namespaces(config: dict[str, Any]) -> pd.DataFrame:
    pairs = [(source, space) for space, sources in config.get("namespaces", {}).items() for source in sources]
    return pd.DataFrame(pairs, columns=["source", "namespace"]).astype(str)


def connect(name: str = "v0") -> duckdb.DuckDBPyConnection:
    """A connection with `rows`, a `kept` view of the rows that pass the filters, and the config's `namespaces`."""
    con = data.connect()
    con.register("namespaces", namespaces(load_config(name)))
    con.execute(f"CREATE TEMP VIEW kept AS SELECT * FROM rows WHERE {filters.kept_sql()}")
    return con


def split_hash(config: dict[str, Any], inputs: dict[str, str]) -> str:
    return digest({"config": config, "inputs": inputs})


def directory(hash: str) -> Path:
    return lab_dir() / "splits" / hash


def _keys(con: duckdb.DuckDBPyConnection, rules: list[str]) -> pd.DataFrame:
    """One line per trajectory and key value, for each rule."""
    queries = {
        "group": """
            SELECT DISTINCT k.source, k.trajectory_id, 'group' AS rule,
                   coalesce(ns.namespace, k.source) || ':' || lower(replace(k."group", '/', '__')) AS key
            FROM kept k LEFT JOIN namespaces ns ON ns.source = k.source WHERE k."group" IS NOT NULL
        """,
        "task": f"""
            WITH runs AS (SELECT DISTINCT source, trajectory_id, task FROM rows WHERE {filters.kept_sql()}
                          AND task IS NOT NULL),
                 texts AS (SELECT task, md5({NORMALIZED_TEXT.format(column="task")}) AS key
                           FROM (SELECT DISTINCT task FROM runs))
            SELECT runs.source, runs.trajectory_id, 'task' AS rule, texts.key
            FROM runs JOIN texts USING (task) WHERE texts.key <> md5('')
        """,
        "command": f"""
            WITH single AS (SELECT source FROM kept GROUP BY source HAVING count(*) = count(DISTINCT trajectory_id))
            SELECT DISTINCT source, trajectory_id, 'command' AS rule,
                   md5(trim(regexp_replace(command, '\\s+', ' ', 'g'))) AS key
            FROM rows WHERE {filters.kept_sql()} AND source IN (SELECT source FROM single)
        """,
        "instance_id": """
            SELECT DISTINCT source, trajectory_id, 'instance_id' AS rule, instance_id AS key
            FROM kept WHERE instance_id IS NOT NULL
        """,
    }
    return con.execute(" UNION ALL ".join(f"SELECT * FROM ({queries[rule]})" for rule in rules)).df()


def components(nodes: pd.DataFrame, keys: pd.DataFrame, rules: list[str]) -> tuple[pd.Series, dict[str, int]]:
    """Union-find: each node's component (its smallest "source/trajectory_id" member) and how many merges each
    rule made, rules applied in order."""
    order = {rule: position for position, rule in enumerate(rules)}
    linked = keys.merge(nodes[KEY].reset_index(names="node"), on=KEY)
    linked = linked.assign(order=linked["rule"].map(order)).sort_values(["order", "key", "node"], kind="stable")
    parent = list(range(len(nodes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    merges = dict.fromkeys(rules, 0)
    previous: tuple[str, str] | None = None
    last = -1
    for rule, key, node in zip(linked["rule"], linked["key"], linked["node"], strict=True):
        if previous == (rule, key):
            a, b = find(last), find(node)
            if a != b:
                parent[max(a, b)] = min(a, b)
                merges[rule] += 1
        previous, last = (rule, key), node
    names = nodes["source"] + "/" + nodes["trajectory_id"]
    roots = pd.Series([find(i) for i in range(len(nodes))], index=nodes.index)
    return names.groupby(roots).transform("min"), merges


def _assign(config: dict[str, Any], component: pd.Series, eval_only: pd.Series) -> pd.Series:
    """train, dev or test per node: test for components holding an eval_only source, else by hash bucket."""
    forced = set(component[eval_only])
    edges, total = [], 0.0
    for name in SPLITS:
        total += config["fractions"][name]
        edges.append((total, name))

    def side(name: str) -> str:
        if name in forced:
            return "test"
        bucket = rank(config["salt"], name) / RANK_SPAN
        return next((split for edge, split in edges if bucket < edge), SPLITS[-1])

    sides = {name: side(name) for name in component.unique()}
    return component.map(sides)


def _cross_source(keys: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per rule, the number of key values shared by each pair of sources."""
    out: dict[str, dict[str, int]] = {}
    sources = keys.drop_duplicates(["rule", "key", "source"]).groupby(["rule", "key"])["source"].agg(list)
    for (rule, _key), members in zip(sources.index.tolist(), sources.tolist(), strict=True):
        if len(members) < 2:
            continue
        counts = out.setdefault(str(rule), {})
        for a, b in combinations(sorted(members), 2):
            counts[f"{a}↔{b}"] = counts.get(f"{a}↔{b}", 0) + 1
    return {rule: dict(sorted(pairs.items(), key=lambda item: (-item[1], item[0]))) for rule, pairs in out.items()}


def _verbatim(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, float]]:
    found = con.execute(
        """
        WITH a AS (SELECT k.source, k.command_hash, s.split
                   FROM kept k JOIN assignments s USING (source, trajectory_id)),
             seen AS (SELECT DISTINCT command_hash FROM a WHERE split = 'train')
        SELECT a.source, count(*) AS test_rows, count(seen.command_hash) AS seen_in_train
        FROM a LEFT JOIN seen ON seen.command_hash = a.command_hash WHERE a.split = 'test'
        GROUP BY a.source ORDER BY a.source
        """
    ).fetchall()
    return {source: {"test_rows": n, "seen_in_train": seen, "share": seen / n} for source, n, seen in found}


def _baseline(assignments: pd.DataFrame, sources: list[str]) -> dict[str, Any]:
    """Baseline trajectories in train, and the train components that mix a baseline source with others."""
    train = assignments[assignments["split"] == "train"]
    baseline = train["source"].isin(sources)
    flags = baseline.groupby(train["component"]).agg(["any", "all"])
    return {
        "baseline_sources": sources,
        "baseline_in_train": int(baseline.sum()),
        "baseline_shared_train_components": int((flags["any"] & ~flags["all"]).sum()),
    }


def check(integrity: dict[str, Any]) -> list[str]:
    """What makes a split unusable: any group crossing sides, or an eval_only row in train."""
    problems = []
    if integrity["crossing_groups"]:
        problems.append(f"{integrity['crossing_groups']} keys cross splits")
    if integrity["eval_only_in_train"]:
        problems.append(f"{integrity['eval_only_in_train']} eval_only trajectories are in train")
    return problems


def build(name: str = "v0") -> dict[str, Any]:
    """Build the split and write its folder; returns the manifest with the integrity checks under "integrity"."""
    started = time.monotonic()
    config = load_config(name)
    inputs = data.hashes()
    hash = split_hash(config, inputs)
    con = data.connect()
    con.register("namespaces", namespaces(config))
    dropped = filters.counts(con)
    con.execute(
        f"""
        CREATE TEMP TABLE kept AS
        SELECT source, trajectory_id, "group", json_extract_string(extra, '$.instance_id') AS instance_id,
               md5_number(command) AS command_hash
        FROM rows WHERE {filters.kept_sql()}
        """
    )
    nodes = con.execute(
        "SELECT source, trajectory_id, count(*) AS rows FROM kept GROUP BY ALL ORDER BY source, trajectory_id"
    ).df()
    rules = list(config["keys"])
    keys = _keys(con, rules)
    component, merges = components(nodes, keys, rules)
    present = set(nodes["source"])
    eval_only_sources = sorted(present.intersection(config.get("eval_only", [])))
    baseline_sources = sorted(present.intersection(config.get("baseline", [])))
    eval_only = nodes["source"].isin(eval_only_sources)
    assignments = nodes[KEY].assign(component=component, split=_assign(config, component, eval_only))
    con.register("assignments", assignments)

    sided = keys.merge(assignments[[*KEY, "split"]], on=KEY)
    crossing = sided.groupby(["rule", "key"])["split"].nunique().gt(1).groupby(level="rule").sum()
    shared = keys.groupby(["rule", "key"]).size().gt(1).groupby(level="rule").sum()
    cross_source = _cross_source(keys)
    sizes = (
        nodes.assign(component=component).groupby("component").agg(trajectories=("rows", "size"), rows=("rows", "sum"))
    )
    largest = sizes.sort_values(["rows", "trajectories"], ascending=False).index[0]
    members = nodes[component == largest]
    integrity = {
        "hash": hash,
        "salt": config["salt"],
        "crossing_groups": int(crossing.sum()),
        "crossing_by_rule": {rule: int(crossing.get(rule, 0)) for rule in rules},
        "eval_only_sources": eval_only_sources,
        "eval_only_in_train": int((eval_only & (assignments["split"] == "train")).sum()),
        **_baseline(assignments, baseline_sources),
        "key_merges": {
            rule: {
                "shared_keys": int(shared.get(rule, 0)),
                "merges": merges[rule],
                "cross_source": cross_source.get(rule, {}),
            }
            for rule in rules
        },
        "verbatim_overlap": _verbatim(con),
        "filter_counts": filters.totals(dropped),
        "filter_counts_by_source": dropped,
        "largest_component": {
            "component": largest,
            "trajectories": int(sizes.loc[largest, "trajectories"]),
            "rows": int(sizes.loc[largest, "rows"]),
            "by_source": dict(Counter(members["source"]).most_common()),
        },
        "inputs": inputs,
    }
    per_source = nodes.assign(split=assignments["split"]).groupby(["source", "split"])["rows"].agg(["size", "sum"])
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for (source, side), (trajectories, n) in per_source.iterrows():
        counts.setdefault(str(source), {})[str(side)] = {"trajectories": int(trajectories), "rows": int(n)}
    manifest = {
        "hash": hash,
        "config": name,
        "settings": config,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": inputs,
        "trajectories": len(nodes),
        "components": int(component.nunique()),
        "splits": {side: int((assignments["split"] == side).sum()) for side in SPLITS},
        "counts": counts,
        "seconds": round(time.monotonic() - started, 1),
    }
    out = directory(hash)
    out.mkdir(parents=True, exist_ok=True)
    assignments.to_parquet(out / "assignments.parquet", index=False)
    write_json(out / "integrity.json", integrity)
    write_json(out / "manifest.json", manifest)
    return manifest | {"integrity": integrity}


def ensure(name: str = "v0") -> tuple[str, pd.DataFrame]:
    """The current split's hash and assignments, building it when its folder does not exist yet; raises when the
    split fails its integrity check, since a leaking split blocks every number."""
    hash = split_hash(load_config(name), data.hashes())
    folder = directory(hash)
    if not (folder / "assignments.parquet").exists() or not (folder / "integrity.json").exists():
        build(name)
    problems = check(json.loads((folder / "integrity.json").read_text(encoding="utf-8")))
    if problems:
        raise ValueError(f"split {hash} fails its integrity check: {'; '.join(problems)} (just splits {name} --check)")
    return hash, pd.read_parquet(folder / "assignments.parquet")
