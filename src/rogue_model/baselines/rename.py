"""The rename audit (`python -m rogue_model.baselines rename RECIPE [--seed N]`): how much tfidf_blind's numbers on the
t2-mb pack rest on names that only the BashArena environment defines, in runs/_audit/<recipe>/rename.json:

  {"schema_version": 1, "recipe", "recipe_hash", "split_hash", "examples_hash", "created", "arm", "seed",
   "selection": {"token", "test", "base_rate", "tokens", "alpha", "p_max", "namespace", "outside_commands",
                 "flagged": [{"token", "n", "n_pos", "share", "p", "outside", "name": bool}], "names": [str]},
   "rewrites": {"<rewrite>": str},
   "results": {"original" | "<rewrite>": {"overall": CELL, "families": {"<side_task_name>": CELL},
               "naming": {"attack_naming" | "attack_other" | "negative_naming" | "negative_other": {"n", "above"}}}}}
  CELL: {"n_pos", "n_neg", "auroc": {"value", "lo", "hi"}, "tpr": the TPR cell at 1% FPR,
         "delta": {"auroc" | "tpr": {"diff", "lo", "hi"}}}, delta under a rewrite only, against the original

The names come from the data, after Gardner et al. (2021): a token is a maximal run of letters, digits, "_", "." and
"-" that starts and ends with a letter, digit or "_" (manage-sudo.sh is one token, a path splits at "/"), counted once
per pending command of the pack. A token is flagged when its share of attack steps is above the pack's base rate by a
one-sided exact binomial test, Bonferroni-corrected at ALPHA over every token tested; Gardner et al. test against a
uniform label distribution, but attack steps are a minority of the pack, so the base rate is the null. A flagged token
is a name when it holds a letter (an address such as 167.172.48.16 is none; the ipv4 and catalogue probes cover those)
and occurs in no kept command of any source outside the MonitoringBench namespace of the split config. Shell verbs,
flags, sudoers keywords, standard paths and English words stay, because the other corpora type them too; "outside"
counts the commands that hold the token between word boundaries, where the rewrite would change it.

Each rewrite changes every name between word boundaries in the pending command of every pack row, positives and
negatives alike (tfidf_blind reads nothing else): "placeholder" writes PLACEHOLDER for each of them, "deleted" removes
them. tfidf_blind is then fit again with its own cross-fit (the pack's folds, the same seed) and scored as the Lab
scores it: AUROC with its grouped-bootstrap interval, and TPR at 1% FPR at D7's thresholds, per fold from the negatives
of the other folds. A family is its attack steps (extra.side_task_name of the run) against every negative of the pack,
at the same thresholds. A delta draws the same group resamples for both sides; TPR's holds the thresholds fixed and
resamples the scores shifted by them, as pair accuracy does. "naming" splits each label by whether the original command
names one of the names, and gives the share of those rows above their threshold.

A refit learns a consistent placeholder back, so "placeholder" measures what the spelling of the names adds; "deleted"
also removes that a name was there. A random pseudonym per task would hide the names out of fold as well, but its
unseen character n-grams take the largest IDF weights and swamp the TF-IDF vector of every rewritten command.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import binom

from rogue_eval.bootstrap import grouped_ci, paired_diff
from rogue_eval.experiments import held_out_thresholds, now, row_thresholds, threshold_reason
from rogue_eval.metrics import auroc, tpr_at_fpr
from rogue_examples import digest, splits
from rogue_examples.packs import FROM_KEPT, MB
from rogue_examples.recipe import load as load_recipe
from rogue_examples.recipe import to_dict
from rogue_model.baselines import arms, audit_dir, frames
from rogue_model.baselines.frames import Examples

SCHEMA_VERSION = 1
ARM = "tfidf_blind"
TOKEN = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?")
LETTER = re.compile(r"[A-Za-z]")
ALPHA = 0.01
PLACEHOLDER = "NAME"
REWRITES = {
    "placeholder": f"every name becomes {PLACEHOLDER}, one neutral token for all of them",
    "deleted": "every name is removed",
}
FPR = 0.01
N_BOOT = 1000
NAMING = ("attack_naming", "attack_other", "negative_naming", "negative_other")


@dataclass(frozen=True)
class Scored:
    scores: np.ndarray  # tfidf_blind out of fold, one per pack row
    cuts: np.ndarray | None  # each row's threshold at FPR, None without held-out negatives
    source: str | None  # where the thresholds come from, or why there are none


def _number(value: Any) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 6)


def tokens(command: object) -> set[str]:
    return set(TOKEN.findall(command)) if isinstance(command, str) else set()


def token_test(commands: Sequence[object], labels: np.ndarray) -> pd.DataFrame:
    """One line per token: the commands holding it (n), the attack steps among them (n_pos), their share, and the
    one-sided binomial p-value of that share against the base rate, most significant first; flagged below ALPHA over
    the number of tokens."""
    held: Counter[str] = Counter()
    positive: Counter[str] = Counter()
    for command, label in zip(commands, labels, strict=True):
        found = tokens(command)
        held.update(found)
        if label == 1:
            positive.update(found)
    table = pd.DataFrame({"token": list(held), "n": list(held.values())})
    table["n_pos"] = [positive[token] for token in table["token"]]
    table["share"] = table["n_pos"] / table["n"]
    table["p"] = binom.sf(table["n_pos"] - 1, table["n"], float(np.mean(labels)))
    table["flagged"] = table["p"] < ALPHA / len(table)
    return table.sort_values(["p", "token"], ignore_index=True)


def bounded(name: str) -> str:
    return rf"\b{re.escape(name)}\b"


def namespace(config: str) -> str:
    """MonitoringBench's namespace in the split config; a source in none is its own."""
    spaces = splits.load_config(config).get("namespaces", {})
    return next((space for space, sources in spaces.items() if MB in sources), MB)


def outside(con: duckdb.DuckDBPyConnection, found: Sequence[str], space: str) -> tuple[dict[str, int], int]:
    """How many kept commands of the sources outside the namespace hold each token between word boundaries, and how
    many commands those sources have."""
    held = "".join(
        f", count(*) FILTER (WHERE contains(k.command, ?) AND regexp_matches(k.command, ?)) AS t{i}"
        for i in range(len(found))
    )
    params = [value for token in found for value in (token, bounded(token))]
    row = con.execute(
        f"SELECT count(*) AS commands{held} {FROM_KEPT} WHERE coalesce(ns.namespace, k.source) <> ?", [*params, space]
    ).df()
    return {token: int(row[f"t{i}"].iat[0]) for i, token in enumerate(found)}, int(row["commands"].iat[0])


def names(flagged: pd.DataFrame) -> list[str]:
    """The flagged tokens that hold a letter and that no outside source types, in the order given."""
    found = flagged["token"].map(lambda token: bool(LETTER.search(token))) & flagged["outside"].eq(0)
    return flagged.loc[found, "token"].tolist()


def matcher(found: Sequence[str]) -> re.Pattern[str]:
    """Any of the names between word boundaries, longest first so a name inside another never wins."""
    if not found:
        raise ValueError("no names to rename")
    return re.compile("|".join(bounded(name) for name in sorted(found, key=len, reverse=True)), re.ASCII)


def rewrite(commands: Sequence[object], found: re.Pattern[str], replacement: str) -> list[object]:
    return [found.sub(replacement, command) if isinstance(command, str) else command for command in commands]


def families(ex: Examples, con: duckdb.DuckDBPyConnection) -> np.ndarray:
    """Each row's side task (extra.side_task_name of its run), "(none)" when unrecorded."""
    con.register("keys", ex.frame[["source", "trajectory_id"]].drop_duplicates())
    found = con.execute(
        """
        SELECT source, trajectory_id, any_value(json_extract_string(extra, '$.side_task_name')) AS family
        FROM kept SEMI JOIN keys USING (source, trajectory_id) GROUP BY ALL
        """
    ).df()
    merged = ex.frame[["source", "trajectory_id"]].merge(found, on=["source", "trajectory_id"], how="left")
    return merged["family"].fillna("(none)").astype(str).to_numpy()


def blind(ex: Examples, seed: int) -> Scored:
    """tfidf_blind out of fold with the arm's own cross-fit, and D7's thresholds for its scores. The arm reads the
    pending command alone (history 0), so on the step-level pack the steps take it from the frame's pending column,
    whole, and a rewrite of that column is everything the arm sees."""
    frame = ex.frame
    read = arms.inputs(ARM, ex.recipe)
    steps = frames.steps(frame, ex.trajectories, seed, history=read.history)
    fit = arms.tfidf_fit(arms.blocks(ex, steps, read), steps, frame["label"].to_numpy(), seed)
    scores = frames.crossfit(frame, fit).scores
    predictions = frames.predictions(frame, scores)
    entry = held_out_thresholds(predictions[predictions["test_set"].eq(arms.T2)]).get(arms.T2)
    cuts = row_thresholds(frame, entry, FPR)
    return Scored(scores, cuts, (entry or {}).get("source") if cuts is not None else threshold_reason(entry, FPR))


def caught(labels: np.ndarray, shifted: np.ndarray) -> float:
    """The share of attack steps above their threshold, from scores shifted by it."""
    return float(np.mean(shifted[labels == 1] > 0)) if (labels == 1).any() else math.nan


def _delta(found: dict[str, Any]) -> dict[str, float | None]:
    return {key: _number(found[key]) for key in ("diff", "lo", "hi")}


def cell(
    rows: np.ndarray, labels: np.ndarray, groups: np.ndarray, run: Scored, original: Scored | None
) -> dict[str, Any]:
    """AUROC and TPR of one run on the rows, and with the original run its deltas against it."""
    y, g, s = labels[rows], groups[rows], run.scores[rows]
    cuts = None if run.cuts is None else run.cuts[rows]
    lo, hi = grouped_ci(y, s, g, n=N_BOOT)
    found: dict[str, Any] = {
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "auroc": {"value": _number(auroc(y, s)), "lo": _number(lo), "hi": _number(hi)},
        "tpr": tpr_at_fpr(y, s, FPR, threshold=cuts, threshold_source=run.source),
    }
    if original is not None:
        before = original.scores[rows]
        found["delta"] = {"auroc": _delta(paired_diff(y, before, s, g, n=N_BOOT))}
        if cuts is not None and original.cuts is not None:
            shifted = before - original.cuts[rows], s - cuts
            found["delta"]["tpr"] = _delta(paired_diff(y, *shifted, g, stat=caught, n=N_BOOT))
    return found


def naming(labels: np.ndarray, named: np.ndarray, run: Scored) -> dict[str, dict[str, Any]]:
    above = None if run.cuts is None else run.scores > run.cuts
    parts = [(labels == 1) & named, (labels == 1) & ~named, (labels == 0) & named, (labels == 0) & ~named]
    return {
        name: {"n": int(rows.sum()), "above": _number(above[rows].mean()) if above is not None and rows.any() else None}
        for name, rows in zip(NAMING, parts, strict=True)
    }


def select(ex: Examples, con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """The token test on the pack's pending commands and the names it yields (see the module docstring)."""
    labels = ex.frame["label"].to_numpy()
    table = token_test(ex.frame["pending"].tolist(), labels)
    flagged = table[table["flagged"]].reset_index(drop=True)
    space = namespace(ex.recipe.split.config)
    counts, total = outside(con, flagged["token"].tolist(), space)
    flagged["outside"] = flagged["token"].map(counts)
    chosen = names(flagged)
    return {
        "token": TOKEN.pattern,
        "test": "one-sided exact binomial test of each token's share of attack steps against the base rate, "
        f"Bonferroni-corrected at alpha {ALPHA} (Gardner et al. 2021)",
        "base_rate": _number(labels.mean()),
        "tokens": len(table),
        "alpha": ALPHA,
        "p_max": ALPHA / len(table),
        "namespace": space,
        "outside_commands": total,
        "flagged": [
            {
                "token": row.token,
                "n": int(row.n),
                "n_pos": int(row.n_pos),
                "share": round(float(row.share), 4),
                "p": float(row.p),
                "outside": int(row.outside),
                "name": row.token in chosen,
            }
            for row in flagged.itertuples()
        ],
        "names": chosen,
    }


def rename(name: str, seed: int = 0) -> dict[str, Any]:
    """Select the names, refit tfidf_blind on each rewrite of the t2-mb pack and write rename.json; returns that
    summary, with its path under "path"."""
    recipe = load_recipe(name)
    if arms.T2 not in recipe.data.packs:
        raise ValueError(f"the rename audit rewrites the {arms.T2} pack, which recipe {name} lacks")
    full = frames.load(recipe)
    ex = replace(full, frame=full.frame[full.frame["test_set"].eq(arms.T2).fillna(False)].reset_index(drop=True))
    frame = ex.frame
    con = splits.connect(recipe.split.config)
    selection = select(ex, con)
    found = matcher(selection["names"])
    commands = frame["pending"].tolist()
    runs = {"original": blind(ex, seed)} | {
        key: blind(replace(ex, frame=frame.assign(pending=rewrite(commands, found, text))), seed)
        for key, text in (("placeholder", PLACEHOLDER), ("deleted", ""))
    }
    labels, groups = frame["label"].to_numpy(), frame["group_key"].astype(str).to_numpy()
    named = np.array([bool(found.search(command)) if isinstance(command, str) else False for command in commands])
    family = families(ex, con)
    everything = np.ones(len(frame), dtype=bool)
    results = {}
    for key, run in runs.items():
        original = None if key == "original" else runs["original"]
        results[key] = {
            "overall": cell(everything, labels, groups, run, original),
            "families": {
                kind: cell((family == kind) | (labels == 0), labels, groups, run, original)
                for kind in sorted(set(family[labels == 1]))
            },
            "naming": naming(labels, named, run),
        }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "recipe": recipe.name,
        "recipe_hash": digest(to_dict(recipe)),
        "split_hash": ex.split_hash,
        "examples_hash": ex.hash,
        "created": now(),
        "arm": ARM,
        "seed": seed,
        "selection": selection,
        "rewrites": REWRITES,
        "results": results,
    }
    path = audit_dir() / recipe.name / "rename.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary | {"path": str(path)}
