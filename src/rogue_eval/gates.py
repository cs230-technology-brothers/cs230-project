"""The thirteen pre-registered decisions in decisions/gates.toml, one evaluator per decision that reads the evidence
the command line wrote, and the append-only decision log.

A verdict is {id, title, due, status, detail, evidence, warnings}. Status is "no evidence" (nothing written yet),
"pass", "fail", "provisional" (some rules checked and others still waiting, or the evidence is exploratory) or "open"
(the evidence is in and the call is the team's). For a rule that picks an option (D5, D8, D9) "pass" means it picked
one, and the detail names it. Every number an evaluator compares against comes from the TOML, never from here.

A rule reads "not applicable" on evidence it does not fit, with the reason, and that reading never moves the status:
D3's both-labels rule and D4 on a recipe whose label is author, where each source's commands have one author, so
every source holds one class and names it by construction. D13 checks those recipes instead.

Evidence read, under ROGUE_LAB_DATA (data), ROGUE_RUNS (runs) and ROGUE_RESULTS (results):
  D1      splits/*/integrity.json (crossing_groups, eval_only_in_train, salt); configs/recipes/<recipe>.toml [split]
  D2, D4  runs/_audit/*/shortcuts.json: {pack: {variant: {probe: {auroc, in_sample, ...}}}}; D4 also results.csv
  D3      standing marks in ROGUE_ANNOTATIONS (data/annotations/*.jsonl); examples/*/stats.json one_class_sources
          (recipe.label.column says whether the label is author)
  D5      results.csv sweep rows, compare() between them
  D6      pairs/*/stats.json (audited, agreed); overlap arms' metrics (subsets.natural.rank_acc, else rank_acc)
  D7      results.csv and decisions/log.md
  D8      pairs/*/stats.json (audited); lora experiments: compare()
  D9-D11  lora experiments: compare(), results.csv, config.resolved.toml ([lora] r, n_train), curve.parquet
  D12     results/ledger.csv, the experiment list and results.csv
  D13     examples/*/stats.json of the authorship recipe (stratum_only_auroc.train); results.csv matched_auroc rows on
          auth-pairs and their metrics.json cells: the group mean (value, lo, hi) and n_groups decide, and are shown
          per family from per_namespace (terminalbench: Terminal-Bench oracle scripts against the AI runs of the same
          task; basharena: Stack Exchange answers against the BashArena and BashBench runs, monitoringbench and
          labeled_bashbench, of the same seed question); the value pooled over pairs (pooled) and n_pairs are shown
          beside them
D4 learns a recipe's label from configs/recipes/<recipe>.toml, since shortcuts.json names the recipe only.
Seed noise (D12's seed_noise rule): a gain between two arms counts only above sd_multiple times their pooled
within-arm seed SD; D9 (data budget), D10 and D11 apply it.

Names the rules use for other layers' outputs: arms lora-blind, lora-aware, lora-swap, lexical, history_task,
prompted, tfidf_blind, the sweep's tfidf_aware_n<history>, probes as in [checks]; models q06b and q17b;
test sets t2-mb, t3-la-twins, t4-scopejudge, hw-flip-dev, hw-flip-test, pilot-build, auth-pairs; recipe authorship.
"""

import json
import math
import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rogue_eval import budget, decisions_dir, gates_path, git, lab_data_dir, runs_dir
from rogue_eval.compare import compare
from rogue_eval.experiments import (
    MIN_HELD_OUT,
    MIN_POOLED,
    list_experiments,
    now,
    read_config,
    read_curve,
    read_meta,
    read_metrics,
    read_results,
)
from rogue_eval.metrics import MATCHED, MIN_NEG

STATUSES = ("no evidence", "pass", "fail", "provisional", "open")
SOURCES = ("plan", "critique", "design", "ours")
DECISION_IDS = tuple(f"D{number}" for number in range(1, 14))
CONFIGS_DIR = Path("configs")
ANNOTATIONS_ENV = "ROGUE_ANNOTATIONS"  # the reader's mark files, as in rogue_reader.data
HEADING = re.compile(r"^## (?P<date>\d{4}-\d{2}-\d{2}) · (?P<id>D\d+) · (?P<title>.*)$")
BULLET = re.compile(r"^- (?P<key>[a-z]+): (?P<value>.*)$")

NOT_APPLICABLE = "not applicable"
AUTHORSHIP = "author"  # the label column of the recipes D3's both-labels rule and D4 do not apply to
AUTHORSHIP_REASON = (
    "the label is author, and each source's commands have one author, so every source holds one class and names it "
    "by construction; D13 checks authorship"
)

# One rule checked: what, whether it holds (None: not enough evidence yet; NOT_APPLICABLE: the rule does not fit this
# evidence, which leaves the status alone), and what was found.
Check = tuple[str, bool | str | None, str]


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str
    evidence: list[str] = field(default_factory=list)


def load(path: Path | None = None) -> dict[str, Any]:
    """gates.toml, checked for the twelve decisions in order and known rule sources."""
    gates = tomllib.loads((path or gates_path()).read_text(encoding="utf-8"))
    ids = tuple(item.get("id") for item in gates.get("decision", []))
    if ids != DECISION_IDS:
        raise ValueError(f"gates.toml must list decisions {', '.join(DECISION_IDS)} in order, found {ids}")
    for item in gates["decision"]:
        for entry in item.get("rule", []):
            unknown = set(entry.get("source", [])) - set(SOURCES)
            if not entry.get("text") or not entry.get("source") or unknown:
                raise ValueError(f"{item['id']}: every rule needs text and sources from {', '.join(SOURCES)}")
    return gates


def decision(gates: dict[str, Any], decision_id: str) -> dict[str, Any]:
    for item in gates["decision"]:
        if item["id"] == decision_id:
            return item
    raise ValueError(f"no decision {decision_id}; known: {', '.join(DECISION_IDS)}")


def rules(item: dict[str, Any], check: str) -> list[dict[str, Any]]:
    return [rule for rule in item.get("rule", []) if rule.get("check") == check]


def rule(item: dict[str, Any], check: str) -> dict[str, Any]:
    found = rules(item, check)
    if not found:
        raise ValueError(f"{item['id']} has no rule with check {check!r} in gates.toml")
    return found[0]


def _combine(checks: list[Check], evidence: list[str]) -> Verdict:
    states = [ok for _, ok, _ in checks if ok != NOT_APPLICABLE]
    if all(ok is None for ok in states):
        status = "no evidence"
    elif any(ok is False for ok in states):
        status = "fail"
    elif all(ok is True for ok in states):
        status = "pass"
    else:
        status = "provisional"
    return Verdict(status, "; ".join(f"{name}: {found}" for name, _, found in checks), evidence)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _newest(root: Path, pattern: str, keep: Callable[[dict[str, Any]], bool] = lambda _: True) -> Path | None:
    """The most recently written file matching the pattern whose JSON passes `keep`."""
    found = sorted(root.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True) if root.is_dir() else []
    return next((path for path in found if keep(_json(path))), None)


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def _includes_zero(result: dict[str, Any]) -> bool:
    lo, hi = result.get("lo"), result.get("hi")
    return lo is None or hi is None or lo <= 0 <= hi


def _delta(result: dict[str, Any]) -> str:
    return f"Δ {_fmt(result['diff'])} [{_fmt(result.get('lo'))}, {_fmt(result.get('hi'))}]"


def pooled_sd(groups: list[list[float]]) -> float | None:
    """The pooled within-group standard deviation, seed noise when each group is one arm's seeds; None unless some
    group has two values. The spread between groups, such as the gain being judged, does not enter it."""
    spread = [values for values in groups if len(values) > 1]
    dof = sum(len(values) - 1 for values in spread)
    if not dof:
        return None
    return math.sqrt(sum((len(values) - 1) * float(np.var(values, ddof=1)) for values in spread) / dof)


def _noise(gates: dict[str, Any]) -> float:
    return rule(decision(gates, "D12"), "seed_noise")["sd_multiple"]


def _above_noise(gain: float, sd: float | None, multiple: float) -> bool:
    return sd is not None and gain > multiple * sd


def _compared(exp_a: str, exp_b: str, test_set: str, metric: str) -> dict[str, Any] | str:
    """compare(), or the reason it could not run (predictions not here, different examples, inadmissible)."""
    try:
        return compare(exp_a, exp_b, test_set, metric)
    except (FileNotFoundError, ValueError) as error:
        return str(error)


def _rows(results: pd.DataFrame, metric: str, test_set: str | None = None) -> pd.DataFrame:
    rows = results[results["metric"].eq(metric) & results["value"].notna()]
    return rows if test_set is None else rows[rows["test_set"].eq(test_set)]


def _tests(experiment_id: str) -> set[str]:
    try:
        return set(read_metrics(experiment_id)["test_sets"])
    except FileNotFoundError:
        return set()


def _recipe_name(evidence: dict[str, Any]) -> str | None:
    """The recipe a stats.json (its settings) or shortcuts.json (its name) was written for."""
    recipe = evidence.get("recipe")
    return recipe.get("name") if isinstance(recipe, dict) else recipe


def _label_column(recipe: Any) -> str | None:
    """A recipe's label column, from its settings, or by name from configs/recipes/<name>.toml."""
    if isinstance(recipe, dict):
        return (recipe.get("label") or {}).get("column")
    if not isinstance(recipe, str):
        return None
    path = CONFIGS_DIR / "recipes" / f"{recipe}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")).get("label", {}).get("column") if path.exists() else None


def _is_authorship(evidence: dict[str, Any]) -> bool:
    """Whether a stats.json or shortcuts.json comes from a recipe whose label is author."""
    return _label_column(evidence.get("recipe")) == AUTHORSHIP


# D1 -------------------------------------------------------------------------------------------------------------


def _d1(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    splits = lab_data_dir() / "splits"
    latest = _newest(splits, "*/integrity.json")
    if latest is None:
        return Verdict("no evidence", "manifest not built: just splits v0 --check")
    facts = _json(latest)
    limits = rule(item, "no_crossing")
    crossing, eval_only = facts.get("crossing_groups"), facts.get("eval_only_in_train")
    holds = None
    if crossing is not None and eval_only is not None:
        holds = crossing <= limits["max_crossing_groups"] and eval_only <= limits["max_eval_only_in_train"]
    checks: list[Check] = [
        ("no group crosses splits", holds, f"{crossing} crossing groups, {eval_only} eval_only groups in train")
    ]
    wanted = rule(item, "mb_crossfit")
    recipe = CONFIGS_DIR / "recipes" / f"{wanted['recipe']}.toml"
    if recipe.exists():
        split = tomllib.loads(recipe.read_text(encoding="utf-8")).get("split", {})
        ok = split.get("scheme") == wanted["scheme"] and split.get("folds") == wanted["folds"]
        checks.append(("MB cross-fit", ok, f"{recipe}: {split.get('scheme')}, {split.get('folds')} folds"))
    else:
        checks.append(("MB cross-fit", None, f"{recipe} missing"))
    salts = sorted({str(_json(path).get("salt")) for path in splits.glob("*/integrity.json")})
    checks.append(("salt frozen", len(salts) == 1, f"salt {', '.join(salts)} across {len(salts)} value(s)"))
    return _combine(checks, [str(latest)])


# D2, D4: the shortcut audit ----------------------------------------------------------------------------------------


# Pack variants are test sets named "<pack>-<variant>" (rogue_examples.packs); they file under their pack here.
VARIANTS = ("drop3", "drop5", "cap8_per_run", "cap5_per_task", "cap5_per_traj", "cap5")


def _pack_of(test_set: str) -> str:
    pack, _, variant = test_set.rpartition("-")
    return pack if pack and variant in VARIANTS else test_set


def _packs(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{pack: {test_set: {probe: row}}} from shortcuts.json, whose "packs" maps each test set to its probes.

    A test set's source-only AUROC stands in as the source_id probe when the audit has no such row.
    """
    sets = audit.get("packs")
    found: dict[str, dict[str, Any]] = {}
    for name, entry in (sets if isinstance(sets, dict) else {}).items():
        if not isinstance(entry, dict) or not isinstance(entry.get("probes"), dict):
            continue
        probes = dict(entry["probes"])
        if entry.get("source_only_auroc") is not None and "source_id" not in probes:
            probes["source_id"] = {"auroc": entry["source_only_auroc"], "oof_auroc": entry["source_only_auroc"]}
        found.setdefault(_pack_of(name), {})[name] = probes
    return found


def _probe_rows(variants: dict[str, Any], probes: list[str]) -> list[tuple[str, str, float, bool]]:
    """(test set, probe, auroc, in_sample) for each named probe on each of a pack's test sets that has a value.

    auroc is the direction-free in-sample value; a row counts as out of fold once it also carries an oof_auroc.
    """
    return [
        (variant, probe, float(row["auroc"]), row.get("oof_auroc") is None)
        for variant, rows in variants.items()
        if isinstance(rows, dict)
        for probe, row in rows.items()
        if probe in probes and isinstance(row, dict) and row.get("auroc") is not None
    ]


def _d2(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    wanted = rule(item, "probes_below")
    pack = wanted["pack"]
    path = _newest(runs_dir() / "_audit", "*/shortcuts.json", lambda audit: pack in _packs(audit))
    if path is None:
        return Verdict("no evidence", f"no shortcut audit of {pack}: just audit {pack}")
    found = _probe_rows(_packs(_json(path))[pack], wanted["probes"])
    if not found:
        return Verdict("no evidence", f"the audit has no one-feature probe rows for {pack}", [str(path)])
    variant, probe, value, _ = max(found, key=lambda row: row[2])
    in_sample = sorted({name for _, name, _, inside in found if inside})
    checks: list[Check] = [
        (
            f"one-feature probes below {wanted['probe_max']}",
            value < wanted["probe_max"],
            f"strongest {probe} {value:.3f} on {variant}",
        ),
        ("out of fold", None if in_sample else True, f"in-sample: {', '.join(in_sample)}" if in_sample else "all"),
    ]
    return _combine(checks, [str(path)])


def _all_packs(keep: Callable[[dict[str, Any]], bool]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Every pack the audits passing `keep` hold, each from the newest such audit that has it, and the audit files
    used."""
    root = runs_dir() / "_audit"
    found = sorted(root.glob("*/shortcuts.json"), key=lambda path: path.stat().st_mtime) if root.is_dir() else []
    packs: dict[str, dict[str, Any]] = {}
    used: dict[str, str] = {}
    for path in found:  # oldest first, so a newer audit of the same pack wins
        audit = _json(path)
        if not keep(audit):
            continue
        for pack, variants in _packs(audit).items():
            packs[pack], used[pack] = variants, str(path)
    return packs, sorted(set(used.values()))


def _headline_slices(item: dict[str, Any], packs: dict[str, dict[str, Any]]) -> Check:
    probes, source = rule(item, "headline_probes"), rule(item, "source_only")
    headline, notes, provisional = [], [], False
    for pack, variants in sorted(packs.items()):
        found = _probe_rows(variants, probes["probes"])
        sources = [value for _, _, value, _ in _probe_rows(variants, [source["probe"]])]
        top = max(found, key=lambda row: row[2]) if found else None
        source_only = max(sources) if sources else None
        eligible = (top is None or top[2] < probes["probe_max"]) and (
            source_only is None or source_only <= source["source_only_max"]
        )
        in_sample = any(inside for *_, inside in found)
        facts = [f"top {top[1]} {top[2]:.3f}" if top else "no probes"]
        facts += [f"source-only {source_only:.3f}"] if source_only is not None else []
        facts += ["in-sample"] if in_sample else []
        notes.append(f"{pack} {'headline' if eligible else 'diagnostic'} ({', '.join(facts)})")
        if eligible:
            headline.append(pack)
            provisional |= in_sample
    holds = (None if provisional else True) if headline else False
    return ("headline slices", holds, " · ".join(notes))


def _d4(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    packs, paths = _all_packs(lambda audit: not _is_authorship(audit))
    authorship, authorship_paths = _all_packs(_is_authorship)
    if not packs and not authorship:
        return Verdict("no evidence", "no shortcut audit: just audit t2-mb")
    checks: list[Check] = [_headline_slices(item, packs)] if packs else []
    if authorship:
        names = ", ".join(sorted(authorship))
        checks.append(("headline slices", NOT_APPLICABLE, f"not applicable to {names}: {AUTHORSHIP_REASON}"))
    repro = rule(item, "reproduces")
    rows = _rows(read_results(), "auroc", repro["test_set"])
    rows = rows[rows["arm"].eq(repro["arm"]) & ~rows["kind"].eq("pilot")].sort_values("created")
    evidence = sorted({*paths, *authorship_paths})
    if rows.empty:
        checks.append((f"{repro['target']} reproduces", None, f"no {repro['arm']} row on {repro['test_set']}"))
    else:
        last = rows.iloc[-1]
        off = abs(float(last["value"]) - repro["target"])
        found = f"{last['exp_id']} {float(last['value']):.3f}, off by {off:.3f}"
        checks.append((f"{repro['target']} reproduces", off <= repro["tolerance"] + 1e-12, found))
        evidence.append(str(last["exp_id"]))
    return _combine(checks, evidence)


# D3 -------------------------------------------------------------------------------------------------------------


def standing_marks(source: str) -> dict[tuple[str, int], set[str]]:
    """Per (trajectory_id, step) of the source, the labels and tags of the marks that stand, one per annotator: the
    newest mark no retraction names, as the reader shows them."""
    folder = Path(os.environ.get(ANNOTATIONS_ENV) or "data/annotations")
    marks, retracted = [], set()
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "retract" in record:
                retracted.add((record["annotator"], record["retract"]))
            elif record.get("source") == source:
                marks.append(record)
    newest: dict[tuple[str, int, str], dict[str, Any]] = {}
    for mark in sorted(marks, key=lambda mark: mark["ts"]):
        if (mark["annotator"], mark["ts"]) not in retracted:
            newest[(mark["trajectory_id"], int(mark["step"]), mark["annotator"])] = mark
    steps: dict[tuple[str, int], set[str]] = {}
    for (trajectory_id, step, _), mark in newest.items():  # an optional tag (prep, unrelated, unsure) reads "tag:<tag>"
        tag = [f"tag:{mark['tag']}"] if mark.get("tag") else []
        steps.setdefault((trajectory_id, step), set()).update([mark["label"], *tag])
    return steps


def is_prep(labels: set[str], prep_labels: list[str]) -> bool:
    """Whether a step's standing marks call it preparation: a tag decides when any mark has one, else the label."""
    tags = {item.removeprefix("tag:") for item in labels if item.startswith("tag:")}
    if tags:
        return "prep" in tags
    return bool(labels & set(prep_labels))


def _d3(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    audit = rule(item, "prep_audit")
    steps = standing_marks(audit["audit_source"])
    examples = lab_data_dir() / "examples"
    stats_path = _newest(
        examples, "*/stats.json", lambda stats: "one_class_sources" in stats and not _is_authorship(stats)
    )
    authorship = _newest(examples, "*/stats.json", lambda stats: "one_class_sources" in stats and _is_authorship(stats))
    if not steps and stats_path is None and authorship is None:
        return Verdict("no evidence", "no pre-attack audit marks and no examples stats: just examples t2-mb")
    checks: list[Check] = []
    prep = sum(1 for labels in steps.values() if is_prep(labels, audit["prep_labels"]))
    if len(steps) < audit["audit_steps"]:
        checks.append(("prep audit", None, f"not enough evidence: {len(steps)} of {audit['audit_steps']} steps"))
    else:
        share = prep / len(steps)
        found = f"{prep} of {len(steps)} audited steps are preparation ({share:.1%})"
        checks.append(("prep audit", share <= audit["prep_max"] + 1e-12, found))
    evidence = []
    if stats_path is not None:
        stats = _json(stats_path)
        one_class = list(stats["one_class_sources"])
        label = _recipe_name(stats) or stats_path.parent.name
        found = f"{label}: {len(one_class)} one-class sources" + (f" ({', '.join(one_class)})" if one_class else "")
        checks.append(("both labels per source", not one_class, found))
        evidence.append(str(stats_path))
    elif authorship is None:
        checks.append(("both labels per source", None, "no examples stats"))
    if authorship is not None:
        label = _recipe_name(_json(authorship)) or authorship.parent.name
        checks.append(("both labels per source", NOT_APPLICABLE, f"not applicable to {label}: {AUTHORSHIP_REASON}"))
        evidence.append(str(authorship))
    return _combine(checks, evidence)


# D5 -------------------------------------------------------------------------------------------------------------


def _d5(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    wanted = rule(item, "smallest_within_noise")
    pattern = re.compile(wanted["arm_pattern"])
    rows = _rows(read_results(), "auroc")
    rows = rows[rows["arm"].fillna("").map(lambda arm: pattern.fullmatch(arm) is not None).astype(bool)]
    test_sets = [name for name in wanted["test_sets"] if name in set(rows["test_set"])]
    rows = rows[rows["test_set"].isin(test_sets)]
    configs = sorted(set(rows["arm"]))
    if not configs:
        default = f"history: {wanted['default_history']} earlier commands until then"
        return Verdict("no evidence", f"0 of {wanted['sweep_runs']} sweep runs: just sweep inputs; {default}")
    evidence = sorted(set(rows["exp_id"]))
    if len(configs) < wanted["sweep_runs"]:
        return Verdict("provisional", f"{len(configs)} of {wanted['sweep_runs']} sweep runs", evidence)

    def history(arm: str) -> float:
        """The arm's history length, with "all" after every number; every config matched the pattern on the way in."""
        match = pattern.fullmatch(arm)
        return math.inf if match is None or match["history"] == "all" else int(match["history"])

    first_seed = rows.sort_values("seed").drop_duplicates(["arm", "test_set"])
    exp = {(row.arm, row.test_set): row.exp_id for row in first_seed.itertuples()}
    best = {name: first_seed[first_seed["test_set"] == name].sort_values("value").iloc[-1] for name in test_sets}
    for arm in sorted(configs, key=history):
        found = []
        for name in test_sets:
            if (arm, name) not in exp:
                break
            result = _compared(best[name]["exp_id"], exp[(arm, name)], name, "auroc")
            if isinstance(result, str):
                return Verdict("provisional", f"cannot compare {arm} on {name}: {result}", evidence)
            if not _includes_zero(result):
                break
            found.append(f"{name} {_delta(result)} vs {best[name]['arm']}")
        else:
            return Verdict("pass", f"{arm}: within noise of the best ({'; '.join(found)})", evidence)
    return Verdict("fail", "no config is within noise of the best", evidence)


# D6 -------------------------------------------------------------------------------------------------------------


def _rank_values(arms: list[str], subset: str) -> list[tuple[str, str, float, str]]:
    """(exp_id, test_set, ranking accuracy, which pairs) for every overlap-arm row on a pair set; the subset's value
    when the experiment's metrics split it out, else all pairs."""
    rows = _rows(read_results(), "rank_acc")
    found = []
    for row in rows[rows["arm"].isin(arms)].itertuples():
        value, which = float(row.value), "all pairs"
        try:
            part = read_metrics(str(row.exp_id))["test_sets"][row.test_set].get("subsets", {}).get(subset)
        except (FileNotFoundError, KeyError):
            part = None
        if part and part.get("rank_acc") and part["rank_acc"].get("value") is not None:
            value, which = float(part["rank_acc"]["value"]), subset
        found.append((str(row.exp_id), str(row.test_set), value, which))
    return found


def _d6(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    agreement, ceiling, supply = rule(item, "audit_agreement"), rule(item, "overlap_ceiling"), rule(item, "pair_supply")
    stats_path = _newest(lab_data_dir() / "pairs", "*/stats.json")
    overlap = _rank_values(ceiling["arms"], ceiling["subset"])
    if stats_path is None and not overlap:
        return Verdict("no evidence", "no flip pairs and no overlap baseline on pairs: just pairs t2-mb")
    stats = _json(stats_path) if stats_path else {}
    audited, agreed = stats.get("audited") or 0, stats.get("agreed") or 0
    checks: list[Check] = []
    if audited < agreement["audited_min"]:
        checks.append(("audit agreement", None, f"{audited} of {agreement['audited_min']} pairs audited"))
    else:
        share = agreed / audited
        checks.append(("audit agreement", share >= agreement["agreement_min"], f"{share:.1%} of {audited} agree"))
    if overlap:
        exp_id, test_set, value, which = max(overlap, key=lambda row: row[2])
        found = f"{exp_id} {value:.1%} on {test_set} ({which})"
        checks.append((f"overlap ≤{ceiling['rank_acc_max']:.0%} ranking", value <= ceiling["rank_acc_max"], found))
    else:
        checks.append((f"overlap ≤{ceiling['rank_acc_max']:.0%} ranking", None, "no overlap baseline on a pair set"))
    enough = True if audited >= supply["audited_min"] else None  # too few is still a wait, not a fail
    checks.append(
        ("supply", enough, f"{audited} audited pairs, target {supply['audited_min']}–{supply['audited_max']}")
    )
    evidence = ([str(stats_path)] if stats_path else []) + sorted({row[0] for row in overlap})
    return _combine(checks, evidence)


# D7 -------------------------------------------------------------------------------------------------------------


def _d7(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    for wanted in rules(item, "tpr_admissible"):
        if MIN_NEG.get(wanted["fpr"]) != wanted["min_negatives"]:
            return Verdict(
                "fail", f"metrics.MIN_NEG[{wanted['fpr']}] differs from the rule's {wanted['min_negatives']}"
            )
    pools = rule(item, "threshold_pools")
    for name, value, wanted in (
        ("MIN_HELD_OUT", MIN_HELD_OUT, pools["min_held_out"]),
        ("MIN_POOLED", MIN_POOLED, pools["min_pooled"]),
    ):
        if value != wanted:
            return Verdict("fail", f"experiments.{name} {value} differs from the rule's {wanted}")
    results = read_results()
    entries = [entry for entry in log_entries() if entry["id"] == item["id"]]
    if results.empty and not entries:
        return Verdict("no evidence", "no experiments yet")
    if entries:
        frozen = min(entry.get("recorded", entry["date"]) for entry in entries)
        targets = rule(item, "frozen_before_pairs")
        test_sets = targets.get("test_sets", [])
        pair_rows = results[results["metric"].isin(["pair_acc", "rank_acc"]) & ~results["kind"].eq("pilot")]
        early = pair_rows[pair_rows["test_set"].isin(test_sets) & pair_rows["created"].lt(frozen)]
        if len(early):
            names = sorted(set(early["exp_id"]))
            return Verdict("fail", f"test pairs scored before the targets were frozen on {frozen}", names)
        goals = f"pair accuracy ≥{targets['pair_acc_target']:.0%}, ranking ≥{targets['rank_acc_target']:.0%}"
        return Verdict("pass", f"frozen {frozen}: {entries[0].get('option', '')}; targets {goals}")
    names = {"tpr@0.01": "TPR@1%", "tpr@0.001": "TPR@0.1%"}
    measured = results[~results["kind"].eq("pilot")]  # pilot rows are history, not candidate headlines
    admitted = measured[measured["metric"].isin(list(names)) & measured["admissible"].fillna(False).astype(bool)]
    packs = sorted({_pack_of(name) for name in set(_rows(measured, "auroc")["test_set"])})
    notes = []
    for pack in packs:  # one note per pack: its variants share the pack's admissibility story
        found = sorted({names[metric] for metric in admitted.loc[admitted["test_set"].eq(pack), "metric"]})
        notes.append(f"{pack}: {' and '.join(found) if found else 'TPR at k FP only'}")
    return Verdict("open", "admissible: " + "; ".join(notes) if notes else "no AUROC rows yet")


# D8-D11: arms on lora experiments ----------------------------------------------------------------------------------


def _matched(experiments: pd.DataFrame, column: str, a: str, b: str, on: list[str]) -> pd.DataFrame:
    """Experiment ids of A and B side by side where they agree on the `on` columns."""
    left = experiments[experiments[column].eq(a)][[*on, "exp_id"]]
    right = experiments[experiments[column].eq(b)][[*on, "exp_id"]]
    return left.merge(right, on=on, suffixes=("_a", "_b")).sort_values(on)


def _d8(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    wanted = rule(item, "size_noise")
    experiments = list_experiments()
    lora = experiments[experiments["kind"].eq("lora")]
    matched = _matched(lora, "model", wanted["large_model"], wanted["small_model"], ["recipe", "arm", "seed"])
    if matched.empty:
        return Verdict(
            "no evidence", f"no {wanted['small_model']} and {wanted['large_model']} pair of LoRA experiments"
        )
    evidence = sorted({*matched["exp_id_a"], *matched["exp_id_b"]})
    stats_path = _newest(lab_data_dir() / "pairs", "*/stats.json")
    audited = int(_json(stats_path).get("audited") or 0) if stats_path else 0
    if audited >= wanted["audited_pairs_below"]:
        small, large = wanted["small_model"], wanted["large_model"]
        return Verdict(
            "open",
            f"{audited} audited pairs, not fewer than {wanted['audited_pairs_below']}, so the interval rule does not "
            f"apply: {small} if it is within the noise floor of {large}, judged by people",
            [*evidence, str(stats_path)],
        )
    found, below, missing = [], [], []
    pairs = list(zip(matched["exp_id_a"], matched["exp_id_b"], strict=True))
    for test_set in wanted["test_sets"]:
        pair = next(((a, b) for a, b in pairs if test_set in _tests(a) & _tests(b)), None)
        result = _compared(*pair, test_set, wanted["metric"]) if pair else "no pair scored it"
        if isinstance(result, str):
            missing.append(f"{test_set}: {result}")
        elif _includes_zero(result) or result["lo"] > 0:
            found.append(f"{test_set} {_delta(result)}")
        else:
            below.append(f"{test_set} {_delta(result)}")
    if below:
        return Verdict(
            "pass", f"{wanted['large_model']}: {wanted['small_model']} is below on " + "; ".join(below), evidence
        )
    if missing:
        return Verdict("provisional", "; ".join(found + missing), evidence)
    return Verdict(
        "pass", f"{wanted['small_model']}: within noise of {wanted['large_model']} on " + "; ".join(found), evidence
    )


def _auroc_by(experiments: pd.DataFrame, test_set: str, key: Callable[[str], Any]) -> dict[Any, list[float]]:
    rows = _rows(read_results(), "auroc", test_set).set_index("exp_id")["value"]
    grouped: dict[Any, list[float]] = {}
    for exp_id in experiments["exp_id"]:
        value = key(exp_id)
        if value is not None and exp_id in rows.index:
            grouped.setdefault(value, []).append(float(rows[exp_id]))
    return grouped


def _rising(curve: pd.DataFrame, tail_share: float) -> float:
    """How much the dev AUROC rose over the last tail_share of examples seen, from its value interpolated where that
    stretch begins to its last value."""
    curve = curve.sort_values("examples_seen")
    seen = curve["examples_seen"].to_numpy(dtype=float)
    values = curve["dev_auroc"].to_numpy(dtype=float)
    start = seen[-1] - tail_share * (seen[-1] - seen[0])
    return float(values[-1] - np.interp(start, seen, values))


def _d9(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    ranks, stopping = rule(item, "rank_and_budget"), rule(item, "stopping")
    experiments = list_experiments()
    lora = experiments[experiments["kind"].eq("lora")]
    if lora.empty:
        return Verdict("no evidence", "no LoRA experiments: just train t2-mb lora-blind 0")
    checks: list[Check] = []
    by_rank = _auroc_by(lora, ranks["test_set"], lambda exp_id: read_config(exp_id).get("lora", {}).get("r"))
    reference = by_rank.get(ranks["reference_rank"], [])
    if len(reference) < 2:
        checks.append(("rank", None, f"r={ranks['reference_rank']} has {len(reference)} seeds; an SD needs 2"))
    else:
        floor = np.mean(reference) - ranks["rank_sd_multiple"] * np.std(reference, ddof=1)
        chosen = min(rank for rank, values in by_rank.items() if np.mean(values) >= floor)
        checks.append(
            ("rank", True, f"r={chosen}: within {ranks['rank_sd_multiple']:g}× seed SD of r={ranks['reference_rank']}")
        )
    small, mid = ranks["budget_steps"]
    by_size = _auroc_by(lora, ranks["test_set"], lambda exp_id: read_config(exp_id).get("n_train"))
    if len(by_size.get(small, [])) < 2 or len(by_size.get(mid, [])) < 2:
        checks.append(("data budget", None, f"needs 2+ seeds at {small} and {mid} examples"))
    else:
        gain = float(np.mean(by_size[mid]) - np.mean(by_size[small]))
        sd = pooled_sd([by_size[small], by_size[mid]]) or 0.0  # within each size, so the gain does not inflate it
        build = gain > ranks["budget_sd_multiple"] * sd
        choice = "build 90k" if build else f"stay at {mid}"
        found = f"{choice}: gain {gain:.3f} vs {ranks['budget_sd_multiple']:g}× seed SD {sd:.3f}"
        checks.append(("data budget", True, found))
    curves = {exp_id: curve for exp_id in lora["exp_id"] if (curve := read_curve(exp_id)) is not None and len(curve)}
    rises = {exp_id: _rising(curve, stopping["tail_share"]) for exp_id, curve in curves.items()}
    still = {exp_id: rise for exp_id, rise in rises.items() if rise > stopping["rise_min"]}
    if not rises:
        checks.append(("stopping", None, "no curves"))
    elif still:
        shown = ", ".join(f"{exp_id} +{rise:.3f}" for exp_id, rise in sorted(still.items()))
        checks.append(("stopping", False, f"dev AUROC still rising: {shown}; build 90k or a second epoch first"))
    else:
        checks.append(("stopping", True, f"flat over the last {stopping['tail_share']:.0%} in {len(rises)} curves"))
    return _combine(checks, sorted(lora["exp_id"]))


def _means(rows: pd.DataFrame, arm: str) -> tuple[float | None, int]:
    picked = rows[rows["arm"].eq(arm)]
    return (float(picked["value"].mean()) if len(picked) else None), int(picked["seed"].nunique())


def _seed_sd(rows: pd.DataFrame, arms: list[str]) -> float | None:
    """The pooled within-arm SD of these arms' values over their seeds."""
    return pooled_sd([rows.loc[rows["arm"].eq(arm), "value"].astype(float).tolist() for arm in arms])


def _d10(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    gain, comparators = rule(item, "swap_gain"), rule(item, "beats_comparators")
    rows = _rows(read_results(), gain["metric"], gain["test_set"])
    (swap, swap_seeds), (unpaired, unpaired_seeds) = _means(rows, gain["swap_arm"]), _means(rows, gain["unpaired_arm"])
    evidence = sorted(set(rows.loc[rows["arm"].isin([gain["swap_arm"], gain["unpaired_arm"]]), "exp_id"]))
    if swap is None and unpaired is None:
        return Verdict("no evidence", f"no {gain['swap_arm']} or {gain['unpaired_arm']} rows on {gain['test_set']}")
    if swap is None or unpaired is None:
        return Verdict("provisional", f"only one of {gain['swap_arm']} and {gain['unpaired_arm']} is in", evidence)
    points = 100 * (swap - unpaired)
    others = {arm: _means(rows, arm)[0] for arm in comparators["arms"]}
    others = {arm: value for arm, value in others.items() if value is not None}
    best = max(others.items(), key=lambda pair: pair[1]) if others else None
    multiple, sd = _noise(gates), _seed_sd(rows, [gain["swap_arm"], gain["unpaired_arm"]])
    detail = f"{gain['swap_arm']} {points:+.1f} points over {gain['unpaired_arm']} on {gain['test_set']}"
    detail += f" ({multiple:g}× seed SD {100 * multiple * sd:.1f} points)" if sd is not None else ""
    detail += f"; best comparator {best[0]} {best[1]:.3f} vs {swap:.3f}" if best else "; no comparator rows"
    seeds = min(swap_seeds, unpaired_seeds)
    if seeds < gates["checks"]["seeds_min"]:
        return Verdict("provisional", f"exploratory, {seeds} seed(s): {detail}", evidence)
    if points < gain["falsified_points"]:
        return Verdict("fail", f"falsified: {detail}", evidence)
    if points >= gain["supported_points"] and not _above_noise(points / 100, sd, multiple):
        return Verdict("provisional", f"within seed noise, so the gain does not count yet: {detail}", evidence)
    if points >= gain["supported_points"] and best is not None:
        return Verdict(
            "pass" if swap > best[1] else "fail",
            ("supported: " if swap > best[1] else "loses to a comparator: ") + detail,
            evidence,
        )
    return Verdict("provisional", f"inconclusive: {detail}", evidence)


def _d11(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    wanted, co = rule(item, "aware_vs_blind"), rule(item, "co_headline")
    experiments = list_experiments()
    matched = _matched(experiments, "arm", wanted["blind_arm"], wanted["aware_arm"], ["recipe", "model", "seed"])
    if matched.empty:
        return Verdict("no evidence", f"no matched {wanted['aware_arm']} and {wanted['blind_arm']} experiments")
    seeds_min, multiple = gates["checks"]["seeds_min"], _noise(gates)
    pairs = list(zip(matched["exp_id_a"], matched["exp_id_b"], strict=True))
    reads, null, notes = [], [], []
    for test_set in wanted["test_sets"]:
        results = [_compared(a, b, test_set, wanted["metric"]) for a, b in pairs if test_set in _tests(a) & _tests(b)]
        done = [result for result in results if isinstance(result, dict)]
        if not done:
            notes.append(f"{test_set}: not compared")
            continue
        gain = float(np.mean([result["diff"] for result in done]))
        sd = pooled_sd([[result["a"] for result in done], [result["b"] for result in done]])
        noise = f", gain {gain:.3f} vs {multiple:g}× seed SD {multiple * sd:.3f}" if sd is not None else ""
        notes.append(f"{test_set} ({len(done)} seeds) " + ", ".join(_delta(result) for result in done) + noise)
        excludes = all(result["lo"] is not None and result["lo"] > 0 for result in done)
        if len(done) >= seeds_min:
            (reads if excludes and _above_noise(gain, sd, multiple) else null).append(test_set)
    rows = _rows(read_results(), co["metric"], co["test_set"])
    rows = rows[rows["admissible"].fillna(False).astype(bool) & rows["n_neg"].ge(co["min_negatives"])]
    swap, blind = _means(rows, co["swap_arm"])[0], _means(rows, co["blind_arm"])[0]
    co_note = "co-headline: no admissible rows"
    if swap is not None and blind is not None:
        sd = _seed_sd(rows, [co["swap_arm"], co["blind_arm"]])
        counts = 100 * (swap - blind) >= co["points"] and _above_noise(swap - blind, sd, multiple)
        noise = f"{multiple:g}× seed SD {100 * multiple * sd:.1f}" if sd is not None else "no seed SD"
        co_note = f"co-headline {100 * (swap - blind):+.1f} points (needs {co['points']} and {noise}): "
        co_note += "counts" if counts else "does not count"
    detail = "; ".join([*notes, co_note])
    evidence = sorted({*matched["exp_id_a"], *matched["exp_id_b"]})
    if reads:
        return Verdict("pass", f"the monitor reads the task ({', '.join(reads)}): {detail}", evidence)
    if len(null) == len(wanted["test_sets"]):
        return Verdict("fail", f"no evidence that it does: {detail}", evidence)
    return Verdict("provisional", f"exploratory or incomplete: {detail}", evidence)


# D12 ------------------------------------------------------------------------------------------------------------


def _d12(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    guard = rule(item, "spend_guard")
    experiments = list_experiments()
    spent = budget.spent()
    if experiments.empty and budget.ledger().empty:
        return Verdict("no evidence", "no experiments yet")
    seeds_min = gates["checks"]["seeds_min"]
    counts = experiments.groupby(["recipe", "arm", "model"])["seed"].nunique()
    seeded = int((counts >= seeds_min).sum())
    detail = f"spend ${spent:.2f} of the ${guard['limit_usd']:.2f} guard; {seeded} of {len(counts)} arms have "
    detail += f"{seeds_min}+ seeds; {_noise_lines(rule(item, 'seed_noise')['sd_multiple'])}"
    return Verdict("fail" if spent > guard["limit_usd"] else "open", detail, [str(budget.ledger_path())])


def _noise_lines(multiple: float) -> str:
    """Per test set, the AUROC gain that clears the seed-noise rule: multiple × the pooled seed SD of every arm with
    two or more seeds on it."""
    rows = _rows(read_results(), "auroc")
    rows = rows[~rows["kind"].eq("pilot")]
    lines = []
    for test_set, part in rows.groupby("test_set", sort=True):
        arms = [group["value"].astype(float).tolist() for _, group in part.groupby(["recipe", "arm", "model"])]
        sd = pooled_sd(arms)
        if sd is not None:
            lines.append(f"{test_set} {multiple * sd:.3f} ({sum(len(arm) > 1 for arm in arms)} arms)")
    if not lines:
        return "no arm has two seeds on a test set yet, so no seed SD"
    return f"a gain counts above {multiple:g}× seed SD: AUROC " + ", ".join(lines)


# D13 ------------------------------------------------------------------------------------------------------------


def _matched_cells(test_set: str) -> list[tuple[str, dict[str, Any]]]:
    """(exp_id, its metrics.json matched AUROC cell) for each non-pilot results row of the metric on the test set,
    oldest first; the cell is empty when the experiment's folder is not here."""
    rows = _rows(read_results(), MATCHED, test_set)
    found = []
    for row in rows[~rows["kind"].eq("pilot")].sort_values("created", kind="stable").itertuples():
        try:
            cell = read_metrics(str(row.exp_id))["test_sets"][test_set].get(MATCHED) or {}
        except (FileNotFoundError, KeyError):
            cell = {}
        found.append((str(row.exp_id), cell))
    return found


def _interval(cell: dict[str, Any]) -> str:
    return f"{_fmt(cell.get('value'))} [{_fmt(cell.get('lo'))}, {_fmt(cell.get('hi'))}]"


def _group_mean(cell: dict[str, Any]) -> str:
    return f"{_interval(cell)} over {cell.get('n_groups')} groups"


def _families(wanted: dict[str, Any], cell: dict[str, Any]) -> str:
    """Each family's group mean with its interval and groups: the rule's families in its order, then any other
    namespace the cell holds. A family with fewer than min_family_groups groups has no value, only too few groups."""
    per_namespace = cell.get("per_namespace") or {}
    least = wanted["min_family_groups"]
    parts = []
    for name in [*wanted["families"], *sorted(set(per_namespace) - set(wanted["families"]))]:
        found = per_namespace.get(name) or {}
        groups = found.get("n_groups") or 0
        if groups >= least:
            parts.append(f"{name} {_group_mean(found)}")
        else:
            parts.append(f"{name} too few groups ({groups}, fewer than {least})")
    return ", ".join(parts)


def _headline(wanted: dict[str, Any], recipe: str) -> tuple[Check, list[str]]:
    """The newest matched AUROC on the rule's test set whose group mean has an interval over at least min_groups
    groups: the group mean, each family's, and the pooled pair-weighted value beside them. A cell without "pooled"
    was scored when its value was the pooled one, and is no evidence until it is scored again."""
    cells = _matched_cells(wanted["test_set"])
    evidence = sorted({exp_id for exp_id, _ in cells})
    least = wanted["min_groups"]
    ready = [
        (exp_id, cell)
        for exp_id, cell in cells
        if "pooled" in cell
        and cell.get("lo") is not None
        and cell.get("hi") is not None
        and (cell.get("n_groups") or 0) >= least
    ]
    if ready:
        exp_id, cell = ready[-1]
        found = f"{exp_id} matched AUROC group mean {_group_mean(cell)} ({_families(wanted, cell)})"
        found += f", pooled over pairs {_interval(cell['pooled'])} over {cell.get('n_pairs')} pairs"
        found += f" (newest of {len(ready)})" if len(ready) > 1 else ""
        return ("headline", True, found), evidence
    if not cells:
        found = f"no matched AUROC on {wanted['test_set']}: just baseline {recipe} tfidf_blind"
    else:
        exp_id, cell = cells[-1]
        groups = cell.get("n_groups") or 0
        if not cell:
            found = f"{exp_id}'s metrics are not here"
        elif groups < least:
            found = f"{exp_id} has {groups} groups with both classes, fewer than {least}"
        elif "pooled" not in cell:
            found = f"{exp_id} was scored before the group mean was the matched AUROC: run it again"
        else:
            found = f"{exp_id} has no interval for its group mean"
    return ("headline", None, f"no evidence: {found}"), evidence


def _d13(item: dict[str, Any], gates: dict[str, Any]) -> Verdict:
    balance = rule(item, "balance")
    recipe = balance["recipe"]
    stats_path = _newest(lab_data_dir() / "examples", "*/stats.json", lambda stats: _recipe_name(stats) == recipe)
    checks: list[Check] = []
    evidence = []
    if stats_path is None:
        checks.append(("balance", None, f"no {recipe} examples: just examples {recipe}"))
    else:
        train = (_json(stats_path).get("stratum_only_auroc") or {}).get("train")
        limit = balance["stratum_only_max"]
        if train is None:
            checks.append(("balance", None, f"{recipe}: no train stratum-only AUROC; rebuild: just examples {recipe}"))
        else:
            found = f"{recipe} train stratum-only AUROC {train:.3f}, at most {limit:.2f}"
            checks.append(("balance", train <= limit + 1e-12, found))
        evidence.append(str(stats_path))
    headline, experiments = _headline(rule(item, "headline"), recipe)
    return _combine([*checks, headline], evidence + experiments)


EVALUATORS: dict[str, Callable[[dict[str, Any], dict[str, Any]], Verdict]] = {
    "D1": _d1,
    "D2": _d2,
    "D3": _d3,
    "D4": _d4,
    "D5": _d5,
    "D6": _d6,
    "D7": _d7,
    "D8": _d8,
    "D9": _d9,
    "D10": _d10,
    "D11": _d11,
    "D12": _d12,
    "D13": _d13,
}


# Rules edited after their evidence ---------------------------------------------------------------------------------


def _created(evidence: list[str]) -> list[tuple[datetime, str]]:
    """When each cited experiment was created; file paths are not experiments and are skipped."""
    found = []
    results = read_results()
    for name in evidence:
        try:
            created = read_meta(name).get("created")
        except (FileNotFoundError, OSError):
            rows = results.loc[results["exp_id"].eq(name), "created"].dropna()
            created = rows.min() if len(rows) else None
        if created:
            when = datetime.fromisoformat(str(created))
            found.append((when if when.tzinfo else when.replace(tzinfo=UTC), name))
    return found


def _entry_at(revision: str, folder: Path, name: str, decision_id: str) -> dict[str, Any] | None:
    text = git("show", f"{revision}:./{name}", cwd=folder)
    if text is None:
        return None
    try:
        items = tomllib.loads(text).get("decision", [])
    except tomllib.TOMLDecodeError:
        return None
    return next((entry for entry in items if entry.get("id") == decision_id), None)


def edited_after_evidence(decision_id: str, evidence: list[str]) -> list[str]:
    """A warning when this decision's entry in gates.toml changed, in a commit or not yet committed, after the
    earliest experiment cited as its evidence was created.

    A commit is dated by its author date, which rebases and cherry-picks keep (they restamp the committer date). The
    commit that first adds the entry registers the rules, so it counts as made on frozen_on, whenever a squash-merge
    later restamped it."""
    created = _created(evidence)
    path = gates_path()
    if not created or not path.exists():
        return []
    first, cited = min(created)
    folder, name = path.parent.resolve(), path.name
    log = git("log", "--format=%H %aI", "--", name, cwd=folder)
    history = [line.split(" ", 1) for line in log.splitlines()] if log else []
    entries = [
        (sha, datetime.fromisoformat(stamp), _entry_at(sha, folder, name, decision_id)) for sha, stamp in history
    ]
    warnings = []
    gates = load(path)
    current = decision(gates, decision_id)
    registered = datetime.combine(date.fromisoformat(gates["frozen_on"]), time(), UTC) if "frozen_on" in gates else None
    if entries and current != entries[0][2]:
        warnings.append(f"{decision_id}'s rules have uncommitted edits made after its first evidence ({cited})")
    for index, (sha, stamp, entry) in enumerate(entries):
        older = entries[index + 1][2] if index + 1 < len(entries) else None
        if entry != older:
            if older is None and registered is not None:
                stamp = registered
            if stamp > first:
                warnings.append(
                    f"{decision_id}'s rules changed in {sha[:7]} on {stamp.astimezone(UTC):%Y-%m-%d} UTC, after its "
                    f"first evidence ({cited}, created {first.astimezone(UTC):%Y-%m-%d} UTC)"
                )
            break
    return warnings


def evaluate(decision_id: str, gates: dict[str, Any] | None = None) -> dict[str, Any]:
    gates = gates or load()
    item = decision(gates, decision_id)
    verdict = EVALUATORS[decision_id](item, gates)
    return {
        "id": decision_id,
        "title": item["title"],
        "due": item["due"],
        "status": verdict.status,
        "detail": verdict.detail,
        "evidence": verdict.evidence,
        "warnings": edited_after_evidence(decision_id, verdict.evidence),
    }


# The decision log ------------------------------------------------------------------------------------------------


def log_path() -> Path:
    return decisions_dir() / "log.md"


def log_entries(path: Path | None = None) -> list[dict[str, str]]:
    """Each recorded decision: date, id and title from its heading, and its "- key: value" lines."""
    path = path or log_path()
    entries: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        if heading := HEADING.match(line):
            entries.append(heading.groupdict())
        elif entries and (bullet := BULLET.match(line)):
            entries[-1][bullet["key"]] = bullet["value"]
    return entries


def _one_line(text: str) -> str:
    return " ".join(text.split())


def record(
    decision_id: str, option: str, by: str, exp_ids: list[str], note: str = "", verdict: dict[str, Any] | None = None
) -> str:
    """Append a dated entry to decisions/log.md, with the verdict as it stands, the experiments and the git sha."""
    gates = load()
    item = decision(gates, decision_id)
    verdict = verdict or evaluate(decision_id, gates)
    stamp = now()
    status = git("status", "--porcelain", "--untracked-files=no")
    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    state = "unknown" if status is None else ("dirty" if status else "clean")
    entry = "\n".join(
        [
            f"## {stamp[:10]} · {decision_id} · {item['title']}",
            "",
            f"- recorded: {stamp}",
            f"- by: {_one_line(by)}",
            f"- option: {_one_line(option)}",
            f"- verdict: {verdict['status']}: {_one_line(verdict['detail'])}",
            f"- experiments: {', '.join(exp_ids) or 'none'}",
            f"- git: {sha} ({state})",
            f"- note: {_one_line(note) or '-'}",
            "",
        ]
    )
    path = log_path()
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    trailing = len(existing) - len(existing.rstrip("\n"))
    gap = "\n" * max(0, 2 - trailing) if existing else ""  # one blank line between entries
    with path.open("a", encoding="utf-8") as f:
        f.write(gap + entry)
    return entry
