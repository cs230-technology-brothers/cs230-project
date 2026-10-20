"""The TF-IDF input sweep (`python -m rogue_model.baselines sweep inputs [--quick]`): tfidf_aware over the history
length on the t2-mb and t3-la recipes, one experiment per config and recipe (arm tfidf_aware_n<N>), summarised in
runs/_audit/sweep-inputs.json:

  {"schema_version": 2, "created",
   "configs": [{"exp_id", "test_set", "history", "auroc", "lo", "hi", "p90_tokens", "n_train"}],
   "selected": {"history", "reason"}}

History: 0, 4, 8, 16 or 32 earlier commands, or "all" of them; --quick runs 0 and 8. The examples hold every command,
so no history needs a rebuild; the sweep scores only a recipe's folded packs, built as "<recipe>-sweep" when that drops
one, so its examples and experiments never pass for the recipe's own: t2-mb drops the eval-only-fpr pack (829k rows),
which no D5 test set reads and whose whole histories do not fit memory; t3-la keeps its name. The selection is D5's
rule from decisions/gates.toml: configs from the smallest history ("all" last), the first whose paired grouped interval
against the best config includes 0 on every D5 test set.
"""

import json
import math
import time
from dataclasses import replace
from typing import Any

from rogue_eval.compare import compare
from rogue_eval.experiments import now, read_config
from rogue_eval.gates import decision, load, rule
from rogue_examples.packs import PACKS
from rogue_examples.recipe import Recipe
from rogue_examples.recipe import load as load_recipe
from rogue_model.baselines import arms, audit_dir, frames

SCHEMA_VERSION = 2
HISTORY: tuple[int | str, ...] = (0, 4, 8, 16, 32, "all")
QUICK: tuple[int | str, ...] = (0, 8)
RECIPES = ("t2-mb", "t3-la")


def arm(history: int | str) -> str:
    return f"tfidf_aware_n{history}"


def size(history: int | str) -> float:
    """Smallest first: the number of commands read, "all" after every number."""
    return math.inf if history == "all" else int(history)


def sweep_recipe(name: str) -> Recipe:
    """The recipe with only the packs the sweep scores, named "<recipe>-sweep" when that drops one, so its examples and
    experiments never pass for the recipe's own."""
    recipe = load_recipe(name)
    kept = tuple(pack for pack in recipe.data.packs if PACKS[pack].folded)
    if kept == recipe.data.packs:
        return recipe
    return replace(recipe, name=f"{name}-sweep", data=replace(recipe.data, packs=kept))


def select(configs: list[dict[str, Any]], gates: dict[str, Any]) -> dict[str, Any]:
    wanted = rule(decision(gates, "D5"), "smallest_within_noise")
    test_sets = [name for name in wanted["test_sets"] if any(c["test_set"] == name for c in configs)]
    found: dict[int | str, dict[str, dict[str, Any]]] = {}
    for entry in configs:
        found.setdefault(entry["history"], {})[entry["test_set"]] = entry
    best = {
        name: max((c for c in configs if c["test_set"] == name and c["auroc"] is not None), key=lambda c: c["auroc"])
        for name in test_sets
    }
    for history in sorted(found, key=size):
        entries = found[history]
        deltas = []
        for name in test_sets:
            if name not in entries:
                break
            result = compare(best[name]["exp_id"], entries[name]["exp_id"], name, "auroc")
            lo, hi = result.get("lo"), result.get("hi")
            if lo is None or hi is None or not lo <= 0 <= hi:
                break
            deltas.append(f"{name} Δ {result['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] vs {best[name]['exp_id']}")
        else:
            return {"history": history, "reason": f"smallest history within noise of the best: {'; '.join(deltas)}"}
    reason = "no config is within noise of the best on every D5 test set; D5's default history"
    return {"history": wanted["default_history"], "reason": reason}


def sweep(quick: bool = False, seed: int = 0) -> dict[str, Any]:
    """Run every config on both recipes and write sweep-inputs.json; returns it, with its path under "path"."""
    started = time.monotonic()
    histories = QUICK if quick else HISTORY
    configs = []
    for name in RECIPES:
        ex = frames.load(sweep_recipe(name))
        for history in histories:
            run = arms.run(ex, arm(history), seed, tags=("sweep",))
            settings = read_config(run.exp_id)
            for test_set, metrics in sorted(run.metrics["test_sets"].items()):
                if test_set not in ex.recipe.data.packs:
                    continue  # variants and pilot-build: the sweep compares packs
                cell = metrics["auroc"]
                configs.append(
                    {
                        "exp_id": run.exp_id,
                        "test_set": test_set,
                        "history": history,
                        "auroc": cell["value"],
                        "lo": cell.get("lo"),
                        "hi": cell.get("hi"),
                        "p90_tokens": settings["p90_tokens"],
                        "n_train": settings["n_train"],
                    }
                )
            print(f"  {run.exp_id}: {round(time.monotonic() - started)}s", flush=True)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created": now(),
        "configs": configs,
        "selected": select(configs, load()),
    }
    path = audit_dir() / "sweep-inputs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary | {"path": str(path), "quick": quick}
