"""CPU baselines for the Lab: one-feature shortcut probes, TF-IDF arms, overlap comparators, negatives transfer and
leave-one-source-out, the input sweep, the shortcut audit, the rename audit and the pilot import
(`python -m rogue_model.baselines`).

Every arm writes an ordinary experiment folder through rogue_eval.experiments (model "cpu"), scored out of fold: each
folded test pack by its own fold column, a pack without folds (eval-only-fpr) and held-out pool rows by a fit on every
training row. A pack variant is the same example scored once and written once per test set it belongs to.

Summaries other layers read, under runs/_audit/ (ROGUE_RUNS):
  <recipe>/shortcuts.json  the shortcut audit of one recipe (audit.py)
  <recipe>/rename.json     tfidf_blind on its t2-mb pack with the environment names rewritten (rename.py)
  transfer.json            negatives transfer and leave-one-source-out (transfer.py)
  sweep-inputs.json        the TF-IDF input sweep and the config it selects (sweep.py)
"""

from pathlib import Path

from rogue_eval import runs_dir


def audit_dir() -> Path:
    return runs_dir() / "_audit"
