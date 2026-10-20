"""The LoRA monitor and the prompted comparator: `python -m rogue_model.lora {train,predict,bench,prompted}`.

A model reads serialize()'s text for an example, which ends in "Verdict:", and the next token decides: its score is
logit(" deny") - logit(" allow") (" ai" and " human" under authorship), and training is cross-entropy over those two
logits only. Everything that needs torch, transformers or peft (the optional `train` group) lives in the modules that
import it (model, train, predict, bench, prompted); this module and arms and data import none of them.

runs/<exp_id>/folds/<k>/ holds one fold of a cross-fit ("all" when the recipe has no cross-fitted pack): its
checkpoints (checkpoint-<step>/, every 500 steps), adapter/, scores.parquet (the rows it scored), over_window.parquet
(the training and dev rows it skipped as longer than the model's window), curve.parquet and fold.json. The experiment
folder around it is rewritten through rogue_eval.experiments after every finished fold, from the folds done so far.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str | None  # a full commit sha; None only for a local folder


# Short names as they appear in experiment ids, pinned to a revision
MODELS = {
    "q06b": Model("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "q17b": Model("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "q4b": Model("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
}
ALIASES = {"qwen3-0.6b": "q06b", "qwen3-1.7b": "q17b", "qwen3-4b": "q4b"}


def model_name(name: str) -> str:
    """The short model name for a short name or an alias such as qwen3-0.6b."""
    short = ALIASES.get(name.lower(), name)
    if short not in MODELS:
        raise ValueError(f"unknown model {name!r}; models are {', '.join(MODELS)} (or {', '.join(ALIASES)})")
    return short


def revision_label(model: Model) -> str:
    """meta.json's model_revision: the repository and its pinned commit."""
    return f"{model.repo}@{model.revision}" if model.revision else model.repo
