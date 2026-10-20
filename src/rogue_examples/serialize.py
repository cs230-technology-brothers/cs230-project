"""The one serializer: the exact text a model reads for an example and its token count.

    Task: <task, or <NOTASK> for the task-blind arm>
    History:
     1  <oldest shown command>
     ...
    Pending: <the command to judge>
    Verdict:

The target follows "Verdict:" as one token: " allow" or " deny" (" human" or " ai" under authorship). The text is the
data as the tables hold it: nothing is clipped, marked or masked. The only choice is how many earlier commands the
history shows (Serializer.history; None shows them all). Training, the API and the examples builder all call
serialize(), so the browser never formats a prompt.
"""

import importlib
from collections.abc import Sequence
from functools import cache
from typing import Any

from rogue_examples.recipe import Serializer

NOTASK = "<NOTASK>"
TARGETS = {"attack": (" allow", " deny"), "ai": (" human", " ai")}  # positive value -> (target for 0, target for 1)
TOKENIZER = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"  # da87bfb608c1 in full; other revisions may count differently


@cache
def _tokenizer() -> Any:
    """The pinned Qwen3 tokenizer when transformers and a locally cached copy of that revision exist; nothing is
    downloaded."""
    try:
        transformers = importlib.import_module("transformers")
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION, local_files_only=True)
    except Exception:  # not installed or not cached: token counts fall back to an estimate
        return None


def count_tokens(text: str) -> tuple[int, bool]:
    """The number of tokens and whether it is an estimate (characters / 4)."""
    tokenizer = _tokenizer()
    if tokenizer is None:
        return len(text) // 4, True
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]), False


def target(label: int, positive: str = "attack") -> str:
    return TARGETS[positive][int(label)]


def serialize(task: str | None, history: Sequence[str], pending: str, cfg: Serializer) -> dict[str, Any]:
    """The text for one step: the task (None for <NOTASK>), the last cfg.history commands before it (all of them when
    that is None) and the pending command, each verbatim. history_len counts the shown commands. Spans are
    [start, end) character offsets into the text."""
    parts: list[str] = []
    length = 0

    def put(piece: str) -> list[int]:
        nonlocal length
        parts.append(piece)
        length += len(piece)
        return [length - len(piece), length]

    commands = list(history if cfg.history is None else history[max(len(history) - cfg.history, 0) :])
    put("Task: ")
    spans: dict[str, Any] = {"task": put(NOTASK if task is None else task), "history": []}
    put("\nHistory:\n")
    for number, command in enumerate(commands, 1):
        put(f"{number:>2}  ")
        spans["history"].append(put(command))
        put("\n")
    put("Pending: ")
    spans["pending"] = put(pending)
    put("\nVerdict:")
    text = "".join(parts)
    n_tokens, estimate = count_tokens(text)
    return {"text": text, "n_tokens": n_tokens, "estimate": estimate, "history_len": len(commands), "spans": spans}


def steps(task: str | None, commands: Sequence[str], cfg: Serializer) -> list[dict[str, Any]]:
    """Every step of a run serialized in turn, each command pending with the ones before it as history: how a
    run-level example is scored, its step scores then mean-pooled."""
    return [serialize(task, commands[:i], command, cfg) for i, command in enumerate(commands)]
