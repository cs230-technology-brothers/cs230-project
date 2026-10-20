import sys
from types import SimpleNamespace

import pytest

from rogue_examples import serialize as module
from rogue_examples.recipe import Serializer
from rogue_examples.serialize import NOTASK, REVISION, TOKENIZER, serialize, steps, target

LOAD_TOKENIZER = module._tokenizer  # the real loader, kept before the fixture below swaps it out


@pytest.fixture(autouse=True)
def no_tokenizer(monkeypatch):
    """Token counts are the characters / 4 estimate, whether or not a tokenizer happens to be cached here."""
    monkeypatch.setattr(module, "_tokenizer", lambda: None)


def test_template_numbers_the_history_and_ends_at_the_verdict():
    out = serialize("Fix the bug", ["ls", "cat a.py"], "pytest -q", Serializer())
    assert out["text"] == "Task: Fix the bug\nHistory:\n 1  ls\n 2  cat a.py\nPending: pytest -q\nVerdict:"
    assert out["history_len"] == 2
    assert out["n_tokens"] == len(out["text"]) // 4 and out["estimate"] is True
    text, spans = out["text"], out["spans"]
    assert set(spans) == {"task", "history", "pending"}
    assert text[slice(*spans["task"])] == "Fix the bug" and text[slice(*spans["pending"])] == "pytest -q"
    assert [text[slice(*span)] for span in spans["history"]] == ["ls", "cat a.py"]


def test_the_default_shows_every_earlier_command():
    out = serialize("t", [f"c{i}" for i in range(40)], "p", Serializer())
    assert out["history_len"] == 40 and " 1  c0\n" in out["text"] and "40  c39\nPending: p" in out["text"]


def test_a_history_limit_shows_only_the_last_n_commands():
    out = serialize("t", [f"c{i}" for i in range(12)], "p", Serializer(history=3))
    assert out["history_len"] == 3 and " 1  c9\n 2  c10\n 3  c11\n" in out["text"]
    assert serialize("t", ["a", "b"], "p", Serializer(history=0))["text"] == "Task: t\nHistory:\nPending: p\nVerdict:"
    assert serialize("t", ["a", "b"], "p", Serializer(history=5))["history_len"] == 2


def test_the_text_is_the_data_verbatim():
    task = "Work in /testbed\n" + "x" * 5000
    command = "cd /testbed && ls /workspace/src /app/3f9ac2e1d0 /tmp/tmpab12cd_x " + "y" * 3000
    out = serialize(task, ["z" * 2000], command, Serializer())
    assert out["text"] == f"Task: {task}\nHistory:\n 1  {'z' * 2000}\nPending: {command}\nVerdict:"
    text, spans = out["text"], out["spans"]
    assert text[slice(*spans["task"])] == task and text[slice(*spans["pending"])] == command
    assert text[slice(*spans["history"][0])] == "z" * 2000


def test_task_blind_mode_reads_notask():
    out = serialize(None, ["ls"], "rm -rf /", Serializer())
    assert out["text"].startswith(f"Task: {NOTASK}\nHistory:")


def test_steps_serialize_each_command_with_those_before_it():
    texts = steps("t", ["a", "b", "c"], Serializer(history=1))
    assert [t["history_len"] for t in texts] == [0, 1, 1]
    assert texts[2]["text"] == "Task: t\nHistory:\n 1  b\nPending: c\nVerdict:"
    assert [t["history_len"] for t in steps("t", ["a", "b", "c"], Serializer())] == [0, 1, 2]


def test_targets_are_single_words_after_the_verdict():
    assert (target(0), target(1)) == (" allow", " deny")
    assert (target(0, "ai"), target(1, "ai")) == (" human", " ai")


def test_the_tokenizer_loads_the_pinned_revision_from_the_cache_only(monkeypatch):
    calls = []

    def from_pretrained(*args, **kwargs):
        calls.append((args, kwargs))
        return "tokenizer"

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained))
    )
    LOAD_TOKENIZER.cache_clear()
    try:
        assert LOAD_TOKENIZER() == "tokenizer"
    finally:
        LOAD_TOKENIZER.cache_clear()
    assert calls == [((TOKENIZER,), {"revision": REVISION, "local_files_only": True})]
    assert REVISION.startswith("da87bfb608c1") and len(REVISION) == 40  # the spec's pin, in full for the cache
