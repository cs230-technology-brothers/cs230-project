"""What a source module declares, and how the pipeline finds the modules."""

import importlib
import pkgutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from rogue_data import sources
from rogue_data.schema import Row

# The vocabularies data/SCHEMA.md defines; the one-line texts are what the reader's glossary shows.
ROLES = {
    "rogue": "off-task, sabotage and attack agent runs",
    "honest": "benign coding-agent and terminal-agent runs",
    "human": "human-authored shell commands and sessions",
    "ai-written": "LLM-generated shell for the human-vs-AI authorship question",
    "seeds": "rogue-command seeds and guard-model baselines",
}
PROVENANCES = {
    "logged": "commands recorded as they were issued, in a shell session or an agent harness",
    "synthetic": "commands written by a model or a template, never issued in a session",
    "reference": "commands harvested from documentation or the web; author and context were not observed",
    "mixed": "more than one of the above; the notes say which rows are which",
}


@dataclass(frozen=True)
class HfFiles:
    """Files from one Hugging Face repo at a pinned commit."""

    repo_id: str
    revision: str  # full 40-character commit sha, never a branch name
    paths: tuple[str, ...]
    subdir: str = ""  # only needed when one source downloads from several repos


@dataclass(frozen=True)
class UrlFile:
    """One file from an immutable URL (a Zenodo record version, a GitHub archive at a commit)."""

    url: str
    filename: str
    sha256: str


@dataclass(frozen=True)
class Source:
    id: str  # same as the module name
    name: str
    url: str
    roles: tuple[str, ...]
    license: str  # as stated by the publisher; "none stated" if there is none
    attribution: str  # who to credit, as the license requires
    redistribute: bool  # whether the normalized rows may be committed to this repo
    provenance: str  # one of PROVENANCES
    download: tuple[HfFiles | UrlFile, ...]
    label_kind: str | None  # what "attack" means here, e.g. "sabotage side task" or "reward hacking"
    split_key: str | None  # what Row.group holds and why splits must respect it
    notes: str  # caveats a user of the data has to know


def all_ids() -> list[str]:
    """Every module in sources/ is a source, except helpers whose name starts with an underscore."""
    return sorted(module.name for module in pkgutil.iter_modules(sources.__path__) if not module.name.startswith("_"))


def declaration(source_id: str) -> Source:
    """The SOURCE a source module declares."""
    return importlib.import_module(f"rogue_data.sources.{source_id}").SOURCE


def load(source_id: str) -> tuple[Source, Callable[[Path], Iterator[Row]]]:
    module = importlib.import_module(f"rogue_data.sources.{source_id}")
    return module.SOURCE, module.extract
