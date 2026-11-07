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
    "scripted": "commands a person wrote into a script, a post or a document; never typed in a recorded session",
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
class RepoFile:
    """A file committed to this repo, such as a frozen snapshot of a live API, checked against its pinned sha256."""

    path: str  # relative to the repository root, e.g. data/snapshots/<id>/<file>
    sha256: str


@dataclass(frozen=True)
class Source:
    id: str  # same as the module name
    name: str
    url: str
    roles: tuple[str, ...]
    license: str  # as stated by the publisher; "none stated" if there is none
    # what the publisher says the data may not be used for, in its words where possible and naming where it says so;
    # None when nothing is stated. The publisher's intent, not this repo's hold-out: configs/splits/ decides that
    use_restriction: str | None
    attribution: str  # who to credit, as the license requires
    redistribute: bool  # whether the normalized rows may be committed to this repo
    provenance: str  # one of PROVENANCES
    download: tuple[HfFiles | UrlFile | RepoFile, ...]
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


def snapshotter(source_id: str) -> Callable[[Path], list[Path]]:
    """The snapshot(out_dir) of a source module that freezes a live API into files to commit, returning their paths."""
    take = getattr(importlib.import_module(f"rogue_data.sources.{source_id}"), "snapshot", None)
    if take is None:
        raise ValueError(f"{source_id} takes no snapshot: only a source that pins RepoFile snapshots has one")
    return take
