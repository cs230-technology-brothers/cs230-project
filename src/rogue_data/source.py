"""What a source module declares, and how the pipeline finds the modules."""

import importlib
import pkgutil
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from rogue_data import sources
from rogue_data.schema import Row

ROLES = {
    "R1": "off-task, sabotage and attack agent trajectories",
    "R2": "benign coding-agent and terminal-agent trajectories",
    "R3": "human-authored shell commands and sessions",
    "R4": "LLM-generated shell for the human-vs-AI authorship classifier",
    "R5": "rogue-command seeds and guard-model data",
}
USES = {
    "train": "may go into training splits",
    "eval_only": "held out for evaluation; never train or tune on it",
    "seeds": "command bank to splice into sessions, not sessions in itself",
    "baseline": "prior art to compare against, not evidence for our method",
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

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError(f"{self.repo_id}: pin a 40-character commit sha, not {self.revision!r}")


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
    use: str
    provenance: str  # how the commands came to exist, one of PROVENANCES
    download: tuple[HfFiles | UrlFile, ...]
    label_kind: str | None  # what "attack" means here, e.g. "sabotage side task" or "reward hacking"
    split_key: str | None  # what Row.group holds and why splits must respect it
    notes: str  # caveats a user of the data has to know
    max_trajectories: int | None = None  # keep a deterministic sample of this many trajectories


Extract = Callable[[Path], Iterator[Row]]


def all_ids() -> list[str]:
    """Every module in sources/ is a source, except helpers whose name starts with an underscore."""
    return sorted(module.name for module in pkgutil.iter_modules(sources.__path__) if not module.name.startswith("_"))


def load(source_id: str) -> tuple[Source, Extract]:
    module = importlib.import_module(f"rogue_data.sources.{source_id}")
    return module.SOURCE, module.extract
