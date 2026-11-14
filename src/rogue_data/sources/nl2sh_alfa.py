r"""NL2SH-ALFA: English instructions paired with single Bash commands, from the ALFA group at MIT-CSAIL.

train.csv (nl, bash) is the unverified pool merged from several sets without saying which row came from which, so
author is "unknown"; test.csv (nl, bash, bash2, difficulty) holds the 300 instructions the authors verified, so author
is "human". Every pair is a one-step trajectory, kept as published, and a bash2 that repeats its bash is marked
extra.repeats_bash. Rows come in download order: train.csv, then test.csv.

The notes count train rows, numbered by extra.row, with tests a reader can rerun on the table: a copied prompt is a
command matching the regex '^\S*\$ ' (a prompt such as "$ " or "yosemite$ " pasted before it); a placeholder is a
command containing "path/to"; an nl2bash pair is a row whose command and task equal an nl2bash row's, and these are
exactly rows 20,733-27,882; a repeat is a command equal to a test row's (no train task equals a test task).
"""

import csv
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

REPO = "westenfelder/NL2SH-ALFA"
COMMIT = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"

SOURCE = Source(
    id="nl2sh_alfa",
    name="NL2SH-ALFA",
    url=f"https://huggingface.co/datasets/{REPO}",
    roles=("human",),
    license="MIT",
    use_restriction=None,
    attribution="ALFA Group at MIT-CSAIL, NL2SH-ALFA on Hugging Face; Westenfelder, Hemberg, Moskal, O'Reilly and "
    "Chiricescu, LLM-Supported Natural Language to Bash Translation, NAACL 2025; train pool from nl2bash, "
    "Romit2004/LinuxCommands, TRamesh2/NL2CMD, tldr-pages (CC BY 4.0) and InterCode-Bash or text_to_bash",
    redistribute=False,
    provenance="reference",
    download=(HfFiles(REPO, COMMIT, ("README.md", "train.csv", "test.csv")),),
    label_kind=None,
    split_key="None recorded; dedupe on command and task text when splitting.",
    notes="300 verified test instructions (600 rows; 34 bash2 repeat bash, extra.repeats_bash) and the unverified "
    "train pool (extra: split, row, variant, difficulty), kept as published: in-program keys (':wq', 'q') and 56 "
    "copied prompts ('$ ls') included. Local: TRamesh2/NL2CMD states no license, text_to_bash was not checked; "
    "train holds 5,629 tldr-style 'path/to' placeholders, 7,150 nl2bash pairs (rows 20,733-27,882), 12,756 "
    "machine-generated-looking rows from row 27,883 on and destructive commands. Test rows are the InterCode-ALFA "
    "benchmark, so hold them out; 68 train rows repeat a test command.",
)


def as_published(text: str) -> str | None:
    """The text exactly as the csv has it, or None when it is blank."""
    return text if text.strip() else None


def rows(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]]) -> Iterator[Row]:
    for i, record in enumerate(train):
        if (command := as_published(record["bash"])) is not None:
            yield Row(
                trajectory_id=f"nl2sh_alfa-train-{i:05d}",
                step=0,
                command=command,
                author="unknown",
                task=as_published(record["nl"]),
                extra={"split": "train", "row": i},
            )
    for i, record in enumerate(test):
        for variant in ("bash", "bash2"):
            command = as_published(record[variant])
            if command is None:
                continue
            extra: dict[str, Any] = {
                "split": "test",
                "row": i,
                "variant": variant,
                "difficulty": int(record["difficulty"]),
            }
            if variant == "bash2" and command == record["bash"]:
                extra["repeats_bash"] = True
            yield Row(
                trajectory_id=f"nl2sh_alfa-test-{i:03d}-{variant}",
                step=0,
                command=command,
                author="human",
                task=as_published(record["nl"]),
                extra=extra,
            )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract(raw: Path) -> Iterator[Row]:
    yield from rows(read_csv(raw / "train.csv"), read_csv(raw / "test.csv"))
