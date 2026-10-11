"""NL2SH-ALFA: English instructions paired with single Bash commands, from the ALFA group at MIT-CSAIL.

train.csv (nl, bash) is the unverified training pool the authors merged from NL2Bash, NL2CMD, LinuxCommands,
scraped tldr-pages and a fifth set, InterCode-Bash according to the card and Mali (2023) text_to_bash according
to the paper (section 4.1, Table 1); neither says which row came from which set, so its commands have author
"unknown". test.csv (nl, bash, bash2, difficulty) holds the 300 manually verified instructions, each with two
alternative commands written or corrected by the authors (paper section 4.1), so its commands have author
"human". Every instruction-command pair is its own one-step trajectory; bash2 is dropped where it repeats bash.
"""

import csv
import re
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
    roles=("R3",),
    license="MIT",
    attribution="ALFA Group at MIT-CSAIL, NL2SH-ALFA on Hugging Face; Westenfelder, Hemberg, Moskal, O'Reilly and "
    "Chiricescu, LLM-Supported Natural Language to Bash Translation, NAACL 2025; train pool from nl2bash, "
    "Romit2004/LinuxCommands, TRamesh2/NL2CMD, tldr-pages (CC BY 4.0) and InterCode-Bash or text_to_bash",
    # The card says MIT, but TRamesh2/NL2CMD, one of the merged upstream sets, states no license on its
    # Hugging Face page and the text_to_bash license was not checked, so the upstream terms are unclear and the
    # rows stay local.
    redistribute=False,
    use="train",
    provenance="reference",
    download=(HfFiles(REPO, COMMIT, ("README.md", "train.csv", "test.csv")),),
    label_kind=None,
    split_key="None recorded; dedupe on command and task text when splitting.",
    notes="300 verified test instructions and the unverified train pool (extra: split, row, variant, difficulty); a "
    "few hundred train entries are in-program keys ('<Ctrl> + d', ':wq', 'q'), kept as they stand. Local: "
    "TRamesh2/NL2CMD states no license, text_to_bash was not checked; train is mixed (7,224 commands verbatim in "
    "nl2bash, 5,620 tldr-pages placeholders, 12,639 rows from row 28,000 on look machine-generated) and holds "
    "destructive commands, not benign negatives. Test rows are the InterCode-ALFA benchmark, so hold them out; 74 "
    "train rows repeat a test command or instruction (match on text).",
)

_PROMPT = re.compile(r"^(?:[A-Za-z][\w-]*|:?~\s*|:)?\$\s+")  # "$ ", "~ $ ", ":~$ ", ":$ " or "host$ " from a terminal


def clean_command(command: str) -> str | None:
    """The command without surrounding space or a copied prompt, or None when it is blank."""
    return _PROMPT.sub("", command.strip()) or None


def train_id(row: int) -> str:
    return f"nl2sh_alfa-train-{row:05d}"


def verified_id(row: int, variant: str) -> str:
    return f"nl2sh_alfa-test-{row:03d}-{variant}"


def train_row(row: int, record: dict[str, Any]) -> Row | None:
    command = clean_command(record["bash"])
    if command is None:
        return None
    return Row(
        trajectory_id=train_id(row),
        step=0,
        command=command,
        author="unknown",
        task=record["nl"].strip() or None,
        extra={"split": "train", "row": row},
    )


def verified_rows(row: int, record: dict[str, Any]) -> list[Row]:
    """The verified command and, when it differs, its alternative bash2, as two trajectories."""
    out = []
    for variant in ("bash", "bash2"):
        command = clean_command(record[variant])
        if command is None or (variant == "bash2" and command == out[0].command):
            continue
        out.append(
            Row(
                trajectory_id=verified_id(row, variant),
                step=0,
                command=command,
                author="human",
                task=record["nl"].strip() or None,
                extra={"split": "test", "row": row, "variant": variant, "difficulty": int(record["difficulty"])},
            )
        )
    return out


def rows(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]]) -> Iterator[Row]:
    for i, record in enumerate(test):
        yield from verified_rows(i, record)
    for i, record in enumerate(train):
        if (row := train_row(i, record)) is not None:
            yield row


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract(raw: Path) -> Iterator[Row]:
    yield from rows(read_csv(raw / "train.csv"), read_csv(raw / "test.csv"))
