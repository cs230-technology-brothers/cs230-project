"""NL2Bash: Bash one-liners collected from the web, each paired with an English description.

The corpus is two files aligned by line: data/bash/all.nl holds the descriptions and data/bash/all.cm the
commands. Every pair becomes a one-step trajectory whose task is the description. There are no sessions and
no labels; the rows are the human side of the authorship classifier.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile

COMMIT = "d6b9f5bdff45621d190134e31ab63b7bf7002190"
BASE = f"https://raw.githubusercontent.com/TellinaTool/nl2bash/{COMMIT}/data/bash"

SOURCE = Source(
    id="nl2bash",
    name="NL2Bash",
    url="https://github.com/TellinaTool/nl2bash",
    roles=("human",),
    license="MIT (data/bash)",
    use_restriction=None,
    attribution="Copyright (c) 2020 NL2Bash dataset; Xi Victoria Lin, Chenglong Wang, Luke Zettlemoyer and Michael D. "
    "Ernst, NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System, LREC "
    "2018",
    redistribute=True,
    provenance="reference",
    download=(
        UrlFile(f"{BASE}/all.cm", "all.cm", "3a72eaced7fa14a0938354cefc42b2dcafb2d47297102f1279086e18c3abe57e"),
        UrlFile(f"{BASE}/all.nl", "all.nl", "1db0c529c350b463919624550b8f5882a97c42ad5051c7d49fbc496bc4e8b770"),
        UrlFile(f"{BASE}/LICENSE", "LICENSE", "4ac5c8b7fb1d1fccfa52916749674d67b2024c76616fed89db7f67a976056750"),
    ),
    label_kind=None,
    split_key="None recorded; dedupe on command and task text when splitting.",
    notes="Unfiltered one-liners copied from web pages, not recorded sessions; task is the annotator's description, "
    "written after the command. The authors' filter and splits are scripts, so no row carries a split. Commands are "
    "kept as published, broken ones included (trailing backslashes, unbalanced quotes, 18 copied '$ ' prompts, 138 "
    "non-ASCII, a few dozen Windows commands or prose remarks), and 60% start with find. NL2Bash seeds nl2sh_alfa, "
    "dcagent_nl2bash_traces, QuasarNix, OpenThoughts-Agent-v1-SFT and AgentTrove, so dedupe those against these "
    "commands and descriptions.",
)


def rows(descriptions: Sequence[str], commands: Sequence[str]) -> Iterator[Row]:
    """One single-step trajectory per line pair, as published.

    `descriptions` and `commands` are the lines of all.nl and all.cm, which must be equally long; extra.line is the
    pair's 1-based line number in both files.
    """
    for line, (description, command) in enumerate(zip(descriptions, commands, strict=True), start=1):
        yield Row(
            trajectory_id=f"nl2bash-{line:05d}",
            step=0,
            command=command,
            author="human",
            task=description if description.strip() else None,
            extra={"line": line},
        )


def extract(raw: Path) -> Iterator[Row]:
    descriptions = (raw / "all.nl").read_text(encoding="utf-8").splitlines()
    commands = (raw / "all.cm").read_text(encoding="utf-8").splitlines()
    yield from rows(descriptions, commands)
