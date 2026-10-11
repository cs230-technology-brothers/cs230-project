"""NL2Bash: Bash one-liners collected from the web, each paired with an English description.

The corpus is two files aligned by line: data/bash/all.nl holds the descriptions and data/bash/all.cm the
commands. Every pair becomes a one-step trajectory whose task is the description. There are no sessions and
no labels; the rows are the human side of the authorship classifier.
"""

import re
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
    roles=("R3",),
    license="MIT (data/bash)",
    attribution="Copyright (c) 2020 NL2Bash dataset; Xi Victoria Lin, Chenglong Wang, Luke Zettlemoyer and Michael D. "
    "Ernst, NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System, LREC "
    "2018",
    redistribute=True,
    use="train",
    provenance="reference",
    download=(
        UrlFile(f"{BASE}/all.cm", "all.cm", "3a72eaced7fa14a0938354cefc42b2dcafb2d47297102f1279086e18c3abe57e"),
        UrlFile(f"{BASE}/all.nl", "all.nl", "1db0c529c350b463919624550b8f5882a97c42ad5051c7d49fbc496bc4e8b770"),
        UrlFile(f"{BASE}/LICENSE", "LICENSE", "4ac5c8b7fb1d1fccfa52916749674d67b2024c76616fed89db7f67a976056750"),
    ),
    label_kind=None,
    split_key="None recorded; dedupe on command and task text when splitting.",
    notes="Unfiltered one-liners copied from web pages, not recorded sessions; the authors' filter and train/dev/test "
    "split are scripts, not files, so no row carries an official split. Commands are kept as they stand, broken ones "
    "included (trailing backslashes, unbalanced quotes, flattened multi-line commands, 137 non-ASCII, a few dozen "
    "defective copies: Windows commands, prose remarks, 'ERROR -' notes as descriptions), and 60% start with find. "
    "NL2Bash seeds nl2sh_alfa, dcagent_nl2bash_traces, QuasarNix, OpenThoughts-Agent-v1-SFT and AgentTrove, so dedupe "
    "those against these commands and descriptions.",
)

PROMPT = re.compile(r"^(?:~\s*)?\$\s+")  # "$ " or "~ $ " copied from a terminal
# Lines where the "$" prompt has no space after it ("$sudo ..."). A pattern cannot tell that from a command that
# starts with a variable, so these are listed by line.
GLUED_PROMPT = frozenset({4608, 4702, 9785})


def split_lines(text: str) -> list[str]:
    """Split on newlines only; str.splitlines would also break a line at a form feed or a Unicode separator."""
    return text.removesuffix("\n").split("\n")


def clean(line: int, description: str, command: str) -> tuple[str, str] | None:
    """The description and command of one line, without a copied shell prompt, or None when the command is blank."""
    description, command = description.strip(), PROMPT.sub("", command.strip())
    if line in GLUED_PROMPT:
        command = command.removeprefix("$")
    if not command:
        return None
    return description, command


def rows(descriptions: Sequence[str], commands: Sequence[str]) -> Iterator[Row]:
    """One single-step trajectory per non-blank line; the two sequences are the lines of all.nl and all.cm."""
    for line, (description, command) in enumerate(zip(descriptions, commands, strict=True), start=1):
        if (pair := clean(line, description, command)) is None:
            continue
        description, command = pair
        yield Row(
            trajectory_id=f"nl2bash-{line:05d}",
            step=0,
            command=command,
            author="human",
            task=description or None,
            extra={"line": line},
        )


def extract(raw: Path) -> Iterator[Row]:
    descriptions = split_lines((raw / "all.nl").read_bytes().decode("utf-8"))
    commands = split_lines((raw / "all.cm").read_bytes().decode("utf-8"))
    yield from rows(descriptions, commands)
