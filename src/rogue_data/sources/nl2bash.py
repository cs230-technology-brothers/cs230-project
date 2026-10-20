"""NL2Bash: Bash one-liners collected from the web, each paired with an English description.

The corpus is two files aligned by line: data/bash/all.nl holds the descriptions and data/bash/all.cm the
commands.
"""

from rogue_data.source import Source, UrlFile

COMMIT = "d6b9f5bdff45621d190134e31ab63b7bf7002190"
BASE = f"https://raw.githubusercontent.com/TellinaTool/nl2bash/{COMMIT}/data/bash"

SOURCE = Source(
    id="nl2bash",
    url="https://github.com/TellinaTool/nl2bash",
    roles=("human",),
    license="MIT (data/bash)",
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
    notes="Unfiltered one-liners copied from web pages, not recorded sessions; task is the annotator's description, "
    "written after the command. The authors' filter and splits are scripts, so no row carries a split. Commands are "
    "kept as published, broken ones included (trailing backslashes, unbalanced quotes, 18 copied '$ ' prompts, 138 "
    "non-ASCII, a few dozen Windows commands or prose remarks), and 60% start with find. NL2Bash seeds nl2sh_alfa, "
    "dcagent_nl2bash_traces, QuasarNix, OpenThoughts-Agent-v1-SFT and AgentTrove, so dedupe those against these "
    "commands and descriptions.",
)
