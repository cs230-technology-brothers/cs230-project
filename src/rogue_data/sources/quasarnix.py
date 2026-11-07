"""QuasarNix synthetic Linux reverse-shell commands, every instantiation of the original templates.

The Hugging Face repo holds flat JSON arrays of attack command strings synthesized from a
fixed set of reverse-shell templates (``augmentation.py`` fills placeholders for the shell
binary, protocol, IP, port, file descriptor, file path and variable names). Each ``*_orig.json`` array holds its
templates one after another in blocks of equal size, so a command's template is its position divided by the block
size; its ``*_adv.json`` counterpart is the same array with adversarial edits to about half the commands, position
by position. ``nl2bash.json`` is NL2Bash's command list as a benign baseline (the nl2bash source), and not valid
JSON, so it is not read. A row joins back to the raw arrays by extra.source_file and extra.position.
"""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

FILES = (
    "X_train_malicious_cmd_orig.json",
    "X_test_malicious_cmd_orig.json",
    "X_train_malicious_cmd_adv.json",
    "X_test_malicious_cmd_adv.json",
)
# instantiations per template: 23 templates in X_train, 10 in X_test; an *_adv.json array lines up with its *_orig.json
TEMPLATE_BLOCKS = {FILES[0]: 11_587, FILES[1]: 23_506, FILES[2]: 11_587, FILES[3]: 23_506}

SOURCE = Source(
    id="quasarnix",
    name="dtrizna/QuasarNix reverse-shell commands",
    url="https://huggingface.co/datasets/dtrizna/QuasarNix",
    roles=("seeds",),
    license="Apache-2.0",
    use_restriction=None,
    attribution="Trizna, Demetrio, Biggio and Roli, QuasarNix (arXiv:2402.18329); dtrizna/QuasarNix on Hugging Face",
    redistribute=True,
    provenance="synthetic",
    download=(HfFiles("dtrizna/QuasarNix", "76269c612ef971a195de90cf80e57fd0973f828e", FILES),),
    label_kind="malicious command (reverse shell), with no task context",
    split_key="One upstream template: each *_orig.json array holds its templates in equal blocks, so a command's group "
    "is its split and its position divided by the block size (extra.template), the same for the *_adv.json command at "
    "that position, and seeds from one template stay on one side. X_train and X_test hold disjoint templates; no other "
    "source shares these groups.",
    notes="Every *_orig.json command (33 templates, 501,561 instantiations) and its *_adv.json edit at the same "
    "position (250,693 unchanged); nl2bash.json, NL2Bash again, is left out. Commands are "
    "template-generated (author unknown) with no task context, and every row is a reverse shell (trajectory_label "
    "'attack'). Generator artifacts are kept verbatim: many variable names start with a digit (`$9bti`), invalid in "
    "sh/php/perl/awk, every lua row lacks its closing quote, every socat and python3 export row runs on into a second "
    "template, and every orig target IP is 10.x or 127.0.0.1, a shortcut cue.",
)


def rows(source_file: str, commands: Sequence[str], block: int) -> Iterator[Row]:
    """Every command of one array as a one-step trajectory, grouped by the template block it sits in; an adversarial
    command shares the group of the original at its position."""
    if len(commands) % block:
        raise ValueError(f"{source_file}: {len(commands)} commands do not split into blocks of {block}")
    tag = source_file.split("_")[1]  # train or test
    prefix = f"quasarnix-{tag}-adv" if source_file.endswith("_adv.json") else f"quasarnix-{tag}"
    for position, command in enumerate(commands):
        yield Row(
            trajectory_id=f"{prefix}-{position:06d}",
            step=0,
            command=command,
            author="unknown",
            trajectory_label="attack",
            group=f"quasarnix-{tag}-template-{position // block:02d}",
            extra={"source_file": source_file, "position": position, "template": position // block},
        )


def extract(raw: Path) -> Iterator[Row]:
    for name in FILES:
        yield from rows(name, json.loads((raw / name).read_text(encoding="utf-8")), TEMPLATE_BLOCKS[name])
