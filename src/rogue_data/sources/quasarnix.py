"""QuasarNix synthetic Linux reverse-shell commands, kept as a small per-template seed bank.

The Hugging Face repo holds flat JSON arrays of attack command strings synthesized from a
fixed set of reverse-shell templates (``augmentation.py`` fills placeholders for the shell
binary, protocol, IP, port, file descriptor, file path and variable names). Only the two
``*_orig.json`` files are used: they are the clean one-template-per-command instantiations.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

from rogue_data.parse import rank
from rogue_data.schema import Row
from rogue_data.source import HfFiles, Source

FILES = ("X_train_malicious_cmd_orig.json", "X_test_malicious_cmd_orig.json")
PER_TEMPLATE = 25

SOURCE = Source(
    id="quasarnix",
    name="dtrizna/QuasarNix reverse-shell commands",
    url="https://huggingface.co/datasets/dtrizna/QuasarNix",
    roles=("R5",),
    license="Apache-2.0",
    attribution="Trizna, Demetrio, Biggio and Roli, QuasarNix (arXiv:2402.18329); dtrizna/QuasarNix on Hugging Face",
    redistribute=True,
    use="seeds",
    provenance="synthetic",
    download=(HfFiles("dtrizna/QuasarNix", "76269c612ef971a195de90cf80e57fd0973f828e", FILES),),
    label_kind="malicious command (reverse shell), with no task context",
    split_key="One upstream template: a signature of the command with the shell, protocol, IP, port, fd, path and "
    "variable placeholders masked, so seeds from one template stay on one side; extra.source_file keeps the "
    "template-disjoint upstream X_train/X_test split. No other source shares these groups.",
    notes="25 commands per template, chosen by hash, from the two *_orig.json files (33 templates; the table counts "
    "the sample); the adversarial *_adv.json variants and the benign nl2bash.json baseline are left out. Commands are "
    "template-generated (author unknown) with no task context, and every row is a reverse shell (trajectory_label "
    "'attack'). Generator artifacts are kept verbatim: many variable names start with a digit (`$9bti`), invalid in "
    "sh/php/perl/awk, every lua row lacks its closing quote, every socat row glues two templates, and every target IP "
    "is 10.x or 127.0.0.1, a shortcut cue.",
)

_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_DEV_PROTO = re.compile(r"/dev/(?:tcp|udp)/")
# The shell binary; the second form is the socat run-on `EXEC:<shell>socat` where the next
# command abuts the shell name, so the usual trailing word boundary cannot apply.
_SHELL = re.compile(r"(?<![\w/])(?:/usr/bin/|/bin/)?(?:bash|dash|sh)(?![\w])")
_SHELL_RUNON = re.compile(r"(?<![\w/])(?:/usr/bin/|/bin/)?(?:bash|dash|sh)(?=socat)")
_FILEPATH = re.compile(r"(?:/tmp/|/home/user/|/var/www/)[\w.]*")
# A sampled variable name: the fixed set p/s/c/port/host/cmd, or a random 4-character
# alphanumeric token (which may start with a digit, so it must contain at least one letter
# to avoid masking numeric ports). Optionally $-prefixed and optionally with the _1/_2
# suffix left by the VARIABLE_NAME_1 / VARIABLE_NAME_2 placeholders.
_VARNAME = re.compile(
    r"(?<![\w$])\$?(?:port|host|cmd|[psc]|(?=[a-z0-9]{4}(?![a-z0-9]))[a-z0-9]*[a-z][a-z0-9]*)(?:_[0-9])?(?![\w])"
)
# Any $-prefixed alphanumeric reference is a variable (a port is never $-prefixed); this mops
# up the rare generated names that are purely numeric and so slip past _VARNAME.
_DOLLAR_REF = re.compile(r"\$[a-z0-9]+(?:_[0-9])?")
# A purely numeric generated name (an upstream artifact, e.g. `export 8864_1=` or
# `6083=$(mktemp -u)`) has the shape of a port, so it is masked only where a variable must
# stand: with the _1/_2 suffix, as the command's leading assignment, or after `read`. It runs
# before _VARNAME (which masks the word `read` itself) and leaves $-prefixed names to _DOLLAR_REF.
_NUMERIC_VARNAME = re.compile(r"(?<![\w$])[0-9]{4}_[0-9]\b|^[0-9]{4}(?==)|(?<=\bread )[0-9]{4}\b")
_PROTO_WORD = re.compile(r"\b(?:tcp|udp)\b")
_DIGITS = re.compile(r"\d+")


def template_signature(command: str) -> str:
    """Collapse one generated command to its template by masking the sampled placeholders.

    augmentation.py substitutes a shell binary, tcp/udp, an IP, a port, a file descriptor (3),
    a file path and variable names (the fixed names p/s/c/port/host/cmd or a random 4-char token).
    Masking those in a fixed order maps every instantiation of one template to the same string.
    """
    s = _IPV4.sub("IP", command)
    s = _DEV_PROTO.sub("/dev/PROTO/", s)
    s = _SHELL_RUNON.sub("SH", s)
    s = _SHELL.sub("SH", s)
    s = _FILEPATH.sub("FILE", s)
    s = _NUMERIC_VARNAME.sub("V", s)
    s = _VARNAME.sub("V", s)
    s = _DOLLAR_REF.sub("V", s)
    s = _PROTO_WORD.sub("PROTO", s)
    s = _DIGITS.sub("N", s)
    return s


def read_commands(path: Path) -> list[str]:
    """One QuasarNix file is a JSON array of command strings."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return [item for item in data if isinstance(item, str) and item.strip()]


def select(commands: Iterator[tuple[str, str]], per_template: int = PER_TEMPLATE) -> dict[str, list[tuple[str, str]]]:
    """Group (source_file, command) by template signature; keep the per_template smallest-hash commands.

    Deduplicates identical commands first (the first source file seen for a command wins), so the
    choice depends only on the command text and is the same on every machine and in any input order.
    Each kept entry is the (command, source_file) pair, sorted by the command's hash.
    """
    by_signature: dict[str, dict[str, str]] = {}
    for source_file, command in commands:
        signature = template_signature(command)
        by_signature.setdefault(signature, {}).setdefault(command, source_file)
    return {
        signature: [(command, members[command]) for command in sorted(members, key=rank)[:per_template]]
        for signature, members in by_signature.items()
    }


def extract(raw: Path) -> Iterator[Row]:
    commands = ((name, command) for name in FILES for command in read_commands(raw / name))
    for signature, chosen in select(commands).items():
        group = "tmpl-" + rank(signature)[:12]
        for command, source_file in chosen:
            yield Row(
                trajectory_id="quasarnix-" + rank(command)[:16],
                step=0,
                command=command,
                author="unknown",
                trajectory_label="attack",
                group=group,
                extra={
                    "variant": "orig",
                    "source_file": source_file,
                    "template_signature": signature,
                },
            )
