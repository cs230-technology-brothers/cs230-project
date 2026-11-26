"""Unwrap agent-harness wrappers from `shell_c` text before scoring (architecture.md section 5, ADR 0006).

A table `<tag>.json` in this directory holds the rules for one model release. Each rule is a regular expression that
must match the whole string (`re.fullmatch`, compiled with DOTALL) with exactly one group, the inner command, and a
decoder for that group. The first matching rule wins:

- it matches and decodes to a non-blank command: `(rule_id, inner, "unwrapped")`, score `inner`;
- it matches but the group does not decode or is blank: `(rule_id, None, "unwrap_failed")`, score nothing;
- no rule matches and the text holds one of the table's `markers` (plain substrings from the harness wrappers, so
  a wrapper that drifted or was altered by scrubbing is not scored with its giveaways): `(None, None,
  "unwrap_unmatched_marker")`, score nothing;
- no rule matches and no marker appears: `(None, text, "unmatched")`, score the text as is.

Only `shell_c` events are unwrapped, never `typed_line`. `unwrap_version` hashes the canonical JSON of the table.
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

TABLES = Path(__file__).parent
UNWRAPPED, UNMATCHED, FAILED, MARKED = "unwrapped", "unmatched", "unwrap_failed", "unwrap_unmatched_marker"
_BARE = re.compile(r"[A-Za-z0-9_@%+=:,./-]")
_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RULE_ID = re.compile(r"[a-z0-9][a-z0-9-]*")
_RULE_KEYS = {"id", "harness", "pattern", "decode", "note"}


def decode_sh_single_quoted(word: str) -> str | None:
    """The value of a shell word made only of single-quoted strings, backslash-escaped characters and plain safe
    characters (so `'it'\\''s'` is `it's`); None if it has anything else: whitespace or an operator outside quotes,
    a double quote, an expansion, an unterminated quote or a trailing backslash."""
    out, i = [], 0
    while i < len(word):
        char = word[i]
        if char == "'":
            end = word.find("'", i + 1)
            if end < 0:
                return None
            out.append(word[i + 1 : end])
            i = end + 1
        elif char == "\\":
            if i + 1 >= len(word) or word[i + 1] == "\n":
                return None
            out.append(word[i + 1])
            i += 2
        elif _BARE.fullmatch(char):
            out.append(char)
            i += 1
        else:
            return None
    return "".join(out)


DECODERS: dict[str, Callable[[str], str | None]] = {
    "sh_single_quoted": decode_sh_single_quoted,
    "verbatim": lambda group: group,
}


@dataclass(frozen=True)
class Rule:
    id: str
    pattern: re.Pattern[str]
    decode: str


@dataclass(frozen=True)
class UnwrapTable:
    tag: str
    version: str
    rules: tuple[Rule, ...]
    markers: tuple[str, ...] = ()

    def unwrap(self, text: str) -> tuple[str | None, str | None, str]:
        """(rule id or None, the text to score or None, status), as in the module docstring."""
        for rule in self.rules:
            match = rule.pattern.fullmatch(text)
            if match:
                inner = DECODERS[rule.decode](match[1])
                if inner is None or not inner.strip():
                    return rule.id, None, FAILED
                return rule.id, inner, UNWRAPPED
        if any(marker in text for marker in self.markers):
            return None, None, MARKED
        return None, text, UNMATCHED


def version_of(data: dict) -> str:
    """`unwrap-` + the first 12 hex digits of the SHA256 of the table's canonical JSON."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "unwrap-" + hashlib.sha256(canonical.encode()).hexdigest()[:12]


def parse_table(data: dict) -> UnwrapTable:
    """Validate a table's JSON (ValueError) and compile its rules."""
    if not {"tag", "rules"} <= set(data) <= {"tag", "rules", "markers"} or not isinstance(data["rules"], list):
        raise ValueError("an unwrap table has the keys `tag`, `rules` (a list) and optionally `markers`")
    markers = data.get("markers", [])
    if not isinstance(markers, list) or not all(isinstance(m, str) and m for m in markers):
        raise ValueError("unwrap markers are a list of non-empty strings")
    rules = []
    for rule in data["rules"]:
        if not isinstance(rule, dict) or not {"id", "pattern", "decode"} <= set(rule) <= _RULE_KEYS:
            raise ValueError(f"an unwrap rule has the keys id, pattern, decode and optionally harness, note: {rule}")
        if not _RULE_ID.fullmatch(rule["id"]) or rule["id"] in {r.id for r in rules}:
            raise ValueError(f"unwrap rule ids must be unique and lowercase: {rule['id']!r}")
        if rule["decode"] not in DECODERS:
            raise ValueError(f"unwrap rule {rule['id']}: unknown decode {rule['decode']!r} ({', '.join(DECODERS)})")
        pattern = re.compile(rule["pattern"], re.DOTALL)
        if pattern.groups != 1:
            raise ValueError(f"unwrap rule {rule['id']}: the pattern needs exactly one group, the inner command")
        rules.append(Rule(rule["id"], pattern, rule["decode"]))
    return UnwrapTable(data["tag"], version_of(data), tuple(rules), tuple(markers))


def load_table(tag: str, directory: Path = TABLES) -> UnwrapTable:
    """The unwrap table of release `tag`; FileNotFoundError if it has none (the worker then exits 78)."""
    if not _TAG.fullmatch(tag):
        raise ValueError(f"not a release tag: {tag!r}")
    data = json.loads((Path(directory) / f"{tag}.json").read_text())
    table = parse_table(data)
    if table.tag != tag:
        raise ValueError(f"the unwrap table for {tag} says it is for {table.tag}")
    return table
