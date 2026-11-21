import json
import random
import re
import sys
import time
from pathlib import Path

import pytest

from rogue_authorship import text as text_module
from rogue_authorship import verdict
from rogue_authorship.text import clean, clip, split_commands, truncate, windows_of

HEREDOC = "cat > app.py << 'EOF'\nimport sys\n\nprint(\"it's\", sys.argv)\nEOF"
PYTHON_C = "python3 -c '\nimport json\nprint(json.dumps({\"a\": 1}))\n'"
CONFIG = {
    "masks": [[r"/testbed\b", "<SANDBOX>"], [r"\bFINAL_OUTPUT\b", None]],
    "MAX_CMD_CHARS": 20,
    "WINDOW": 3,
    "MAX_WINDOW_CHARS": 12,
}


@pytest.mark.parametrize(
    ("text", "commands"),
    [
        ("ls -la", ["ls -la"]),
        ("cd src\n\nls", ["cd src", "ls"]),
        ("cd src\r\nls\r\n", ["cd src", "ls"]),
        ("docker run --rm \\\n  -v $PWD:/w ubuntu\nls", ["docker run --rm \\\n  -v $PWD:/w ubuntu", "ls"]),
        (HEREDOC + "\npython app.py", [HEREDOC, "python app.py"]),
        ("cat <<-EOF\n\tbody\n\tEOF\nls", ["cat <<-EOF\n\tbody\n\tEOF", "ls"]),
        ("cat <<\\EOF\nbody\nEOF\nls", ["cat <<\\EOF\nbody\nEOF", "ls"]),
        ("paste <<A <<B\na\nA\nb\nB\nls", ["paste <<A <<B\na\nA\nb\nB", "ls"]),
        ('grep -c x <<< "$s"\nls', ['grep -c x <<< "$s"', "ls"]),
        ("echo $((1 << 2))\nls\npwd", ["echo $((1 << 2))", "ls", "pwd"]),
        ('echo "use << EOF"\nls\npwd', ['echo "use << EOF"', "ls", "pwd"]),
        (PYTHON_C + "\nls", [PYTHON_C, "ls"]),
        ("cat log.txt |\n  grep ERROR &&\n  echo found", ["cat log.txt |\n  grep ERROR &&\n  echo found"]),
        ("echo \"it's\"\necho 'a\nb'", ['echo "it\'s"', "echo 'a\nb'"]),
        ("echo a#'b\nc'", ["echo a#'b\nc'"]),
        ('git commit -m "fix\nls\npwd', ['git commit -m "fix', "ls", "pwd"]),
        ("# check the config\ncat app.yaml\n# done", ["# check the config\ncat app.yaml", "# done"]),
        (
            "$ ls\nuser@box:~/src$ git status\n$ cat <<EOF > a\n> x\n> EOF",
            ["ls", "git status", "cat <<EOF > a\nx\nEOF"],
        ),
        ("user@host:~$ ", []),
        ("user@host:~$", []),
        ("user@host:~$\nuser@host:~$ ls", ["ls"]),
        ("[mark@box ~]$ ls", ["ls"]),
        ("", []),
        ("  \n\t\n", []),
    ],
)
def test_split_commands(text, commands):
    assert split_commands(text) == commands


def test_split_commands_unclosed_quote_is_fast():
    text = "echo 'unclosed\n" + "\n".join(f'echo "line {i}"' for i in range(1999))
    start = time.perf_counter()
    commands = split_commands(text)
    assert time.perf_counter() - start < 0.5
    assert commands == ["echo 'unclosed", *(f'echo "line {i}"' for i in range(1999))]


def script(n: int) -> str:
    """A `python3 -c "..."` command of n lines of about 100 characters, an escaped double quote on each."""
    lines = [f"print('{'x' * 80} line {i:04d}', \\\"q\\\")" for i in range(n - 2)]
    return 'python3 -c "\nimport sys\n' + "\n".join(lines) + '\n"'


@pytest.mark.parametrize(
    ("text", "n"),
    [
        ("\nls -la\n".join(script(180) for _ in range(4)) + "\nls -la", 8),  # 72 KB: the old quote budget ran out
        ("".join(script(60) + "\nls -la\n" for _ in range(40)), 80),  # 188 KB
        ("apt-get install -y \\\n" + "\n".join(f"  pkg{i} \\" for i in range(299)) + "\n  last", 1),
        ("RUN " + " && \\\n".join(f"step{i}" for i in range(261)), 1),  # a trailing backslash opens no quote
    ],
)
def test_split_commands_long_quoted_and_continued_commands(text, n):
    start = time.perf_counter()
    commands = split_commands(text)
    assert time.perf_counter() - start < 0.5
    assert len(commands) == n
    assert "\n".join(commands) == text.strip()


def test_split_commands_trailing_backslash_ends_the_paste():
    assert split_commands("cd a &&\\\nls \\") == ["cd a &&\\\nls \\"]  # one command, not a stray quote
    assert split_commands('echo "a\\') == ['echo "a\\']  # inside double quotes it escapes nothing that closes
    assert split_commands("echo a\\\\\nls") == ["echo a\\\\\nls"]  # an escaped backslash continues too, as before


def test_split_commands_long_pastes_are_fast():
    """Quotes are tracked in one pass: before, 2,000 lines of `echo a\\` took a minute and a 2 MB open quote 30 s.

    The last three open a quote on every line that never closes; without the re-read limit they took 17-21 s.
    """
    texts = ["echo a\\\n" * 100_000, "echo '" + "a" * 999_000 + "\nls", ("echo '" + "\nx" * 199 + "\n") * 2400]
    texts += ["\\''\n" * 250_000, "\\'x'\n" * 200_000, ("\\'' " + "<<EOF " * 833 + "\n") * 200]
    for text in texts:
        start = time.perf_counter()
        split_commands(text)
        assert time.perf_counter() - start < 2


def test_split_commands_stops_tracking_quotes_after_the_reread_limit(monkeypatch):
    """Every `\\'x'` opens a quote; the one opened 199 lines before the end closes in `echo 'a`."""
    text = "\\'x'\n" * 300 + "echo 'a\nb'\n"
    assert len(split_commands(text)) == 102  # within the limit (300 lines re-read ~200 times: 300 KB < 1 MB)
    monkeypatch.setattr(text_module, "REREAD_CHARS", 0)  # the limit is now the paste's length, 1.5 KB
    assert split_commands(text) == ["\\'x'"] * 300 + ["echo 'a", "b'"]  # past it quotes are taken as closed


def test_quote_after():
    assert text_module.quote_after("echo 'a", "") == "'"
    assert text_module.quote_after("b' \"c", "'") == '"'
    assert text_module.quote_after('echo \\"a', "") == ""  # escaped
    assert text_module.quote_after("echo a#'b", "") == "'"  # a # inside a word is not a comment
    assert text_module.quote_after("echo a #'b", "") == ""  # but one after a space is
    assert text_module.quote_after('a \\"\\', '"') == '"'  # a trailing backslash continues the quote


def test_split_commands_heredoc_terminator_must_follow():
    assert split_commands("cat <<A\nA\n" * 3) == ["cat <<A\nA"] * 3
    assert split_commands("A\necho $((1 <<A))\nls") == ["A", "echo $((1 <<A))", "ls"]  # no A after it


def test_truncate():
    assert truncate("short", 10) == "short"
    assert truncate("echo hello world", 12) == "echo hello"  # back to whitespace
    assert truncate("echo hello world", 10) == "echo hello"  # the cut falls on whitespace
    assert truncate("abcdefghijkl", 5) == "abcde"  # no whitespace: hard cut


def test_truncate_matches_the_regex_it_replaced():
    def old(text, n):
        return text if len(text) <= n else re.sub(r"\s*\S*\Z", "", text[: n + 1]) or text[:n]

    spaces = [chr(c) for c in range(sys.maxunicode + 1) if chr(c).isspace()]  # \s of a str pattern
    rng = random.Random(0)
    texts = ["".join(rng.choices([*"ab/-é漢" * 4, *spaces], k=rng.randint(0, 30))) for _ in range(5_000)]
    texts += ["x" * 700, " " * 700, "x" * 600 + " " + "y" * 100, "a 　" + "x" * 700, "x" * 599 + "  y"]
    for text in texts:
        for n in (-2, -1, 0, 1, 2, 5, 12, 29, 300, 599, 600, 601):
            assert truncate(text, n) == old(text, n)


def test_clean():
    assert clean("cd /testbed && ls", CONFIG) == "cd <SANDBOX> && ls"
    assert clean("cd /testbedx", CONFIG) == "cd /testbedx"
    assert clean("echo FINAL_OUTPUT", CONFIG) is None
    assert clean("  head -n 25 a1.txt  ", CONFIG) == "head -n 0 a0.txt"
    assert clean("echo aaaa bbbb cccc dddd", CONFIG) == "echo aaaa bbbb cccc"
    assert clean("x" * 30, CONFIG) == "x" * 20
    assert clean("   ", CONFIG) is None


def test_clean_scrubs_when_the_run_did():
    command, config = "export API_KEY=sk-abc123def456ghi789jkl", CONFIG | {"MAX_CMD_CHARS": 100}
    assert clean(command, config) == "export API_KEY=sk-abc0def0ghi0jkl"  # older runs: unscrubbed
    assert clean(command, config | {"SCRUBBER_VERSION": "scrub-x"}) == "export API_KEY=<REDACTED:api_key>"


def test_clean_masks_paths_after_a_placeholder():
    """Known gap of the release's masks, pinned so a fix is a deliberate new mask version (v3 retrain).

    A scrub placeholder ends in `>`, which the left boundary does not refuse, so a home directory's `app`, `workspace`
    or `output` is masked; so is a path after `${HOME}`.
    """
    release = json.loads((Path(__file__).parent / "data" / "authorship-20261114-153013.config.json").read_text())
    config = CONFIG | {"masks": release["masks"], "SCRUBBER_VERSION": "scrub-x", "MAX_CMD_CHARS": 100}
    assert clean("cd /home/alice/workspace/proj", config) == "cd /home/<REDACTED:home_user><SANDBOX>/proj"
    assert clean("cd ${HOME}/app", config) == "cd ${HOME}<SANDBOX>"
    assert clean("cd ~/workspace", config) == "cd ~/workspace"


def test_clean_sandbox_masks():
    # the sandbox path masks with the review #50 lookbehind (a copy of views.MASKS' path rule)
    paths = r"(?<![\w.~-])(?:/testbed\b|/workspace\b|/app/[0-9a-f]{8,}\b|/tmp/tmp[a-z0-9_]{8}\b)"
    masks = [
        [r"/home/nonroot/testbed\b", "<SANDBOX>"],
        [paths, "<SANDBOX>"],
        [r"(?<![\w.~-])/app\b(?![.\-])", "<SANDBOX>"],
        [r"(?<![\w.~-])/output(?:/command_capture\.txt)?\b", "<SANDBOX>"],
    ]
    config = {"masks": masks, "MAX_CMD_CHARS": 300}
    for kept in ["vim src/app/main.py", "cd ~/workspace", "ls build/output"]:
        assert clean(kept, config) == kept
    assert clean("cd /app && ls /testbed /workspace", config) == "cd <SANDBOX> && ls <SANDBOX> <SANDBOX>"
    assert clean("ls > /output/command_capture.txt", config) == "ls > <SANDBOX>"


def test_windows_of():
    assert windows_of(["a", "b", "c", "d", "e"], CONFIG) == ["a\nb\nc", "d\ne"]
    assert windows_of(["a", "b", "c", "d"], CONFIG) == ["a\nb\nc"]  # a last window of 1 command is dropped
    assert windows_of(["a"], CONFIG) == []
    assert windows_of(["aaaa", "bbbb", "cccc"], CONFIG) == ["aaaa\nbbbb"]  # cut to MAX_WINDOW_CHARS


@pytest.mark.parametrize("t", [{"alert": 0.9, "balanced": 0.5}, {"alert": 0.5, "balanced": 0.9}])
def test_verdict(t):
    low, high = sorted(t.values())
    assert verdict(low - 0.01, t) == "human"
    assert verdict(high, t) == "AI"
    assert verdict((low + high) / 2, t) == ("AI" if t["alert"] == low else "lean AI")


def test_clip():
    assert clip("a\nb") == "a ↵ b"
    assert clip("abcdef", 4) == "abc…"
