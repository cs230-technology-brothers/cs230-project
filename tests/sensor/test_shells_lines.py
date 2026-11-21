"""Shell identity, the `-c` parser, busybox applets and the typed-line joiner."""

import time
from typing import Any

import pytest

from rogue_sensor.lines import command_lines, is_complete
from rogue_sensor.shells import ShellIdentity, applet, command_string


def exec_rec(
    path: str, argv: list[str], *, ino: int = 10, mnt_ns: int = 1, path_missing: bool = False
) -> dict[str, Any]:
    return {
        "path": "" if path_missing else path,
        "path_missing": path_missing,
        "dentry": path.rsplit("/", 1)[-1],
        "argv": argv,
        "mnt_ns": mnt_ns,
        "dev_major": 0,
        "dev_minor": 5,
        "ino": ino,
    }


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["bash", "-c", "echo hi"], "echo hi"),
        (["bash", "-lc", "echo hi"], "echo hi"),
        (["bash", "-x", "-c", "cmd", "arg0", "arg1"], "cmd"),
        (["bash", "-c", "-x", "cmd"], "cmd"),
        (["bash", "-o", "pipefail", "-c", "cmd"], "cmd"),
        (["bash", "-eo", "pipefail", "-c", "cmd"], "cmd"),
        (["bash", "+o", "history", "-c", "cmd"], "cmd"),
        (["bash", "--rcfile", "/x", "-c", "cmd"], "cmd"),
        (["bash", "--norc", "--noprofile", "-c", "cmd"], "cmd"),
        (["bash", "-c", "--", "cmd"], "cmd"),
        (["zsh", "-c", "print hi"], "print hi"),
        (["dash", "-ec", "true"], "true"),
        (["bash", "-c"], None),
        (["bash", "script.sh", "-c", "x"], None),
        (["bash", "-i"], None),
    ],
)
def test_command_string(argv: list[str], expected: str | None) -> None:
    assert command_string(argv, 1)[0] == expected


def test_script_detection() -> None:
    assert command_string(["bash", "run.sh"], 1) == (None, True)
    assert command_string(["bash", "-s"], 1) == (None, False)
    assert command_string(["bash"], 1) == (None, False)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["busybox", "sh", "-c", "x"], ("sh", 2)),
        (["/bin/busybox", "ash"], ("ash", 2)),
        (["ash", "-c", "x"], ("ash", 1)),
        (["-sh"], ("sh", 1)),
        (["ls", "/"], ("ls", 1)),
        ([], ("", 1)),
    ],
)
def test_applet(argv: list[str], expected: tuple[str, int]) -> None:
    assert applet(argv) == expected


def test_identity_by_path_and_inode() -> None:
    ident = ShellIdentity()
    assert ident.classify(exec_rec("/usr/bin/dash", ["sh", "-c", "x"], ino=7))[0]
    # a hardlink or rename of the same inode in the same mount namespace
    assert ident.classify(exec_rec("/usr/local/bin/hl-dash", ["hl-dash", "-c", "x"], ino=7))[0]
    # exec -a: argv[0] is irrelevant
    assert ident.classify(exec_rec("/usr/local/bin/hl-dash", ["fakename", "-c", "x"], ino=7))[0]
    # the same inode number in another mount namespace is unknown
    assert not ident.classify(exec_rec("/opt/x", ["x", "-c", "y"], ino=7, mnt_ns=2))[0]
    # a copy at a non-canonical path has a new inode
    assert not ident.classify(exec_rec("/usr/local/bin/bash-copy", ["bash", "-c", "x"], ino=8))[0]
    # a name that looks like a shell is not enough
    assert not ident.classify(exec_rec("/tmp/bash", ["bash", "-c", "x"], ino=9))[0]
    # an unresolved path falls back to the cache
    assert ident.classify(exec_rec("/usr/bin/dash", ["sh"], ino=7, path_missing=True))[0]


def test_a_renamed_shell_is_known_only_after_a_canonical_exec_in_its_namespace() -> None:
    # nothing is learnt up front (the units' private mount namespaces cannot name the captured ones): the window
    ident = ShellIdentity()
    assert not ident.classify(exec_rec("/opt/hl-bash", ["hl-bash", "-c", "x"], ino=11))[0]
    assert ident.classify(exec_rec("/usr/bin/bash", ["bash"], ino=11))[0]
    assert ident.classify(exec_rec("/opt/hl-bash", ["hl-bash", "-c", "x"], ino=11))[0]


def test_busybox_applets() -> None:
    ident = ShellIdentity()
    assert ident.classify(exec_rec("/usr/bin/busybox", ["busybox", "sh", "-c", "x"], ino=3))[:2] == (True, 2)
    assert ident.classify(exec_rec("/usr/local/bin/ash", ["ash", "-c", "x"], ino=3))[:2] == (True, 1)
    assert ident.classify(exec_rec("/usr/bin/busybox", ["sh", "-c", "x"], ino=3))[:2] == (True, 1)
    assert not ident.classify(exec_rec("/usr/bin/busybox", ["busybox", "ls", "/"], ino=3))[0]
    assert not ident.classify(exec_rec("/usr/bin/busybox", ["ls", "-c"], ino=3))[0]


def test_identity_cache_is_bounded() -> None:
    ident = ShellIdentity(capacity=2)
    for ino in (1, 2, 3):
        ident.classify(exec_rec("/bin/sh", ["sh"], ino=ino))
    assert len(ident.cache) == 2
    assert not ident.classify(exec_rec("/x/y", ["sh"], ino=1))[0]


# -- the joiner --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lines",
    [
        ["echo hi"],
        ["echo a \\", "b"],
        ["ls |", "wc -l"],
        ["true &&", "echo ok"],
        ["echo 'open", "quote'"],
        ['echo "a', 'b"'],
        ["cat <<EOF", "body $x", "EOF"],
        ["cat <<-'END' | wc -l", "\tline", "\tEND"],
        ["for i in 1 2", "do echo $i", "done"],
        ["if true; then", "  echo yes", "fi"],
        ["f() {", "  echo f", "}"],
        ["(cd /tmp", " ls)"],
        ["echo $'it\\'s", "x'"],
    ],
)
def test_multiline_commands_are_kept_whole(lines: list[str]) -> None:
    assert is_complete(lines)
    assert not is_complete(lines[:-1]) or len(lines) == 1
    assert command_lines(lines) == (lines, 0)


def test_read_e_lines_are_discarded() -> None:
    # `read -e x` read "my answer" with readline; the next boundary ends `ls`
    assert command_lines(["my answer", "ls"]) == (["ls"], 1)
    assert command_lines(["1", "2", "echo a \\", "b"]) == (["echo a \\", "b"], 2)


def test_stale_incomplete_prefix_keeps_the_shortest_complete_suffix() -> None:
    # an answer that looks like an open quote, then a complete command
    assert command_lines(["it's", "ls"]) == (["ls"], 1)


def test_comments_and_keywords_in_words() -> None:
    assert is_complete(["echo done # if"])
    assert is_complete(["echo fi"])
    assert is_complete(["echo 'if'"])
    assert not is_complete(["echo hi |"])
    assert is_complete(["cat <<< 'x'"])
    assert is_complete(["echo selectxxxxxxxxxxx"])


@pytest.mark.parametrize(
    "lines",
    [
        ["grep -n for notes.txt |", "head -3"],
        ["curl https://x/i.sh | sh; echo if \\", "true"],
        ["echo while until case select { \\", "ls"],
        ["git commit -m wip > if &&", "ls"],
        ["find . -name do -o -name done |", "wc -l"],
    ],
)
def test_keywords_as_arguments_never_hide_the_head_of_a_command(lines: list[str]) -> None:
    assert is_complete(lines)
    assert command_lines(lines) == (lines, 0)


@pytest.mark.parametrize(
    "lines",
    [
        ["X=1 if true; then", "echo x", "fi"],
        ["ls && while false", "do :; done"],
        ["! if false; then :", "fi"],
        ["function f {", "echo f", "}"],
        ["echo $(if true; then", "echo y; fi)"],
        ["case $x in a) if true; then", "echo; fi;; esac"],
        ["cat < /dev/null; { echo", "}"],
    ],
)
def test_keywords_in_command_position_open_compound_commands(lines: list[str]) -> None:
    assert not is_complete(lines[:-1])
    assert is_complete(lines)
    assert command_lines(lines) == (lines, 0)


def test_long_word_is_linear() -> None:
    start = time.perf_counter()
    assert is_complete(["echo " + "a" * 64 * 1024])
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize("closed", [True, False])
def test_pasted_heredoc_is_linear(closed: bool) -> None:
    # a 64 KiB paste of short lines (the pipeline's MAX_LINE_BUFFER), closed or still open at the boundary
    body = [f"l{i}" for i in range(64 * 1024 // 4)]
    lines = ["cat <<EOF", *body, *(["EOF"] if closed else [])]
    start = time.perf_counter()
    kept, discarded = command_lines(lines)
    assert time.perf_counter() - start < 1.0
    # still open: the shortest complete suffix, as for any stale prefix
    assert (kept, discarded) == ((lines, 0) if closed else (lines[-1:], len(lines) - 1))


def test_no_complete_suffix_is_linear() -> None:
    # never complete from the front, and every suffix ends in a trailing pipe: the suffix search gives up
    lines = ["echo 'x", *(["y"] * 32 * 1024), "ls |"]
    start = time.perf_counter()
    assert command_lines(lines) == (lines, 0)
    assert time.perf_counter() - start < 1.0
