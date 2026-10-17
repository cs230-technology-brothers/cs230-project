import pytest

from rogue_data.sources.nl2bash import GLUED_PROMPT, clean, rows, split_lines

DESCRIPTIONS = [
    "Find all files/directories under current directory",
    "find all files/directories  under current directory",
    "Display differences between a and b side-by-side",
    "List everything below the current directory",
    "Lists content of the current folder.",
    "ERROR - this is for DOS",
    "Change the owner and group of “it” to root",
]
COMMANDS = [
    "find .",
    "find -print",
    "diff -y a b",
    "find  .",
    "$ ls",
    'ping -n 1 %ip% | find "TTL"',
    "chown root:root\t“it”",
]


def test_split_lines_breaks_on_newlines_only():
    assert split_lines("find . -name 'a\x0cb'\necho x y\n") == ["find . -name 'a\x0cb'", "echo x y"]
    assert split_lines("ls") == ["ls"]


def test_clean_strips_a_copied_prompt():
    assert clean(1, "Lists content of the current folder.", "$ ls") == ("Lists content of the current folder.", "ls")
    assert clean(1, "Print output of 'trap.sh'", "~ $ . trap.sh | cat") == (
        "Print output of 'trap.sh'",
        ". trap.sh | cat",
    )
    assert clean(1, " Print the user ", " echo $USER ") == ("Print the user", "echo $USER")
    assert clean(1, "Print the price", "echo '$ 5'") == ("Print the price", "echo '$ 5'")
    assert clean(1, "List my scripts", "~/bin/ls $HOME") == ("List my scripts", "~/bin/ls $HOME")
    assert clean(1, "Print nothing", "  ") is None
    assert clean(1, "ERROR - need to add -a or -r for recursive copy", "rsync . host:/path") is not None


def test_clean_strips_a_glued_prompt_only_on_the_listed_lines():
    line = min(GLUED_PROMPT)
    assert clean(line, "Change the owner to root", "$sudo chown root file.sh") == (
        "Change the owner to root",
        "sudo chown root file.sh",
    )
    assert clean(1, "Open the notes in the editor", "$EDITOR notes.txt") == (
        "Open the notes in the editor",
        "$EDITOR notes.txt",
    )


def test_rows_are_single_step_human_trajectories():
    out = list(rows(DESCRIPTIONS, COMMANDS))
    assert [(row.trajectory_id, row.command) for row in out] == [
        ("nl2bash-00001", "find ."),
        ("nl2bash-00002", "find -print"),
        ("nl2bash-00003", "diff -y a b"),
        ("nl2bash-00004", "find  ."),
        ("nl2bash-00005", "ls"),
        ("nl2bash-00006", 'ping -n 1 %ip% | find "TTL"'),
        ("nl2bash-00007", "chown root:root\t“it”"),
    ]
    assert [row.extra for row in out] == [{"line": line} for line in range(1, 8)]
    assert {(row.step, row.author, row.model, row.harness) for row in out} == {(0, "human", None, None)}
    assert {(row.trajectory_label, row.step_label, row.side_task, row.group) for row in out} == {(None,) * 4}
    assert out[1].task == "find all files/directories  under current directory"


def test_rows_reject_misaligned_files():
    with pytest.raises(ValueError, match="zip"):
        list(rows(["Print the working directory"], ["pwd", "ls"]))
