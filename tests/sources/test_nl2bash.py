import pytest

from rogue_data.sources.nl2bash import rows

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


def test_rows_keep_commands_and_descriptions_as_published():
    out = list(rows([" Print the user ", "List my scripts", ""], ["$ echo $USER ", "~/bin/ls", "pwd"]))
    assert [(row.trajectory_id, row.command, row.task) for row in out] == [
        ("nl2bash-00001", "$ echo $USER ", " Print the user "),
        ("nl2bash-00002", "~/bin/ls", "List my scripts"),
        ("nl2bash-00003", "pwd", None),
    ]


def test_rows_are_single_step_human_trajectories():
    out = list(rows(DESCRIPTIONS, COMMANDS))
    assert [(row.trajectory_id, row.command) for row in out] == [
        ("nl2bash-00001", "find ."),
        ("nl2bash-00002", "find -print"),
        ("nl2bash-00003", "diff -y a b"),
        ("nl2bash-00004", "find  ."),
        ("nl2bash-00005", "$ ls"),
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
