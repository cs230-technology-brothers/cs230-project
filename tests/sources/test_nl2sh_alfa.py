import pytest

from rogue_data.sources.nl2sh_alfa import clean_command, rows, train_row, verified_rows

TRAIN = [
    {"nl": "List files in the current directory ", "bash": "$ ls -l"},
    {"nl": "Quit the game", "bash": "q"},
    {"nl": "Show logged-in users", "bash": "w"},
    {"nl": "list files in the current directory", "bash": "find . -maxdepth 1"},
    {"nl": "Exit the program", "bash": "<Ctrl> + d"},
    {"nl": "Delete mp3 files", "bash": "`find . -name '*.mp3' | xargs rm -f`"},
    {"nl": "Nothing typed", "bash": "   "},
]
TEST = [
    {"nl": "list files in the current directory", "bash": "ls", "bash2": "ls -l", "difficulty": "0"},
    {"nl": "print the working directory", "bash": "pwd", "bash2": "pwd", "difficulty": "1"},
]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  find . -type f \t", "find . -type f"),
        ("$ ls", "ls"),
        ("~ $ . trap.sh | cat", ". trap.sh | cat"),
        (":~$ shuf -n1 -e *", "shuf -n1 -e *"),
        ("yosemite$ echo -n 401 | md5", "echo -n 401 | md5"),
        ("echo $HOME", "echo $HOME"),
        (":", ":"),
        (":(){ :|:& };:", ":(){ :|:& };:"),
        ("> path/to/file", "> path/to/file"),
        ('`which find` "$@" -print0;', '`which find` "$@" -print0;'),
        ("/bin/ls -l", "/bin/ls -l"),
        ("q", "q"),
        ("<Ctrl> + d", "<Ctrl> + d"),
        (":wq<Enter>", ":wq<Enter>"),
        ("   ", None),
    ],
)
def test_clean_command(raw, expected):
    assert clean_command(raw) == expected


def test_train_row():
    row = train_row(0, TRAIN[0])
    assert row is not None
    assert (row.trajectory_id, row.step, row.command, row.task) == (
        "nl2sh_alfa-train-00000",
        0,
        "ls -l",
        TRAIN[0]["nl"].strip(),
    )
    assert (row.author, row.trajectory_label, row.step_label, row.model, row.group) == (
        "unknown",
        None,
        None,
        None,
        None,
    )
    assert row.extra == {"split": "train", "row": 0}
    assert train_row(6, TRAIN[6]) is None


def test_verified_rows_keep_both_variants_unless_equal():
    out = verified_rows(0, TEST[0])
    assert [(row.trajectory_id, row.command, row.author) for row in out] == [
        ("nl2sh_alfa-test-000-bash", "ls", "human"),
        ("nl2sh_alfa-test-000-bash2", "ls -l", "human"),
    ]
    assert out[1].extra == {"split": "test", "row": 0, "variant": "bash2", "difficulty": 0}
    assert [row.extra["variant"] for row in verified_rows(1, TEST[1])] == ["bash"]


def test_rows_keep_every_non_blank_command_of_both_splits():
    verified = {"nl2sh_alfa-test-000-bash", "nl2sh_alfa-test-000-bash2", "nl2sh_alfa-test-001-bash"}
    train = {f"nl2sh_alfa-train-0000{i}" for i in range(6)}
    assert {row.trajectory_id for row in rows(TRAIN, TEST)} == verified | train
