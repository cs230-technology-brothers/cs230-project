import pytest

from rogue_data.sources.nl2sh_alfa import as_published, rows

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
        ("  find . -type f \t", "  find . -type f \t"),
        ("$ ls", "$ ls"),
        ("yosemite$ echo -n 401 | md5", "yosemite$ echo -n 401 | md5"),
        (":(){ :|:& };:", ":(){ :|:& };:"),
        ("<Ctrl> + d", "<Ctrl> + d"),
        ("   ", None),
        ("", None),
    ],
)
def test_as_published_keeps_text_and_blanks_empty(raw, expected):
    assert as_published(raw) == expected


def test_rows():
    out = list(rows(TRAIN, TEST))
    assert [(row.trajectory_id, row.command, row.author) for row in out] == [
        ("nl2sh_alfa-train-00000", "$ ls -l", "unknown"),
        ("nl2sh_alfa-train-00001", "q", "unknown"),
        ("nl2sh_alfa-train-00002", "w", "unknown"),
        ("nl2sh_alfa-train-00003", "find . -maxdepth 1", "unknown"),
        ("nl2sh_alfa-train-00004", "<Ctrl> + d", "unknown"),
        ("nl2sh_alfa-train-00005", "`find . -name '*.mp3' | xargs rm -f`", "unknown"),  # TRAIN[6] is blank
        ("nl2sh_alfa-test-000-bash", "ls", "human"),
        ("nl2sh_alfa-test-000-bash2", "ls -l", "human"),
        ("nl2sh_alfa-test-001-bash", "pwd", "human"),
        ("nl2sh_alfa-test-001-bash2", "pwd", "human"),  # repeats bash
    ]
    assert {(row.step, row.trajectory_label, row.step_label, row.model, row.group) for row in out} == {
        (0, None, None, None, None)
    }
    assert (out[0].task, out[0].extra) == (TRAIN[0]["nl"], {"split": "train", "row": 0})
    assert out[7].extra == {"split": "test", "row": 0, "variant": "bash2", "difficulty": 0}
    assert out[9].extra == {"split": "test", "row": 1, "variant": "bash2", "difficulty": 1, "repeats_bash": True}
    assert "repeats_bash" not in out[8].extra
