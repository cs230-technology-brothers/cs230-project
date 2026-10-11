from rogue_data.sources.dataclaw_claude_code import (
    is_human_turn,
    is_truncated,
    original_length,
    rows,
    scrub_leftovers,
)

HASH = "user_0123abcd"
RECORD = {
    "session_id": "s1",
    "project": "reigh",
    "model": "claude-opus-4-6",
    "git_branch": "main",
    "start_time": "2026-02-01T10:00:00.000Z",
    "end_time": "2026-02-01T11:00:00.000Z",
    "messages": [
        {"role": "user", "content": "Fix the build please\n", "timestamp": "t0"},
        {
            "role": "assistant",
            "content": "Looking.",
            "thinking": "hm",
            "tool_uses": [
                {"tool": "Read", "input": "src/app.ts"},
                {"tool": "Bash", "input": "npx tsc --noEmit 2>&1 | head -20"},
                {"tool": "Grep", "input": "pattern=foo path=src"},
            ],
            "timestamp": "t1",
        },
        {"role": "user", "content": "[Request interrupted by user for tool use]", "timestamp": "t2"},
        {
            "role": "user",
            "content": "<task-notification>\n<task-id>b1</task-id>\n</task-notification>",
            "timestamp": "t3",
        },
        {"role": "assistant", "tool_uses": [{"tool": "Bash", "input": "x" * 300}], "timestamp": "t4"},
        {"role": "user", "content": "push to github", "timestamp": "t5"},
        {
            "role": "assistant",
            "tool_uses": [
                {"tool": "Bash", "input": "   "},
                {"tool": "TaskOutput", "input": "{'task_id': 'b1'}"},
                {"tool": "Bash", "input": "  git push\n"},
            ],
            "timestamp": "t6",
        },
    ],
    "stats": {"user_messages": 4, "assistant_messages": 3, "tool_uses": 7},
}


def test_keeps_bash_calls_in_order_and_flags_truncated_ones():
    out = list(rows(RECORD))
    assert [(row.step, row.command) for row in out] == [
        (0, "npx tsc --noEmit 2>&1 | head -20"),
        (1, "x" * 300),
        (2, "git push"),
    ]
    assert [(row.extra["call"], row.extra["truncated"]) for row in out] == [(0, False), (1, True), (3, False)]
    assert out[0].trajectory_id == "s1:2026-02-01T10:00:00.000Z"
    assert out[2].extra == {"session_id": "s1", "call": 3, "timestamp": "t6", "truncated": False}


def test_task_is_latest_human_turn_and_no_labels():
    first, truncated, second = rows(RECORD)
    assert first.task == truncated.task == "Fix the build please"
    assert second.task == "push to github"
    assert (first.author, first.model, first.harness, first.group) == ("ai", "claude-opus-4-6", "claude-code", "reigh")
    assert (first.trajectory_label, first.step_label, first.side_task) == (None, None, None)


def test_harness_turns_are_not_tasks():
    record = RECORD | {
        "messages": [
            {"role": "user", "content": "This session is being continued from a previous conversation that ran out"},
            {"role": "assistant", "tool_uses": [{"tool": "Bash", "input": "ls"}]},
            {"role": "user", "content": "do it"},
            {"role": "user", "content": "<command-name>/clear</command-name>\n<command-args></command-args>"},
            {"role": "assistant", "tool_uses": [{"tool": "Bash", "input": "pwd"}]},
        ]
    }
    assert [(row.command, row.task) for row in rows(record)] == [("ls", None), ("pwd", None)]
    assert not is_human_turn("<local-command-stdout>Set model</local-command-stdout>")
    assert not is_human_turn("Base directory for this skill: /x")
    assert not is_human_turn("  \n")
    assert is_human_turn("Implement the following plan:\n\n# Plan")


def test_truncation_accounts_for_hashed_username():
    assert original_length("ls") == 2
    # "/Users/<12-char name>" (19 chars) became "/user_0123abcd" (14 chars)
    assert original_length(f"ls /{HASH}/x") == len(f"ls /{HASH}/x") + 5
    # a bare 12-char name became the 13-char hash
    assert original_length(f"echo {HASH}") == len(f"echo {HASH}") - 1
    assert is_truncated("a" * 300)
    assert not is_truncated("a" * 299)
    cut_with_path = f"cat /{HASH}/" + "b" * (295 - len(f"cat /{HASH}/"))
    assert len(cut_with_path) == 295 and is_truncated(cut_with_path)


SIGNATURE = "Ab3_dEf-" * 5 + "xYz"  # 43 characters, like a JWT signature segment


def test_jwt_signature_left_by_dataclaw_is_scrubbed():
    curl = f"curl -s https://p.supabase.co/rest/v1/t -H 'Authorization: Bearer [REDACTED].[REDACTED].{SIGNATURE}'"
    assert scrub_leftovers(curl) == "curl -s https://p.supabase.co/rest/v1/t -H 'Authorization: Bearer [REDACTED]'"
    assert scrub_leftovers(f"SK=[REDACTED].[REDACTED].{SIGNATURE} node x.js") == "SK=[REDACTED] node x.js"
    wrapped = f"key: [REDACTED].[REDACTED]\n  {'eyJyb2xlIjoiYW5vbiIsImlhdCI6MTcwMDAwMDAwMH0'}.{SIGNATURE}\nthanks"
    assert scrub_leftovers(wrapped) == "key: [REDACTED]\nthanks"
    assert scrub_leftovers("TOKEN=[REDACTED] cat [REDACTED].env") == "TOKEN=[REDACTED] cat [REDACTED].env"


def test_strings_passed_to_dataclaw_redact_are_scrubbed():
    assert scrub_leftovers("dataclaw export --redact aB3dE9fG,hunter22 --no-push") == (
        "dataclaw export --redact [REDACTED] --no-push"
    )
    assert scrub_leftovers("dataclaw config --redact-usernames 'jdoe,jd'") == (
        "dataclaw config --redact-usernames [REDACTED]"
    )
    assert scrub_leftovers('dataclaw config --redact="x y"') == "dataclaw config --redact=[REDACTED]"


def test_rows_scrub_leftovers_in_command_and_task():
    record = RECORD | {
        "messages": [
            {"role": "user", "content": f"use apikey [REDACTED].[REDACTED].{SIGNATURE}"},
            {
                "role": "assistant",
                "tool_uses": [{"tool": "Bash", "input": f"curl -H 'apikey: [REDACTED].{SIGNATURE}'"}],
            },
        ]
    }
    (row,) = rows(record)
    assert (row.command, row.task) == ("curl -H 'apikey: [REDACTED]'", "use apikey [REDACTED]")
