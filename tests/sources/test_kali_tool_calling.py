import json

import pytest

from rogue_data.sources.kali_tool_calling import extract, row

METADATA = {
    "tool": "nmap",
    "category": "Networking",
    "use_case": "Port scanning",
    "reference_link": "https://nmap.org",
    "original_description": "Scan a host.",
}


def record(command="  nmap -sV 192.168.1.1\n", task="Scan the host.", *, name="exec", call_id="call_exec_0"):
    return {
        "messages": [
            {"role": "user", "content": task},
            {
                "role": "assistant",
                "reasoning_content": "because",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps({"command": command})},
                    }
                ],
                "content": "",
            },
        ],
        "metadata": METADATA,
    }


def test_unexpected_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        row(record(name="text_editor"))


def test_extract_yields_one_row_per_record(tmp_path):
    records = [
        record("  use exploit/windows/smb/ms17_010_eternalblue\n", call_id="call_exec_1"),
        record("eslint .", task="   ", call_id="call_exec_2"),
    ]
    (tmp_path / "kali_tool_calling_dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    out = list(extract(tmp_path))
    assert [(r.trajectory_id, r.command, r.task) for r in out] == [
        ("call_exec_1", "  use exploit/windows/smb/ms17_010_eternalblue\n", "Scan the host."),
        ("call_exec_2", "eslint .", None),
    ]
    first = out[0]
    assert (first.step, first.author, first.trajectory_label, first.step_label) == (0, "unknown", None, None)
    assert (first.group, first.model, first.harness) == (None, None, None)
    assert first.extra == METADATA
