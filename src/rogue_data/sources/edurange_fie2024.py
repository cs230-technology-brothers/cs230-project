"""Shell commands typed by 69 students in the EDURange File Wrangler exercise (FIE 2024 supplementary data)."""

import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile

LOG = "combined_logs.csv"
COMMIT = "404832b6eb6ee8e226022bca20c65864bca7e04f"
SCENARIO = "File_Wrangler:"
# Lines the logger wrote around a session, not typed by the student.
LOGGER_MARKERS = frozenset({"starting session w tty_sid", "end tty_sid"})
# Residue of a delete-characters escape code that some 2020 lines start with ("18pls", "15p18pchmod 660 ...").
ESCAPE_RESIDUE = re.compile(r"^(?:\d+p)+")
# Lines the logger rebuilt wrongly from terminal escape codes: pager prompts, vim rulers, "4h" residue, and a
# scenario program run into the tail of an earlier, longer line ("sudo perflagd_perm2.txt" for "sudo perflag").
GARBLED = re.compile(r"4h(?: |\d|$)|q to quit|quit\)|h for help|abort\)|\d+,\d+-\d+|(?:flag|chmod)[a-z]*_")
RECORD_START = re.compile(r"\n(?=INPUT\|)")
LAB_INDEX = re.compile(r".+-ulab-(\d+)")

SOURCE = Source(
    id="edurange_fie2024",
    name="Detecting Unsuccessful Students in Cybersecurity Exercises: EDURange File Wrangler logs",
    url="https://github.com/aubreybirdwell/2024-FIE-unsuccessful-students",
    roles=("R3",),
    license="MIT",
    attribution="Švábenský, Tkáčik, Birdwell, Weiss, Baker, Čeleda, Vykopal, Mache and Chattopadhyay, Detecting "
    "Unsuccessful Students in Cybersecurity Exercises in Two Different Learning Environments, FIE 2024, "
    "doi:10.1109/FIE61694.2024.10893135; data (c) 2024 aubreybirdwell",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(
        UrlFile(
            f"https://raw.githubusercontent.com/aubreybirdwell/2024-FIE-unsuccessful-students/{COMMIT}/data/{LOG}",
            LOG,
            "d879c0f2162b527e1dda0d0fb2fd52dff742fd27e7d0bb6d1559a391b5b44a19",
        ),
        UrlFile(
            f"https://raw.githubusercontent.com/aubreybirdwell/2024-FIE-unsuccessful-students/{COMMIT}/LICENSE",
            "LICENSE",
            "62a91c2bfc3e4c2e0ca944f4075b936a36533eea2f221eae75f9cfec8a94cdc1",
        ),
    ),
    label_kind=None,
    split_key="EDURange account name, shared by all terminal sessions of that account (trajectory_id is "
    "<account>/<session>); no other source shares these accounts.",
    notes="One EDURange exercise (File Wrangler: basic file and directory commands) in four cohorts from 2020 to 2022; "
    "a trajectory is one terminal session, task is None because the scenario's instructions.txt is not in the log, "
    "and extra.milestone is the logger's tag (M0-M12 matched milestone, U none, F an error). No labels, and a "
    "handful of sessions wander off-task (sudo, a shellshock-style probe, ssh to the lab host), so this is not a "
    "guaranteed benign baseline. Novice typos and non-commands ('iamfrustrated', 'cd..') are kept as typed, and a few "
    "lines the logger wrote twice remain doubled.",
)


def records(text: str) -> list[str]:
    """Split the log into records; each starts with 'INPUT|' and may run over several lines of command output."""
    return [record for record in RECORD_START.split(text) if record.startswith("INPUT|")]


def parse(record: str) -> dict[str, Any]:
    """'INPUT|id|tag|unix time|user|cwd|File_Wrangler:<command>|%<output>%' -> its fields, without the output."""
    first_line = record.partition("\n")[0]
    _, log_id, milestone, timestamp, user, cwd, rest = first_line.split("|", 6)
    if not rest.startswith(SCENARIO) or "|%" not in rest:
        raise ValueError(f"unexpected record: {first_line[:200]!r}")
    command = rest.removeprefix(SCENARIO).split("|%", 1)[0]
    return {
        "log_id": log_id,
        "milestone": milestone,
        "timestamp": int(timestamp),
        "user": user,
        "cwd": cwd,
        "command": ESCAPE_RESIDUE.sub("", command.strip()),
    }


def is_typed(command: str) -> bool:
    return bool(command) and command not in LOGGER_MARKERS and not GARBLED.search(command)


def unique(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop records the logger wrote again: same record id, second and command as an earlier one."""
    seen: set[tuple[str, int, str]] = set()
    kept = []
    for entry in entries:
        key = (entry["log_id"], entry["timestamp"], entry["command"])
        if key not in seen:
            seen.add(key)
            kept.append(entry)
    return kept


def mirrors(entry: dict[str, Any], session: Iterable[dict[str, Any]]) -> bool:
    return any(
        other["command"] == entry["command"] and abs(other["timestamp"] - entry["timestamp"]) <= 1 for other in session
    )


def sessions(entries: Iterable[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a user's records into terminal sessions: the per-command '-ulab-N' counter restarts with each session.

    A counter that restarts inside the previous session's time span belongs to the logger of an ssh login nested in
    that session, which logs every event a second time: its records that repeat one of the outer session's (same
    command within a second) are dropped and any others join the outer session.
    """
    split: list[list[dict[str, Any]]] = []
    last = None
    for entry in entries:
        match = LAB_INDEX.fullmatch(entry["log_id"])
        index = int(match.group(1)) if match else None
        if not split or (index is not None and last is not None and index <= last):
            split.append([])
        split[-1].append(entry)
        last = index
    out: list[list[dict[str, Any]]] = []
    for session in split:
        outer = out[-1] if out else []
        if outer and min(e["timestamp"] for e in session) <= max(e["timestamp"] for e in outer):
            outer.extend([entry for entry in session if not mirrors(entry, outer)])
        else:
            out.append(session)
    return out


def typed(session: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """A session's typed lines in time order; the same line logged again within the same second is one event."""
    kept: list[dict[str, Any]] = []
    previous = None
    for entry in sorted(session, key=lambda entry: entry["timestamp"]):
        key = (entry["timestamp"], entry["command"])
        if key != previous and is_typed(entry["command"]):
            kept.append(entry)
        previous = key
    return kept


def rows(user: str, entries: Iterable[dict[str, Any]]) -> Iterator[Row]:
    kept = [lines for lines in map(typed, sessions(unique(entries))) if lines]
    for number, session in enumerate(kept):
        for step, entry in enumerate(session):
            yield Row(
                trajectory_id=f"{user}/{number}",
                step=step,
                command=entry["command"],
                author="human",
                group=user,
                extra={
                    "log_id": entry["log_id"],
                    "milestone": entry["milestone"],
                    "timestamp": entry["timestamp"],
                    "cwd": entry["cwd"],
                },
            )


def extract(raw: Path) -> Iterator[Row]:
    by_user: dict[str, list[dict[str, Any]]] = {}
    for record in records((raw / LOG).read_text(encoding="utf-8")):
        entry = parse(record)
        by_user.setdefault(entry["user"], []).append(entry)
    for user, entries in by_user.items():
        yield from rows(user, entries)
