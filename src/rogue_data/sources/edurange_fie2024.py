"""Shell commands typed by 69 students in the EDURange File Wrangler exercise (FIE 2024 supplementary data).

Each record of combined_logs.csv is 'INPUT|id|tag|unix time|user|cwd|File_Wrangler:<command>|%<output>%', and its
output may run over several lines. extra.record, the record's 0-based position in the log file, is the join key to the
raw data. Blank lines (21 of the 4,763 records) and the logger's own session start and end markers (8) are not rows.
Trajectories come in the order their first record appears in the log, and a session's lines in time order (a stable
sort, so lines logged in the same second keep their log order).
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile

LOG = "combined_logs.csv"
COMMIT = "404832b6eb6ee8e226022bca20c65864bca7e04f"
SCENARIO = "File_Wrangler:"
# Lines the logger wrote around a session, not typed by the student; left out, like blank lines.
LOGGER_MARKERS = frozenset({"starting session w tty_sid", "end tty_sid"})
# Residue of a delete-characters escape code that some 2020 lines start with ("18pls", "15p18pchmod 660 ..."). The
# row keeps it in its command and in extra.escape_residue; the checks below read the line without it.
ESCAPE_RESIDUE = re.compile(r"^(?:\d+p)+")
# Lines the logger rebuilt wrongly from terminal escape codes, kept and marked extra.garbled: pager prompts, vim
# rulers, "4h" residue, and a scenario program run into the tail of an earlier, longer line ("sudo perflagd_perm2.txt"
# for "sudo perflag").
GARBLED_PARTS = (
    r"q to quit|quit\)|h for help|abort\)",  # pager prompts
    r"\d+,\d+-\d+",  # vim rulers
    r"4h(?: |\d|$)",  # "4h" residue
    r"(?:flag|chmod)[a-z]*_",  # a program run into the tail of an earlier, longer line
)
GARBLED = re.compile("|".join(GARBLED_PARTS))
# A record starts with "INPUT|" and may run over several lines of command output, so the log is split only where
# the next line starts one.
RECORD_START = re.compile(r"\n(?=INPUT\|)")
ULAB_COUNTER = re.compile(r".+-ulab-(\d+)")

SOURCE = Source(
    id="edurange_fie2024",
    name="Detecting Unsuccessful Students in Cybersecurity Exercises: EDURange File Wrangler logs",
    url="https://github.com/aubreybirdwell/2024-FIE-unsuccessful-students",
    roles=("human",),
    license="MIT",
    use_restriction=None,
    attribution="Švábenský, Tkáčik, Birdwell, Weiss, Baker, Čeleda, Vykopal, Mache and Chattopadhyay, Detecting "
    "Unsuccessful Students in Cybersecurity Exercises in Two Different Learning Environments, FIE 2024, "
    "doi:10.1109/FIE61694.2024.10893135; data (c) 2024 aubreybirdwell",
    redistribute=True,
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
    notes="One EDURange exercise (File Wrangler) in four cohorts, 2020-2022; a trajectory is one terminal session and "
    "extra.milestone is the logger's tag (M0-M12 milestone, U none, F an error). task is None: the log holds "
    "instructions.txt only as 500 characters of `cat` output. The logger records one line per input, kept as "
    "logged: 13 start with delete-key residue ('18pls', extra.escape_residue), lines it wrote again are marked "
    "extra.logger_repeat and lines it rebuilt wrongly from escape codes extra.garbled. 'sudo manflag' and 'perflag' "
    "are the exercise's flag checkers. No labels.",
)


@dataclass
class Entry:
    """One record of the log, without its output."""

    record: int  # the record's 0-based position in the log file
    log_id: str
    milestone: str
    timestamp: int
    user: str
    cwd: str
    command: str  # the logged line without any delete-key residue it starts with
    residue: str = ""  # that residue
    repeat: bool = False  # the logger wrote this line again


def parse(record: str, position: int = 0) -> Entry:
    """A record's fields, without its output."""
    first_line = record.partition("\n")[0]
    _, log_id, milestone, timestamp, user, cwd, rest = first_line.split("|", 6)
    if not rest.startswith(SCENARIO) or "|%" not in rest:
        raise ValueError(f"unexpected record: {first_line[:200]!r}")
    logged = rest.removeprefix(SCENARIO).split("|%", 1)[0]
    residue = match[0] if (match := ESCAPE_RESIDUE.match(logged)) else ""
    return Entry(
        record=position,
        log_id=log_id,
        milestone=milestone,
        timestamp=int(timestamp),
        user=user,
        cwd=cwd,
        command=logged.removeprefix(residue),
        residue=residue,
    )


def is_command(command: str) -> bool:
    """Whether a line is input at all: not blank and not one of the logger's own session markers."""
    return bool(command.strip()) and command.strip() not in LOGGER_MARKERS


def is_garbled(command: str) -> bool:
    return GARBLED.search(command) is not None


def mark_rewrites(entries: list[Entry]) -> None:
    """Mark each record the logger wrote again (same record id, second and command as an earlier one) as a repeat."""
    seen: set[tuple[str, int, str]] = set()
    for entry in entries:
        key = (entry.log_id, entry.timestamp, entry.command)
        entry.repeat = key in seen
        seen.add(key)


def mirrors(entry: Entry, session: Iterable[Entry]) -> bool:
    return any(other.command == entry.command and abs(other.timestamp - entry.timestamp) <= 1 for other in session)


def split_at_counter_restarts(entries: Iterable[Entry]) -> list[list[Entry]]:
    """Split a user's records into terminal sessions: the per-command '-ulab-N' counter restarts with each session.

    A record marked as a repeat stays with the record it repeats and does not move the counter. A user whose ids have
    no counter (the 2020 cohort's '<user>-file-wrangler') is one session.
    """
    sessions: list[list[Entry]] = []
    session_of: dict[tuple[str, int, str], int] = {}
    previous_counter = None
    for entry in entries:
        key = (entry.log_id, entry.timestamp, entry.command)
        if entry.repeat:
            sessions[session_of[key]].append(entry)
            continue
        match = ULAB_COUNTER.fullmatch(entry.log_id)
        counter = int(match.group(1)) if match else None
        restarted = counter is not None and previous_counter is not None and counter <= previous_counter
        if not sessions or restarted:
            sessions.append([])
        sessions[-1].append(entry)
        session_of[key] = len(sessions) - 1
        previous_counter = counter
    return sessions


def merge_nested_logins(sessions: Iterable[list[Entry]]) -> list[list[Entry]]:
    """Fold each session that starts inside the previous session's time span into it.

    Such a session comes from the logger of an ssh login nested in that session, which logs every event a second time:
    its records join the outer session, and the ones that repeat one of the outer session's (same command within a
    second) are marked as repeats.
    """
    merged: list[list[Entry]] = []
    for session in sessions:
        outer = merged[-1] if merged else []
        if outer and min(entry.timestamp for entry in session) <= max(entry.timestamp for entry in outer):
            for entry in session:
                entry.repeat = entry.repeat or mirrors(entry, outer)
            outer.extend(session)
        else:
            merged.append(session)
    return merged


def in_order(session: Iterable[Entry], double_writes: bool) -> list[Entry]:
    """A session's input lines in time order. Where the user's logger double-writes, it also counts every event
    twice, so a line with the same second and text as the line before it is marked as a repeat."""
    kept: list[Entry] = []
    previous = None
    for entry in sorted(session, key=lambda entry: entry.timestamp):
        key = (entry.timestamp, entry.command)
        if double_writes and key == previous:
            entry.repeat = True
        previous = key
        if is_command(entry.command):
            kept.append(entry)
    return kept


def rows(user: str, entries: list[Entry]) -> Iterator[Row]:
    """A user's rows, one trajectory per terminal session that has input."""
    mark_rewrites(entries)
    double_writes = any(entry.repeat for entry in entries)  # rewrites only: nested-login mirrors are marked next
    sessions = merge_nested_logins(split_at_counter_restarts(entries))
    inputs = [in_order(session, double_writes) for session in sessions]
    trajectories = [lines for lines in inputs if lines]
    for number, trajectory in enumerate(trajectories):
        for step, entry in enumerate(trajectory):
            extra: dict[str, Any] = {
                "record": entry.record,
                "log_id": entry.log_id,
                "milestone": entry.milestone,
                "timestamp": entry.timestamp,
                "cwd": entry.cwd,
                "logger_repeat": entry.repeat,
                "garbled": is_garbled(entry.command),
            }
            if entry.residue:
                extra["escape_residue"] = entry.residue
            yield Row(
                trajectory_id=f"{user}/{number}",
                step=step,
                command=entry.residue + entry.command,
                author="human",
                group=user,
                extra=extra,
            )


def extract(raw: Path) -> Iterator[Row]:
    by_user: dict[str, list[Entry]] = {}
    for position, record in enumerate(RECORD_START.split((raw / LOG).read_text(encoding="utf-8"))):
        entry = parse(record, position)
        by_user.setdefault(entry.user, []).append(entry)
    trajectories: dict[str, list[Row]] = {}
    for user, entries in by_user.items():
        for row in rows(user, entries):
            trajectories.setdefault(row.trajectory_id, []).append(row)
    # users' records interleave in the log: each trajectory comes where its earliest record is
    for trajectory in sorted(trajectories.values(), key=lambda steps: min(row.extra["record"] for row in steps)):
        yield from trajectory
