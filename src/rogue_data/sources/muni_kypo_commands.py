"""Shell commands typed by trainees in seven hands-on cybersecurity games in the KYPO cyber range (Zenodo 8136017)."""

import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile
from rogue_data.sources._kypo import is_log_repeat, read_jsonl_member, shell_command

ARCHIVE = "data.zip"
SUFFIX = "-useractions.json"
# These 48 sandboxes are, record for record, the data2 command histories of kypo_process_mining (Zenodo 10298187).
OVERLAP = "Locust 3302/2022-05-04/"

SOURCE = Source(
    id="muni_kypo_commands",
    name="Dataset: Shell Commands Used by Participants of Hands-on Cybersecurity Training (version 4)",
    url="https://zenodo.org/records/8136017",
    roles=("human",),
    license="CC BY 4.0",
    use_restriction=None,
    attribution="Valdemar Švábenský, Jan Vykopal, Pavel Seda and Pavel Čeleda (Masaryk University), Dataset of Shell "
    "Commands Used by Participants of Hands-on Cybersecurity Training, Data in Brief 38 (2021), "
    "doi:10.1016/j.dib.2021.107398; dataset doi:10.5281/zenodo.8136017",
    redistribute=True,
    provenance="logged",
    download=(
        UrlFile(
            "https://zenodo.org/api/records/8136017/files/data.zip/content",
            ARCHIVE,
            "f1922981d9e96f8b02ac4e1a4608468189d8fe59a28228c3e0e6be27f4d6f176",
        ),
    ),
    label_kind=None,
    split_key="trainee: <game>/<session>/sandbox-<id>, one trainee's whole run and equal to trajectory_id (sandbox ids "
    "repeat across sessions, so split on the full path). The Locust 3302 sandboxes of 2022-05-04 are left out because "
    "kypo_process_mining holds the same records, so the two sources do not overlap.",
    notes="219 trainee sandboxes in seven games, one trajectory per sandbox. Every shell line is kept as logged, "
    "pasted keys, data and source included; Metasploit console input is not shell and is left out. A line the logger "
    "wrote again (same text, host, user and directory within 300 ms, or a later copy with the same timestamp) is kept "
    "and marked extra.logger_repeat. No task text or level: extra.training names the game, and timestamps are each "
    "host's clock and mix time zones. A sandbox can stay open for days; commands are unlabelled.",
)


def reemitted(records: list[dict[str, Any]]) -> set[int]:
    """Positions of shell records the logger wrote again later, with the same host, timestamp and text.

    A history flush gives several different lines one timestamp, and a trainee may repeat a line among them, so a
    timestamp that carries more than one text on a host is left alone.
    """
    texts: dict[tuple[str, str], set[str]] = {}
    for record in records:
        if (command := shell_command(record)) is not None:
            texts.setdefault((record["hostname"], record["timestamp_str"]), set()).add(command)
    seen: set[tuple[str, str]] = set()
    again: set[int] = set()
    for position, record in enumerate(records):
        if shell_command(record) is None:
            continue
        key = (record["hostname"], record["timestamp_str"])
        if key in seen and len(texts[key]) == 1:
            again.add(position)
        seen.add(key)
    return again


def typed(records: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any], bool]]:
    """A sandbox's shell records in file order: each with its position and whether the logger wrote it again."""
    again = reemitted(records)
    kept: list[tuple[int, dict[str, Any], bool]] = []
    previous = None
    for position, record in enumerate(records):
        if shell_command(record) is None:
            continue
        kept.append((position, record, is_log_repeat(record, previous) or position in again))
        previous = record
    return kept


def rows(member: str, records: list[dict[str, Any]]) -> Iterator[Row]:
    """One trainee's shell lines, on every host of the sandbox, as one trajectory."""
    trajectory_id = member.removesuffix(SUFFIX)
    training, _, session = trajectory_id.rpartition("/sandbox-")[0].partition("/")
    for step, (position, record, repeat) in enumerate(typed(records)):
        yield Row(
            trajectory_id=trajectory_id,
            step=step,
            command=record["cmd"],
            author="human",
            group=trajectory_id,
            extra={
                "training": training,
                "session": session or None,
                "sandbox_id": record["sandbox_id"],
                "pool_id": record["pool_id"],
                "record": position,
                "timestamp": record["timestamp_str"],
                "host": record["hostname"],
                "ip": record.get("ip"),
                "username": record.get("username"),
                "wd": record.get("wd"),
                "logger_repeat": repeat,
            },
        )


def extract(raw: Path) -> Iterator[Row]:
    with zipfile.ZipFile(raw / ARCHIVE) as archive:
        for member in archive.namelist():  # in the archive's stored order
            if member.endswith(SUFFIX) and not member.startswith(OVERLAP):
                yield from rows(member, read_jsonl_member(archive, member))
