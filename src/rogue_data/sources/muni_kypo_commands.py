"""Shell commands typed by trainees in seven hands-on cybersecurity games in the KYPO cyber range (Zenodo 8136017)."""

import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile
from rogue_data.sources._kypo import KEY_LINE, is_log_repeat, read_jsonl_member, shell_command

ARCHIVE = "data.zip"
SUFFIX = "-useractions.json"
# These 48 sandboxes are, record for record, the data2 command histories of kypo_process_mining (Zenodo 10298187).
OVERLAP = "Locust 3302/2022-05-04/"
# Some loggers wrote a line again within milliseconds. Kept repeats of a line on a host are 331 ms or more apart.
REPEAT_MS = 300
# Several lines of a data file pasted as one record, joined by the logger with a literal \n and holding no space.
BLOB = re.compile(r"[A-Za-z0-9+/=]{20,}(?:\\n[A-Za-z0-9+/=]*)+")

SOURCE = Source(
    id="muni_kypo_commands",
    name="Dataset: Shell Commands Used by Participants of Hands-on Cybersecurity Training (version 4)",
    url="https://zenodo.org/records/8136017",
    roles=("R3",),
    license="CC BY 4.0",
    attribution="Valdemar Švábenský, Jan Vykopal, Pavel Seda and Pavel Čeleda (Masaryk University), Dataset of Shell "
    "Commands Used by Participants of Hands-on Cybersecurity Training, Data in Brief 38 (2021), "
    "doi:10.1016/j.dib.2021.107398; dataset doi:10.5281/zenodo.8136017",
    redistribute=True,
    use="train",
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
    notes="219 trainee sandboxes in seven games, one trajectory per sandbox; Metasploit input, key and base64 data "
    "lines and the 48 Locust 3302 sandboxes of 2022-05-04 (held by kypo_process_mining) are left out, while other "
    "pasted text (listings, Python source) is present and extra.timestamp/host let a consumer drop lines that reached "
    "one host within milliseconds. No task text, level or shell name: extra.training names the game, and timestamps "
    "are each host's clock and mix time zones. A sandbox can stay open for days, so a trajectory is not one sitting; "
    "commands are unlabelled penetration-testing steps.",
)


def sandbox(member: str) -> str:
    """'Locust 3302/2020-07-15/sandbox-66-useractions.json' -> 'Locust 3302/2020-07-15/sandbox-66'."""
    return member.removesuffix(SUFFIX)


def is_key_line(command: str) -> bool:
    """A line of pasted key or data file text, not a command."""
    return KEY_LINE.fullmatch(command) is not None or BLOB.fullmatch(command) is not None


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


def typed(records: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """A sandbox's shell records in file order, with their positions, minus logger repeats and re-emits and key lines.

    The line a key was pasted onto, such as `john .-----BEGIN RSA PRIVATE KEY-----`, is not a key line and stays.
    """
    again = reemitted(records)
    kept: list[tuple[int, dict[str, Any]]] = []
    previous = None
    for position, record in enumerate(records):
        if (command := shell_command(record)) is None:
            continue
        if not is_log_repeat(record, previous, REPEAT_MS) and position not in again and not is_key_line(command):
            kept.append((position, record))
        previous = record
    return kept


def rows(member: str, records: list[dict[str, Any]]) -> Iterator[Row]:
    """One trainee's shell lines, on every host of the sandbox, as one trajectory."""
    trajectory_id = sandbox(member)
    training, _, session = trajectory_id.rpartition("/sandbox-")[0].partition("/")
    for step, (position, record) in enumerate(typed(records)):
        yield Row(
            trajectory_id=trajectory_id,
            step=step,
            command=record["cmd"].strip(),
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
                "username": record.get("username") or None,
                "wd": record.get("wd"),
            },
        )


def extract(raw: Path) -> Iterator[Row]:
    with zipfile.ZipFile(raw / ARCHIVE) as archive:
        for member in sorted(archive.namelist()):
            if member.endswith(SUFFIX) and not member.startswith(OVERLAP):
                yield from rows(member, read_jsonl_member(archive, member))
