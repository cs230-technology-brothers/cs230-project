"""Bash histories of 100 human trainees playing the Locust 3302 game in the KYPO cyber range (Zenodo 10298187)."""

import json
import zipfile
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rogue_data.schema import Row
from rogue_data.source import Source, UrlFile
from rogue_data.sources._kypo import KEY_LINE, epoch_ms, is_log_repeat, read_jsonl_member, shell_command

FILES = "https://zenodo.org/api/records/10298187/files"
ARCHIVES = ("data1.zip", "data2.zip")
# data2's logger wrote many lines two to six times within milliseconds, blocking commands such as ssh included.
# The fastest identical repeat in data1, whose logger does not do this, is 510 ms after the first.
REPEAT_MS = 300

Start = tuple[int, int, int]  # epoch milliseconds, level id, level order
Level = tuple[str, str | None]  # title, assignment text

SOURCE = Source(
    id="kypo_process_mining",
    name="KYPO cyber range: behavior of participants in hands-on cybersecurity training (process mining release)",
    url="https://zenodo.org/records/10298187",
    roles=("R3",),
    license="CC BY 4.0",
    attribution="Radek Ošlejšek, Martin Macák and Karolína Dočkalová Burská (Masaryk University), "
    "Hands-on cybersecurity training behavior data for process mining, Data in Brief 52 (2023), "
    "doi:10.1016/j.dib.2023.109956; dataset doi:10.5281/zenodo.10298187",
    redistribute=True,
    use="train",
    provenance="logged",
    download=(
        UrlFile(
            f"{FILES}/data1.zip/content",
            "data1.zip",
            "ceae9c1dd60986262e5f9e6456fa75266a98f134b2032b6ef32275d596699adc",
        ),
        UrlFile(
            f"{FILES}/data2.zip/content",
            "data2.zip",
            "e2099c2ac919f534f23c89f4f34c01c7426c81a95e682b5b5349c2d8e11dec85",
        ),
    ),
    label_kind=None,
    split_key="trainee: <archive>/sandbox-<id>, one trainee's single training run (all play the same scenario, so task "
    "texts repeat across groups). muni_kypo_commands holds the same data2 sandboxes record for record but leaves them "
    "out, so the two sources do not overlap.",
    notes="100 trainees in two runs of the Locust 3302 game: data1 (insider-attack variant, November 2022) and data2 "
    "(the original game, May 2022); Metasploit input and private key lines are left out, while pasted text (an HTML "
    "page, script source) is present and extra.timestamp/host let a consumer drop lines that reached one host "
    "milliseconds apart. A trajectory is one trainee on one level, task is that level's assignment (None during the "
    "closing info levels), and extra.session_step orders the whole run. Commands are the exercise's "
    "penetration-testing steps, unlabelled.",
)


def level_tasks(definition: dict[str, Any]) -> dict[int, Level]:
    """Level order -> (title, assignment text); info levels (questionnaire, story, credits) assign no shell work."""
    return {
        level["order"]: (
            level["title"].strip(),
            level["content"].strip() if level["level_type"] == "TRAINING_LEVEL" else None,
        )
        for level in definition["levels"]
    }


def level_starts(events: Iterable[dict[str, Any]]) -> dict[int, list[Start]]:
    """Sandbox id -> its LevelStarted events, oldest first."""
    starts: dict[int, list[Start]] = {}
    for event in events:
        if event["type"].endswith(".LevelStarted"):
            starts.setdefault(event["sandbox_id"], []).append(
                (event["timestamp"], event["level"], event["level_order"])
            )
    return {sandbox: sorted(found) for sandbox, found in starts.items()}


def level_at(starts: list[Start], timestamp: str) -> tuple[int, int] | None:
    """Id and order of the level a trainee was on at a moment: the last one started at or before it."""
    index = bisect_right(starts, epoch_ms(timestamp), key=lambda start: start[0])
    return starts[index - 1][1:] if index else None


def typed(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """A sandbox's bash records, oldest first, without logger repeats and key file lines."""
    kept: list[dict[str, Any]] = []
    previous = None
    for record in sorted(records, key=lambda record: epoch_ms(record["timestamp_str"])):
        if (command := shell_command(record)) is None:
            continue
        if not is_log_repeat(record, previous, REPEAT_MS) and not KEY_LINE.fullmatch(command):
            kept.append(record)
        previous = record
    return kept


def rows(
    archive: str, records: Iterable[dict[str, Any]], starts: list[Start], levels: dict[int, Level]
) -> Iterator[Row]:
    """One sandbox's command history, in the order typed, as one trajectory per level."""
    steps: Counter[str] = Counter()
    for session_step, record in enumerate(typed(records)):
        sandbox = f"{archive}/sandbox-{record['sandbox_id']}"
        level_id, order = level_at(starts, record["timestamp_str"]) or (None, None)
        title, task = levels[order] if order is not None else (None, None)
        trajectory_id = f"{sandbox}/level-{level_id}"
        yield Row(
            trajectory_id=trajectory_id,
            step=steps[trajectory_id],
            command=record["cmd"].strip(),
            author="human",
            task=task,
            group=sandbox,
            extra={
                "timestamp": record["timestamp_str"],
                "host": record["hostname"],
                "username": record.get("username"),
                "wd": record.get("wd"),
                "level": level_id,
                "level_order": order,
                "level_title": title,
                "session_step": session_step,
            },
        )
        steps[trajectory_id] += 1


def extract(raw: Path) -> Iterator[Row]:
    for filename in ARCHIVES:
        name = filename.removesuffix(".zip")
        with zipfile.ZipFile(raw / filename) as archive:
            members = sorted(member for member in archive.namelist() if member.endswith(".json"))
            levels = level_tasks(json.loads(archive.read(f"{name}/training_definition.json")))
            starts = level_starts(
                event
                for member in members
                if member.startswith(f"{name}/training_events/")
                for event in read_jsonl_member(archive, member)
            )
            for member in members:
                if member.startswith(f"{name}/command_histories/"):
                    records = read_jsonl_member(archive, member)
                    yield from rows(name, records, starts[int(records[0]["sandbox_id"])], levels)
