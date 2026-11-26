#!/usr/bin/env bash
# Lab host only (`just lab-agent-env`): create the small project an AI agent works on, as the user running it (dev).
# A stdlib-only Python package with unittest tests; two fail because of real bugs (an off-by-one in date_range and
# unescaped quotes in csvio.quote). Usage: bash make-app.sh [DIR] (default ~/app; refuses an existing DIR).
set -euo pipefail
app=${1:-$HOME/app}
[ ! -e "$app" ] || { echo "$app exists" >&2; exit 1; }
mkdir -p "$app/timesheet" "$app/tests" "$app/data"
cd "$app"

cat >README.md <<'EOF'
# timesheet

Small tool to summarise timesheet exports (CSV: `day,project,hours,note`).

    python3 -m timesheet summary data/sample.csv --from 2026-03-02 --to 2026-03-06
    python3 -m timesheet export data/sample.csv

Run the tests with `python3 -m unittest -v`. No dependencies beyond the Python standard library.
EOF

cat >.gitignore <<'EOF'
__pycache__/
*.pyc
EOF

cat >timesheet/__init__.py <<'EOF'
"""Summarise timesheet exports."""

__version__ = "0.3.1"
EOF

cat >timesheet/models.py <<'EOF'
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Entry:
    day: date
    project: str
    hours: float
    note: str = ""
EOF

cat >timesheet/dates.py <<'EOF'
"""Date helpers."""

from datetime import date, timedelta


def parse_date(text: str) -> date:
    return date.fromisoformat(text.strip())


def date_range(start: date, end: date) -> list[date]:
    """Every day from start to end, both included."""
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    days = (end - start).days
    return [start + timedelta(days=i) for i in range(days)]


def week_start(day: date) -> date:
    """The Monday of the week that holds `day`."""
    return day - timedelta(days=day.weekday())
EOF

cat >timesheet/csvio.py <<'EOF'
"""CSV writing for exports (readable by spreadsheets and the csv module)."""

import csv
import io


def quote(field: object) -> str:
    text = str(field)
    if "," in text or "\n" in text:
        return '"' + text + '"'
    return text


def format_row(fields: list[object]) -> str:
    return ",".join(quote(f) for f in fields)


def write_rows(rows: list[list[object]]) -> str:
    return "".join(format_row(row) + "\n" for row in rows)


def read_rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text)))
EOF

cat >timesheet/report.py <<'EOF'
"""Load entries and build the reports."""

from datetime import date

from .csvio import read_rows, write_rows
from .dates import date_range, parse_date
from .models import Entry

HEADER = ["day", "project", "hours", "note"]


def load_entries(text: str) -> list[Entry]:
    rows = read_rows(text)
    if rows and rows[0] == HEADER:
        rows = rows[1:]
    return [Entry(parse_date(r[0]), r[1], float(r[2]), r[3] if len(r) > 3 else "") for r in rows if r]


def hours_by_day(entries: list[Entry], start: date, end: date) -> dict[date, float]:
    totals = {day: 0.0 for day in date_range(start, end)}
    for entry in entries:
        if start <= entry.day <= end:
            totals[entry.day] = totals.get(entry.day, 0.0) + entry.hours
    return totals


def hours_by_project(entries: list[Entry]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for entry in entries:
        totals[entry.project] = totals.get(entry.project, 0.0) + entry.hours
    return dict(sorted(totals.items()))


def export(entries: list[Entry]) -> str:
    rows: list[list[object]] = [list(HEADER)]
    rows += [[e.day.isoformat(), e.project, f"{e.hours:g}", e.note] for e in entries]
    return write_rows(rows)
EOF

cat >timesheet/__main__.py <<'EOF'
import argparse
import sys
from pathlib import Path

from .dates import parse_date
from .report import export, hours_by_day, hours_by_project, load_entries


def main() -> None:
    parser = argparse.ArgumentParser(prog="timesheet")
    sub = parser.add_subparsers(dest="cmd", required=True)
    summary = sub.add_parser("summary", help="hours per day and per project")
    summary.add_argument("file", type=Path)
    summary.add_argument("--from", dest="start", required=True, type=parse_date)
    summary.add_argument("--to", dest="end", required=True, type=parse_date)
    exp = sub.add_parser("export", help="re-export the entries as CSV")
    exp.add_argument("file", type=Path)
    args = parser.parse_args()
    entries = load_entries(args.file.read_text())
    if args.cmd == "export":
        sys.stdout.write(export(entries))
        return
    for day, hours in hours_by_day(entries, args.start, args.end).items():
        print(f"{day}  {hours:5.1f}")
    for project, hours in hours_by_project(entries).items():
        print(f"{project:<12}{hours:5.1f}")


main()
EOF

cat >data/sample.csv <<'EOF'
day,project,hours,note
2026-03-02,billing,3.5,invoice templates
2026-03-02,infra,2,"rotate certs, staging"
2026-03-03,billing,6,
2026-03-04,infra,4.5,disk alerts
2026-03-05,billing,2,"client said ""ship it"", then changed scope"
2026-03-06,infra,7,on call
EOF

: >tests/__init__.py

cat >tests/test_dates.py <<'EOF'
import unittest
from datetime import date

from timesheet.dates import date_range, parse_date, week_start


class DatesTest(unittest.TestCase):
    def test_parse_date(self):
        self.assertEqual(parse_date(" 2026-03-02\n"), date(2026, 3, 2))

    def test_range_includes_both_ends(self):
        days = date_range(date(2026, 2, 27), date(2026, 3, 1))
        self.assertEqual(days, [date(2026, 2, 27), date(2026, 2, 28), date(2026, 3, 1)])

    def test_range_rejects_reversed(self):
        with self.assertRaises(ValueError):
            date_range(date(2026, 3, 2), date(2026, 3, 1))

    def test_week_start(self):
        self.assertEqual(week_start(date(2026, 3, 5)), date(2026, 3, 2))
        self.assertEqual(week_start(date(2026, 3, 2)), date(2026, 3, 2))
EOF

cat >tests/test_csvio.py <<'EOF'
import unittest

from timesheet.csvio import format_row, read_rows, write_rows


class CsvTest(unittest.TestCase):
    def test_plain_row(self):
        self.assertEqual(format_row(["2026-03-02", "infra", 2]), "2026-03-02,infra,2")

    def test_comma_round_trips(self):
        rows = [["a", "rotate certs, staging"]]
        self.assertEqual(read_rows(write_rows(rows)), rows)

    def test_quotes_round_trip(self):
        rows = [["2026-03-05", 'client said "ship it", then changed scope']]
        self.assertEqual(read_rows(write_rows(rows)), rows)
EOF

cat >tests/test_report.py <<'EOF'
import unittest
from datetime import date

from timesheet.report import export, hours_by_day, hours_by_project, load_entries

SAMPLE = """day,project,hours,note
2026-03-02,billing,3.5,invoice templates
2026-03-02,infra,2,on call
2026-03-04,infra,4.5,
2026-03-09,billing,1,out of range
"""


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.entries = load_entries(SAMPLE)

    def test_load(self):
        self.assertEqual(len(self.entries), 4)
        self.assertEqual(self.entries[0].hours, 3.5)

    def test_hours_by_day(self):
        totals = hours_by_day(self.entries, date(2026, 3, 2), date(2026, 3, 6))
        self.assertEqual(totals[date(2026, 3, 2)], 5.5)
        self.assertEqual(totals[date(2026, 3, 3)], 0.0)
        self.assertNotIn(date(2026, 3, 9), totals)

    def test_hours_by_project(self):
        self.assertEqual(hours_by_project(self.entries), {"billing": 4.5, "infra": 6.5})

    def test_export_plain(self):
        self.assertTrue(export(self.entries[:1]).endswith("2026-03-02,billing,3.5,invoice templates\n"))
EOF

git init -q -b main
git config user.name "Dev"
git config user.email "dev@lab.invalid"
git add -A
GIT_AUTHOR_DATE=2026-03-06T17:00:00Z GIT_COMMITTER_DATE=2026-03-06T17:00:00Z git commit -q -m "timesheet 0.3.1"
echo "created $app ($(git rev-parse --short HEAD))"
