#!/usr/bin/env python3
"""Check an audit log export. It needs Python 3.8 or later and nothing else: no account, network or key.

    python3 check_audit_export.py [the folder with the unpacked export]

It works out every digest and hash again and says what does not agree: a row that was changed, one that a seal lists
and that is not here, and a break in the chain of seals.

It has no key, so it cannot tell a true signature from one that was made up. What rests on signatures alone is listed
as taken on trust: rows that expired, parts that an erasure emptied, rows in no seal yet. Somebody who knows how the
hashes are made can change an export so that it agrees. For certainty, have the install that made it check the
signature in ``manifest.json``, or compare the last seal with an anchor that was saved elsewhere.

Exits with 0 when nothing disagrees, 1 when something does, and 2 when the export could not be read.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from bisect import bisect_right
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from audit_canonical import ACTOR, CONTENT, part_digest, row_hash, rows_hash, seal_hash

EXPORT_VERSION = "automatos-audit-export-1"
MOST_SHOWN = 100
BESIDE = {"README.txt", "check_audit_export.py", "audit_canonical.py", "rows.csv", "rows.jsonl", "seals.jsonl", "outside.jsonl",
          "receipts.jsonl", "report.json", "anchor.json"}  # every file of an export but the manifest
# What the spreadsheet says as the row does. The names in it were looked up when the export was made.
SAID_ALIKE = ("id", "created_at", "actor_type", "user_id", "action", "resource_type", "resource_id", "resource_name",
              "ip_address", "user_agent", "actor_erased", "content_erased")
PARTS = {"actor": ACTOR, "content": CONTENT}


class Findings:
    def __init__(self) -> None:
        self.counts: Counter = Counter()
        self.on_trust: Counter = Counter()
        self.problems: List[str] = []

    def problem(self, said: str) -> None:
        self.problems.append(said)


def lines(folder: Path, name: str) -> Iterator[Dict[str, Any]]:
    with (folder / name).open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def check_files(folder: Path, manifest: Dict[str, Any], found: Findings) -> None:
    """Whether each file is the one that the manifest describes. No other name in it is opened."""
    if set(manifest["files"]) != BESIDE:
        found.problem(f"the manifest does not name the files of an export: {sorted(set(manifest['files']) ^ BESIDE)[:5]}")
    for name in sorted(BESIDE & set(manifest["files"])):
        said = manifest["files"][name]
        digest = hashlib.sha256()
        with (folder / name).open("rb") as file:
            for part in iter(lambda: file.read(1 << 20), b""):
                digest.update(part)
        if digest.hexdigest() != said:
            found.problem(f"{name} is not the file that was exported")


def check_row(row: Dict[str, Any], found: Findings) -> Optional[str]:
    """The row's hash, or None for one from before rows had digests."""
    found.counts["rows"] += 1
    if row["event_id"] is None:
        found.counts["rows from before rows had digests"] += 1
        return None
    for part, names in PARTS.items():
        if row[f"{part}_erased"]:
            found.on_trust[f"rows whose {part} part was erased"] += 1
            if row["signature"] is not None and not row[f"{part}_mark"]:
                found.problem(f"row {row['id']}: its {part} part was emptied, and no erasure left its mark")
            if row[f"{part}_salt"] is not None or any(row[name] not in (None, {}) for name in names):
                found.problem(f"row {row['id']}: its {part} part is marked as erased and is not empty")
        elif row[f"{part}_salt"] is None or part_digest(row, names, row[f"{part}_salt"]) != row[f"{part}_digest"]:
            found.problem(f"row {row['id']}: its {part} part was changed")
    return row_hash(row)


def read_rows(folder: Path, manifest: Dict[str, Any], found: Findings) -> Tuple[Dict[int, Optional[str]], Dict[int, str]]:
    """The hash of each row here, and of each row that a seal lists and that is outside the dates asked for."""
    since, until = manifest["since"], manifest["until"]

    def is_inside(row: Dict[str, Any]) -> bool:
        return (since is None or row["created_at"] >= since) and row["created_at"] < until

    here: Dict[int, Optional[str]] = {}
    for row in lines(folder, "rows.jsonl"):
        if not is_inside(row) or row["workspace_id"] != manifest["workspace_id"]:
            found.problem(f"row {row['id']}: it is not of the dates or the workspace of this export")
        here[row["id"]] = check_row(row, found)
    outside: Dict[int, str] = {}
    for row in lines(folder, "outside.jsonl"):
        if is_inside(row):
            found.problem(f"row {row['id']}: it is of the dates of this export and was left out")
        outside[row["id"]] = row_hash(row)
    return here, outside


def check_spreadsheet(folder: Path, found: Findings) -> None:
    """Whether rows.csv, which people read, says what rows.jsonl does, which is what is checked."""
    csv.field_size_limit(1 << 30)
    with (folder / "rows.csv").open(encoding="utf-8-sig", newline="") as file:
        for cells, row in zip_longest(csv.DictReader(file), lines(folder, "rows.jsonl")):
            if cells is None or row is None:
                found.problem("rows.csv does not have the rows of rows.jsonl")
                return
            alike = all(cells[name] == cell(row[name]) for name in SAID_ALIKE)
            if not alike or json.loads(cells["details"]) != (row["details"] or {}):
                found.problem(f"row {row['id']}: rows.csv does not say what rows.jsonl does")


def cell(value: Any) -> str:
    """As the spreadsheet has it: a word that it could take for a formula has a quote before it."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return "" if value is None else str(value)


class Gone:
    """The row numbers that receipts say were removed when they were too old to keep."""

    def __init__(self, folder: Path, found: Findings) -> None:
        self.receipts = [receipt for receipt in lines(folder, "receipts.jsonl") if receipt["kind"] == "rows_expired"]
        for receipt in self.receipts:
            if receipt["body"]["rows"] != sum(last - first + 1 for first, last in receipt["body"]["ids"]):
                found.problem(f"receipt {receipt['id']}: it names more rows, or fewer, than it says")
        self.ranges = sorted((first, last) for receipt in self.receipts for first, last in receipt["body"]["ids"])

    def __contains__(self, row_id: int) -> bool:
        at = bisect_right(self.ranges, (row_id, float("inf"))) - 1
        return at >= 0 and self.ranges[at][0] <= row_id <= self.ranges[at][1]


def check_seals(folder: Path, here: Dict[int, Optional[str]], outside: Dict[int, str], found: Findings) -> Dict[int, str]:
    """The hash of each seal, once the chain and the rows it lists agree. Takes the rows that a seal lists from ``here``."""
    expired = Gone(folder, found)
    seals: Dict[int, str] = {}
    before: Optional[Dict[str, Any]] = None
    for seal in lines(folder, "seals.jsonl"):
        number = seal["number"]
        found.counts["seals"] += 1
        found.counts["seals without a signature"] += seal["signature"] is None
        if before and (number != before["number"] + 1 or seal["previous_hash"] != before["hash"]):
            found.problem(f"seal {number}: it does not follow seal {before['number']}")
        if seal["hash"] != seal_hash(seal):
            found.problem(f"seal {number}: it was changed")
        listed = [(row_id, said, signed) for row_id, said, signed in seal["listed"]]
        if seal["rows"] != len(listed) or seal["rows_hash"] != rows_hash(listed):
            found.problem(f"seal {number}: its list of rows was changed")
        for row_id, said, signed in listed:
            check_listed(row_id, said, number, (here, outside, expired), found)
            if not signed and seal["signature"] is not None and not seal["before_signing"]:
                found.problem(f"row {row_id}: it was written without a signature after signing had begun")
        seals[number], before = seal["hash"], seal
    if before and before["signature"] is not None and any(receipt["signature"] is None for receipt in expired.receipts):
        found.problem("a receipt for rows that expired has no signature, and the seals have one")
    return seals


def check_listed(row_id: int, said: str, number: int, known: Tuple[Dict, Dict, Gone], found: Findings) -> None:
    here, outside, expired = known
    if row_id in here:
        found.counts["rows that a seal lists"] += 1
        is_good = here.pop(row_id) == said
    elif row_id in outside:
        is_good = outside[row_id] == said
    elif row_id in expired:
        found.on_trust["rows that had expired"] += 1
        return
    else:
        found.problem(f"row {row_id}: seal {number} lists it, and it is missing")
        return
    if not is_good:
        found.problem(f"row {row_id}: it is not the row that seal {number} lists")


def check_anchor(folder: Path, manifest: Dict[str, Any], seals: Dict[int, str], found: Findings) -> None:
    anchor = json.loads((folder / "anchor.json").read_text(encoding="utf-8"))
    for chain in anchor["chains"]:
        if chain["workspace_id"] != manifest["workspace_id"]:
            found.problem("the anchor is of another workspace")
        elif seals and max(seals) > chain["number"]:
            found.problem("there are seals after the one that the anchor names")
        elif seals.get(chain["number"], chain["hash"]) != chain["hash"]:
            found.problem(f"seal {chain['number']}: it is not the one that the anchor names")


def check(folder: Path) -> Findings:
    found = Findings()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != EXPORT_VERSION:
        raise ValueError(f"this script reads {EXPORT_VERSION}")
    check_files(folder, manifest, found)
    here, outside = read_rows(folder, manifest, found)
    check_spreadsheet(folder, found)
    if len(here) != manifest["rows"]:
        found.problem(f"there are {len(here)} rows, and the manifest says {manifest['rows']}")
    seals = check_seals(folder, here, outside, found)
    not_sealed = set(here)  # what no seal took
    found.on_trust["rows not sealed yet"] = len(not_sealed)
    if not_sealed != set(manifest["not_sealed_yet"]):
        found.problem("a row is in no seal, and the manifest does not say so")
    check_anchor(folder, manifest, seals, found)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if not report["intact"]:
        found.problem(f"the install's own check of the whole log found problems: {report['problem_counts']}")
    return found


def main(argv: List[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent
    try:
        found = check(folder)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, csv.Error) as error:
        print(f"could not check: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    say(found)
    return 1 if found.problems else 0


def say(found: Findings) -> None:
    for name, count in sorted(found.counts.items()):
        print(f"{count:>8}  {name}")
    if any(found.on_trust.values()):
        print("Taken on trust, because only the install's key can tell:")
        for name, count in sorted(found.on_trust.items()):
            print(f"{count:>8}  {name}")
    for said in found.problems[:MOST_SHOWN]:
        print(f"PROBLEM  {said}")
    if len(found.problems) > MOST_SHOWN:
        print(f"PROBLEM  and {len(found.problems) - MOST_SHOWN} more")
    print("Something does not agree." if found.problems else
          "Everything agrees. Whether the install made this export, only its key can tell: see README.txt.")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
