#!/usr/bin/env python3
"""PRD-313 US-206/207: check the audit log of every workspace, and save or use an anchor. For the install's operator.

    python -m scripts.check_audit_log                              # every workspace
    python -m scripts.check_audit_log --workspace <uuid>           # one
    python -m scripts.check_audit_log --anchor last-week.json      # and that nothing was cut off since
    python -m scripts.check_audit_log --save-anchor today.json     # keep the file somewhere else
    python -m scripts.check_audit_log --export export.zip          # whether this install made an export, as it is

Prints one line for each log with a problem, or everything as JSON with ``--json``. Changes nothing. Exits with 0
when every log is intact, 1 when one is not, and 2 when a log could not be checked or the anchor could not be saved.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

INTACT, NOT_INTACT, NOT_CHECKED = 0, 1, 2


def check(workspace: Optional[str], anchor: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The report of each log, and what could not be checked. A log that only the anchor names is checked too: its
    whole chain may be gone. Each has a snapshot of its own, so that a long run does not hold the database back."""
    from services.audit_check import CheckRunning, chains, check_chain, snapshot

    named = {chain["workspace_id"] for chain in (anchor or {}).get("chains", [])}
    if workspace is None:
        with snapshot() as db:
            which: List[Optional[str]] = sorted({*chains(db), *named}, key=lambda each: each or "")
    else:
        which = [workspace]
    reports, not_checked = [], []
    for each in which:
        try:
            with snapshot() as db:
                reports.append(check_chain(db, each, anchor if each in named else None).as_dict())
        except CheckRunning as error:
            not_checked.append(f"{each or 'no workspace'}: {error}")
    if workspace is not None and anchor is not None and workspace not in named:
        not_checked.append(f"{workspace}: the anchor does not name it, so nothing says how far its log should reach")
    return reports, not_checked


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the audit log (PRD-313).")
    parser.add_argument("--workspace", type=lambda given: str(uuid.UUID(given)), help="only this workspace's log")
    parser.add_argument("--anchor", type=Path, help="an anchor saved earlier")
    parser.add_argument("--save-anchor", type=Path, help="write the newest seal of every log to this new file")
    parser.add_argument("--export", type=Path, help="only say whether this install made this export")
    parser.add_argument("--json", action="store_true", help="print every report as JSON")
    given = parser.parse_args(argv)
    try:
        return _run(given)
    except Exception:  # whatever it is, exit code 1 is only for a log that is not intact
        logging.getLogger(__name__).exception("could not check")
        return NOT_CHECKED


def _run(given: argparse.Namespace) -> int:
    if given.export:
        return _check_export(given.export)
    from services.audit_anchor import read_anchor

    anchor = None
    if given.anchor:
        anchor = json.loads(given.anchor.read_text(encoding="utf-8"))
        read_anchor(anchor, {})  # refuses what is no anchor before anything is read
    reports, not_checked = check(given.workspace, anchor)
    if given.json:
        print(json.dumps(reports, indent=2))
    else:
        _say(reports)
    for why in not_checked:
        print(f"not checked: {why}", file=sys.stderr)
    intact = all(report["intact"] for report in reports)
    if given.save_anchor:
        _save(given.save_anchor)
        if not intact:
            print("the anchor was saved, and it holds logs with the problems above", file=sys.stderr)
    return NOT_INTACT if not intact else NOT_CHECKED if not_checked else INTACT


def _check_export(path: Path) -> int:
    """One that has no signature, or one by a key that is not set here, cannot be told: that is not the same as changed."""
    from core.workspaces.audit_signing import KEY_UNKNOWN, NOT_SIGNED, known_keys
    from core.workspaces.audit_signing import INTACT as GOOD
    from services.audit_export import read_manifest

    signature, wrong = read_manifest(path, known_keys())
    print(f"signature: {signature}" + "".join(f"\nnot as exported: {name}" for name in wrong))
    if wrong or signature not in (GOOD, NOT_SIGNED, KEY_UNKNOWN):
        return NOT_INTACT
    return INTACT if signature == GOOD else NOT_CHECKED


def _save(path: Path) -> None:
    from services.audit_anchor import make_anchor
    from services.audit_check import snapshot

    with snapshot() as db:
        anchor = make_anchor(db, every=True)
    with path.open("x", encoding="utf-8") as file:  # never over an older one
        json.dump(anchor, file, indent=2)


def _say(reports: Sequence[Dict[str, Any]]) -> None:
    for report in reports:
        if report["problem_counts"]:
            print(f"{report['workspace_id'] or 'no workspace'}: {report['problem_counts']}")
            for problem in report["problems"][:20]:
                print("   ", json.dumps(problem))
    rows = sum(report["rows"]["checked"] for report in reports)
    wrong = sum(not report["intact"] for report in reports)
    print(f"{len(reports)} logs, {rows} rows checked: " + (f"{wrong} with problems" if wrong else "intact"))
    if reports and not any(report["signing"] for report in reports):
        print("AUDIT_SIGNING_KEY is not set: seals show a missing row, and nothing shows a changed one for certain")


if __name__ == "__main__":
    sys.exit(main())
