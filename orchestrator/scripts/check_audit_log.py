#!/usr/bin/env python3
"""PRD-313 US-206/207: check the audit log of every workspace, and save or use an anchor. For the install's operator.

    python -m scripts.check_audit_log                              # every workspace
    python -m scripts.check_audit_log --workspace <uuid>           # one
    python -m scripts.check_audit_log --anchor last-week.json      # and that nothing was cut off since
    python -m scripts.check_audit_log --save-anchor today.json     # keep the file somewhere else

Prints one line for each log with a problem, or everything as JSON with ``--json``. Changes nothing. Exits with 0
when every log is intact, 1 when one is not, and 2 when the check could not be made
or the anchor could not be saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def check(workspace: Optional[str], anchor: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The report of each log. A log that only the anchor names is checked too: its whole chain may be gone."""
    from services.audit_check import chains, check_chain, snapshot

    with snapshot() as db:
        named = {chain["workspace_id"] for chain in (anchor or {}).get("chains", [])}
        which = [workspace] if workspace else sorted({*chains(db), *named}, key=lambda each: each or "")
        return [check_chain(db, each, anchor if each in named else None).as_dict() for each in which]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the audit log (PRD-313).")
    parser.add_argument("--workspace", help="only this workspace's log")
    parser.add_argument("--anchor", type=Path, help="an anchor saved earlier")
    parser.add_argument("--save-anchor", type=Path, help="write the newest seal of every log to this new file")
    parser.add_argument("--json", action="store_true", help="print every report as JSON")
    given = parser.parse_args(argv)

    from services.audit_anchor import NotAnAnchor, make_anchor, read_anchor
    from services.audit_check import snapshot

    try:
        anchor = json.loads(given.anchor.read_text(encoding="utf-8")) if given.anchor else None
        if anchor is not None:
            read_anchor(anchor, {})  # refuses what is no anchor before anything is read
        reports = check(given.workspace, anchor)
        if given.save_anchor:
            with snapshot() as db, given.save_anchor.open("x", encoding="utf-8") as file:
                json.dump(make_anchor(db, every=True), file, indent=2)
    except (NotAnAnchor, OSError, ValueError) as error:
        print(f"could not check: {error}", file=sys.stderr)
        return 2
    if given.json:
        print(json.dumps(reports, indent=2))
    else:
        _say(reports)
    return 0 if all(report["intact"] for report in reports) else 1


def _say(reports: Sequence[Dict[str, Any]]) -> None:
    for report in reports:
        if report["problem_counts"]:
            print(f"{report['workspace_id'] or 'no workspace'}: {report['problem_counts']}")
            for problem in report["problems"][:20]:
                print("   ", json.dumps(problem))
    rows = sum(report["rows"]["checked"] for report in reports)
    wrong = sum(not report["intact"] for report in reports)
    print(f"{len(reports)} logs, {rows} rows checked: " + (f"{wrong} with problems" if wrong else "intact"))
    if not any(report["signing"] for report in reports):
        print("AUDIT_SIGNING_KEY is not set: seals show a missing row, and nothing shows a changed one for certain")


if __name__ == "__main__":
    sys.exit(main())
