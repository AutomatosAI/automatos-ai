"""PRD-313 US-401: the feed, sealed audit rows in the order they were sealed, for a customer's own monitoring (§4.10).

A reader asks for what comes after its cursor, and keeps the cursor that comes with the rows. A cursor names a seal and
how far into it the reader got: never a time or a row's number alone, because a row that a slow transaction saved late
has an old time and a low number, and goes into a later seal. Seals of a chain are numbered in the order they are saved,
and one never gets more rows. So whoever goes on from a cursor misses nothing and gets nothing twice.

The cursor also holds the start of the seal's hash. After a database was put back to an older copy, the same number can
be another seal, and the reader is told so instead of silently missing rows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.workspaces.audit import AuditLog
from core.workspaces.audit_receipts import ROWS_EXPIRED, SEALS_EXPIRED, AuditReceipt, is_genuine
from core.workspaces.audit_seals import NO_WORKSPACE, AuditSeal, in_chain
from core.workspaces.audit_signing import known_keys
from services.audit_check import ExpiredRows, seals_gone
from services.audit_export import as_kept, receipt_as_kept
from services.audit_sealing import last_seal

MOST_ROWS = 1000
_MOST_TEXT = 4_000_000  # of the rows of one page: their details can be long
_MOST_NAMED = 100  # of the rows that are missing with no receipt
_BIGGEST = 2 ** 31 - 1
_END = "end"
_HASH_PART = 16
_CURSOR = re.compile(rf"([0-9]{{1,10}})\.([0-9]{{1,10}}|{_END})\.([0-9a-f]{{{_HASH_PART}}})")
_LISTED = text("""
    SELECT s.number, s.hash, r.row_id, r.row_hash FROM audit_seals s JOIN audit_seal_rows r ON r.seal_id = s.id
    WHERE coalesce(s.workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) AND s.number >= :seal
      AND (s.number > :seal OR r.row_id > :row)
    ORDER BY s.number, r.row_id LIMIT :size
""")
_LONG = text("SELECT id, octet_length(CAST(details AS text)) FROM audit_logs WHERE id = ANY(CAST(:ids AS integer[]))")


class NotACursor(ValueError):
    """What was given is not a cursor of this feed."""


class AnotherLog(ValueError):
    """The cursor is of a log that is not this one any more."""


@dataclass(frozen=True)
class Cursor:
    """Every row up to ``row`` in this seal was read, or with None all of the seal's rows."""

    seal: int
    row: Optional[int]
    seal_hash: str

    def __str__(self) -> str:
        return f"{self.seal}.{_END if self.row is None else self.row}.{self.seal_hash[:_HASH_PART]}"

    @classmethod
    def read(cls, given: str) -> "Cursor":
        found = _CURSOR.fullmatch(given)
        if found is None:
            raise NotACursor("this is not a cursor that the feed gave")
        seal, row = int(found[1]), None if found[2] == _END else int(found[2])
        if max(seal, row or 0) > _BIGGEST:
            raise NotACursor("this is not a cursor that the feed gave")
        return cls(seal, row, found[3])


@dataclass(frozen=True)
class Page:
    rows: List[Dict[str, Any]]
    next: Optional[Cursor]
    more: bool
    removed: Optional[Dict[str, Any]]
    missing: Optional[Dict[str, Any]]

    def as_dict(self) -> Dict[str, Any]:
        return {"rows": self.rows, "next": str(self.next) if self.next else None, "more": self.more,
                "removed": self.removed, "missing": self.missing}


def read_feed(db: Session, workspace_id: Optional[Any], after: Optional[Cursor], limit: int) -> Page:
    """What comes after the cursor, or the oldest there is without one. With None, the rows that have no workspace.
    ``db`` is a ``snapshot``, so that nothing is sealed or removed while this looks. A page is full once it has gone
    over ``limit`` places or has much text, so it can have fewer rows, or none, and ``more`` still says to go on."""
    last = last_seal(db, workspace_id)
    if after is not None:
        _require_same_log(db, workspace_id, after, last)
    if last is None:
        return Page([], None, False, None, None)
    first = 1 if after is None else after.seal if after.row is not None else after.seal + 1
    found = db.execute(_LISTED, {"ws": str(workspace_id or NO_WORKSPACE), "none": NO_WORKSPACE, "size": limit + 1, "seal": first,
                                 "row": after.row if after and after.row is not None else 0}).all()
    taken = _that_fit(db, found[:limit])
    listed, more = found[:taken], len(found) > taken
    if more:
        end = Cursor(listed[-1].number, listed[-1].row_id if found[taken].number == listed[-1].number else None, listed[-1].hash)
    else:
        end = Cursor(last["number"], None, last["hash"])
    rows = _rows(db, workspace_id, listed)
    gone = [each.row_id for each in listed if each.row_id not in rows]
    removed, missing = _Gone(db, workspace_id).say(first, end.seal, gone)
    return Page([{"cursor": str(Cursor(each.number, each.row_id, each.hash)), "seal": each.number, "row_hash": each.row_hash,
                  **as_kept(rows[each.row_id])} for each in listed if each.row_id in rows], end, more, removed, missing)


def _that_fit(db: Session, listed: Sequence[Any]) -> int:
    """How many of these fit in one page: one at least."""
    long = dict(row._tuple() for row in db.execute(_LONG, {"ids": [each.row_id for each in listed]}))
    total = 0
    for at, each in enumerate(listed):
        total += long.get(each.row_id, 0)
        if at and total > _MOST_TEXT:
            return at
    return len(listed)


def _rows(db: Session, workspace_id: Optional[Any], listed: Sequence[Any]) -> Dict[int, AuditLog]:
    """By the workspace too: a seal's list is no proof that a row is the workspace's own."""
    mine = AuditLog.workspace_id.is_(None) if workspace_id is None else AuditLog.workspace_id == workspace_id
    return {row.id: row for row in db.query(AuditLog).filter(AuditLog.id.in_([each.row_id for each in listed]), mine)}


def _require_same_log(db: Session, workspace_id: Optional[Any], after: Cursor, last: Optional[Mapping[str, Any]]) -> None:
    here = db.query(AuditSeal.hash).filter(in_chain(workspace_id), AuditSeal.number == after.seal).scalar()
    if last is None or after.seal > last["number"] or (here is not None and not here.startswith(after.seal_hash)):
        raise AnotherLog("this log is not the one the cursor is from. It may have been put back from a backup. Read it from "
                         "the start, without a cursor, and check it")


class _Gone:
    """What is not there any more, and which of it retention removed, as the receipts say. Of whole seals that went
    nobody can say any more how many rows they had."""

    def __init__(self, db: Session, workspace_id: Optional[Any]) -> None:
        self.db, self.workspace_id, self.keys = db, workspace_id, known_keys()
        self._seals = db.query(AuditSeal).filter(in_chain(workspace_id))

    def say(self, first: int, last: int, rows: Sequence[int]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Of the seals from ``first`` to ``last``, and of these rows: what was removed, and what is missing."""
        here = self._seals.filter(AuditSeal.number.between(first, last)).count() if last >= first else 0
        seals = max(last - first + 1, 0) - here
        if not seals and not rows:
            return None, None
        told = self._receipts([kind for kind, asked in ((SEALS_EXPIRED, seals), (ROWS_EXPIRED, rows)) if asked])
        through = max((end[0] for end in map(seals_gone, told) if end), default=0)
        expired_seals = min(seals, max(min(through, last) - first + 1, 0))
        of_rows = [(receipt, ExpiredRows([receipt])) for receipt in told if receipt.kind == ROWS_EXPIRED]
        expired: Set[int] = {row for row in rows if any(row in each for _, each in of_rows)}
        used = [each for each in told if each.kind == SEALS_EXPIRED and expired_seals]
        used += [receipt for receipt, each in of_rows if any(row in each for row in expired)]
        lost = [row for row in rows if row not in expired]
        removed = {"rows": None if expired_seals else len(expired), "seals": {"first": first, "last": first + expired_seals - 1} if expired_seals else None,
                   "receipts": [{**receipt_as_kept(each), "verified": self._is_genuine(each)} for each in used]}
        missing = {"rows": len(lost), "row_ids": lost[:_MOST_NAMED], "seals": seals - expired_seals}
        return (removed if expired or expired_seals else None), (missing if lost or seals > expired_seals else None)

    def _receipts(self, kinds: Sequence[str]) -> List[AuditReceipt]:
        """Those that are the app's own, as a check of the log takes them (``audit_check``)."""
        signed = self._seals.filter(AuditSeal.signature.isnot(None)).first() is not None
        mine = AuditReceipt.workspace_id.is_(None) if self.workspace_id is None else AuditReceipt.workspace_id == self.workspace_id
        found = self.db.query(AuditReceipt).filter(mine, AuditReceipt.kind.in_(kinds)).order_by(AuditReceipt.created_at, AuditReceipt.id)
        return [each for each in found if (not signed if each.signature is None else each.key_id not in self.keys or self._is_genuine(each))]

    def _is_genuine(self, receipt: AuditReceipt) -> bool:
        return is_genuine(receipt, self.keys)


__all__ = ["MOST_ROWS", "AnotherLog", "Cursor", "NotACursor", "Page", "read_feed"]
