"""PRD-313 US-206: is the audit log what was written? (§4.6)

``check_chain`` reads one workspace's rows, their seals and their receipts, and lists what does not agree. What an
erasure emptied and what retention removed is counted and not reported, because each left a signed word of its own.
It never repairs anything.

A seal vouches for its rows: it holds the hash of each. So a row signed by a key that is gone still checks, as long
as the seal's key is known.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.workspaces.audit_canonical import row_hash, rows_hash, seal_hash
from core.workspaces.audit_receipts import ROWS_EXPIRED, SEALS_EXPIRED, AuditReceipt, is_genuine
from core.workspaces.audit_seals import AuditSeal
from core.workspaces.audit_signing import ALTERED, KEY_UNKNOWN, NOT_SIGNED, PARTS, Key, check, is_signed_by, known_keys
from services.audit_anchor import CLOSED, EXPIRED, GONE, HERE, REPLACED, NotAnAnchor, against, read_anchor
from services.audit_sealing import SIGNING_IS_NEW, signing_is_new

MISSING = "missing"
SEAL_ALTERED, SEAL_MISSING, SEAL_NOT_SIGNED = "seal_altered", "seal_missing", "seal_not_signed"
SEAL_KEY_UNKNOWN, ANCHOR_ALTERED, ANCHORED_SEAL_GONE = "seal_key_unknown", "anchor_altered", "anchored_seal_gone"
MAX_LISTED = 500
_ROWS_AT_ONCE = 5000
_LOCK_NAMESPACE = 313206
_CHAINS = text("SELECT workspace_id FROM audit_seals UNION SELECT workspace_id FROM audit_logs")
_SEALED_ROWS = text("""
    SELECT s.seal_id, s.row_id, s.row_hash, s.signed, a.* FROM audit_seal_rows s LEFT JOIN audit_logs a ON a.id = s.row_id
    WHERE s.seal_id = ANY(CAST(:seals AS bigint[])) ORDER BY s.seal_id, s.row_id
""")
_UNSEALED_ROWS = text("""
    SELECT a.* FROM audit_logs a WHERE a.workspace_id IS NOT DISTINCT FROM CAST(:ws AS uuid)
      AND NOT EXISTS (SELECT 1 FROM audit_seal_rows s WHERE s.row_id = a.id)
""")


class CheckRunning(RuntimeError):
    """One check of a workspace's log at a time: each reads all of it."""


@dataclass
class Report:
    workspace_id: Optional[str]
    signing: bool  # whether a key is set here
    rows: Counter = field(default_factory=Counter)
    seals: Counter = field(default_factory=Counter)
    found: Counter = field(default_factory=Counter)  # how many problems of each kind
    problems: List[Dict[str, Any]] = field(default_factory=list)  # the first of them
    last_seal: Optional[Dict[str, Any]] = None
    oldest_unsealed: Optional[datetime] = None
    anchor: Optional[Dict[str, Any]] = None
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def problem(self, kind: str, **where: Any) -> None:
        self.found[kind] += 1
        if len(self.problems) < MAX_LISTED:
            self.problems.append({"kind": kind, **where})

    def as_dict(self) -> Dict[str, Any]:
        return {
            "workspace_id": self.workspace_id, "checked_at": self.checked_at.isoformat(), "intact": not self.found,
            "signing": self.signing,
            "rows": {name: self.rows[name] for name in ("checked", "erased", "expired", "not_signed", "not_sealed_yet")},
            "seals": {name: self.seals[name] for name in ("checked", "not_signed")},
            "last_seal": self.last_seal,
            "oldest_unsealed": self.oldest_unsealed.isoformat() if self.oldest_unsealed else None,
            "problem_counts": dict(self.found), "problems": self.problems, "anchor": self.anchor,
        }


@contextmanager
def snapshot() -> Iterator[Session]:
    """A session that sees the log as it is at one moment, whatever is sealed or removed meanwhile."""
    from core.database.database import engine

    with engine.connect().execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True) as conn:
        with Session(bind=conn) as session:
            yield session


def chains(db: Session) -> List[Optional[str]]:
    """The workspaces that have a row or a seal, and None for the rows that have no workspace."""
    return sorted((str(each) if each else None for each in db.execute(_CHAINS).scalars()), key=lambda each: each or "")


def check_chain(db: Session, workspace_id: Optional[Any], anchor: Optional[Mapping[str, Any]] = None) -> Report:
    """What is wrong with the workspace's log. ``db`` is a ``snapshot``. Raises ``CheckRunning``, or ``NotAnAnchor``
    for an ``anchor`` that is none or that does not name this workspace."""
    said = str(workspace_id) if workspace_id is not None else None
    if not db.execute(text("SELECT pg_try_advisory_xact_lock(:space, hashtext(:chain))"),
                      {"space": _LOCK_NAMESPACE, "chain": said or ""}).scalar():
        raise CheckRunning("this workspace's audit log is being checked already")
    keys = known_keys()
    report = Report(said, signing=bool(keys))
    if anchor is not None:
        _check_anchor(db, anchor, keys, report)
    _Chain(db, said, keys, report).check()
    return report


def _check_anchor(db: Session, anchor: Mapping[str, Any], keys: Mapping[str, Key], report: Report) -> None:
    state = read_anchor(anchor, keys)
    named = [chain for chain in anchor["chains"] if chain["workspace_id"] == report.workspace_id]
    if not named:
        raise NotAnAnchor("the anchor does not name this workspace")
    became = against(db, named[0], keys)
    report.anchor = {"signature": state, "made_at": anchor.get("made_at"), "number": named[0]["number"], "seal": became}
    if state == ALTERED:  # what it says proves nothing, either way
        report.problem(ANCHOR_ALTERED)
    elif became in (GONE, REPLACED):
        report.problem(ANCHORED_SEAL_GONE, seal=named[0]["number"], became=became)


class _Chain:
    def __init__(self, db: Session, workspace_id: Optional[str], keys: Mapping[str, Key], report: Report) -> None:
        self.db, self.workspace_id, self.keys, self.report = db, workspace_id, keys, report
        self.first_signed = db.execute(text("SELECT min(created_at) FROM audit_seals WHERE signature IS NOT NULL")).scalar()
        receipts = self._theirs(AuditReceipt).filter(AuditReceipt.kind.in_((ROWS_EXPIRED, SEALS_EXPIRED))).all()
        self.start = next((r for r in receipts if r.kind == SEALS_EXPIRED), None)
        self.expired = _Ranges(r for r in receipts if r.kind == ROWS_EXPIRED and is_genuine(r, keys))
        # An install with no key cannot sign a receipt. It accounts for the rows of seals that have no signature.
        self.expired_unsigned = _Ranges(r for r in receipts if r.kind == ROWS_EXPIRED and r.signature is None)

    def _theirs(self, model: Any) -> Any:
        mine = model.workspace_id.is_(None) if self.workspace_id is None else model.workspace_id == self.workspace_id
        return self.db.query(model).filter(mine)

    def check(self) -> None:
        number, before = self._starts_after()
        last: Optional[AuditSeal] = None
        for some in self._some_at_a_time():
            for seal in some:
                self._check_seal(seal, number, before)
                last, number, before = seal, seal.number, seal.hash
            self._check_sealed_rows(some)
        if last is not None:
            self.report.last_seal = {"number": last.number, "hash": last.hash,
                                     "sealed_at": last.created_at.astimezone(timezone.utc).isoformat()}
        elif self.start is not None:  # the newest seal is never removed
            self.report.problem(SEAL_MISSING, seal=number + 1)
        self._check_unsealed_rows()

    def _starts_after(self) -> Tuple[int, Optional[str]]:
        """The number and hash that the first seal should follow."""
        if self.start is None:
            return 0, None
        if self.start.signature is None or not is_genuine(self.start, self.keys):
            first = self._theirs(AuditSeal).order_by(AuditSeal.number).first()
            if first is None or first.signature is not None:
                self.report.problem(SEAL_MISSING, before_seal=first.number if first else None)
        return self.start.body["through"], self.start.body["hash"]

    def _some_at_a_time(self) -> Iterator[List[AuditSeal]]:
        """The seals in order, in groups that have no more rows than can be read at once."""
        some: List[AuditSeal] = []
        for seal in self._theirs(AuditSeal).order_by(AuditSeal.number).yield_per(1000):
            if some and sum(each.rows for each in some) + seal.rows > _ROWS_AT_ONCE:
                yield some
                some = []
            some.append(seal)
        if some:
            yield some

    def _check_seal(self, seal: AuditSeal, number: int, before: Optional[str]) -> None:
        self.report.seals["checked"] += 1
        if seal.number != number + 1:
            self.report.problem(SEAL_MISSING, seal=number + 1, through=seal.number - 1)
        elif seal.previous_hash != before:
            self.report.problem(SEAL_ALTERED, seal=seal.number, why="it does not follow the seal before it")
        if seal.hash != seal_hash({column.name: getattr(seal, column.name) for column in AuditSeal.__table__.columns}):
            self.report.problem(SEAL_ALTERED, seal=seal.number, why="its hash is not the hash of what it says")
        elif seal.signature is None:
            self.report.seals["not_signed"] += 1
            if self.first_signed is not None and seal.created_at - self.first_signed >= SIGNING_IS_NEW:
                self.report.problem(SEAL_NOT_SIGNED, seal=seal.number)
        elif seal.key_id not in self.keys:
            self.report.problem(SEAL_KEY_UNKNOWN, seal=seal.number, key_id=seal.key_id)
        elif not self._is_signed(seal):
            self.report.problem(SEAL_ALTERED, seal=seal.number, why="its signature is not good")

    def _is_signed(self, seal: AuditSeal) -> bool:
        return is_signed_by(self.keys, seal.key_id, seal.hash, seal.signature)

    def _check_sealed_rows(self, seals: Sequence[AuditSeal]) -> None:
        listed: Dict[int, List[Tuple[int, str, bool]]] = {seal.id: [] for seal in seals}
        by_id = {seal.id: (seal, self._is_signed(seal)) for seal in seals}
        for row in self.db.execute(_SEALED_ROWS, {"seals": list(listed)}, execution_options={"yield_per": 500}).mappings():
            listed[row["seal_id"]].append((row["row_id"], row["row_hash"], row["signed"]))
            self._check_sealed_row(row, *by_id[row["seal_id"]])
        for seal in seals:
            if seal.rows != len(listed[seal.id]) or seal.rows_hash != rows_hash(listed[seal.id]):
                self.report.problem(SEAL_ALTERED, seal=seal.number, why="its list of rows is not the one it was made with")

    def _check_sealed_row(self, row: Mapping[str, Any], seal: AuditSeal, seal_is_good: bool) -> None:
        if row["id"] is None:
            if row["row_id"] in self.expired or (seal.signature is None and row["row_id"] in self.expired_unsigned):
                self.report.rows["expired"] += 1
            else:
                self.report.problem(MISSING, row=row["row_id"], seal=seal.number)
            return
        self._count(row)
        kind = _wrong(row, seal, seal_is_good, self.keys)
        if kind:
            self.report.problem(kind, row=row["id"], seal=seal.number)
        elif not row["signed"]:
            self.report.rows["not_signed"] += 1

    def _check_unsealed_rows(self) -> None:
        may_be_from_before = not self.keys or signing_is_new(self.db, self.report.checked_at)
        for row in self.db.execute(_UNSEALED_ROWS, {"ws": self.workspace_id},
                                   execution_options={"yield_per": 1000}).mappings():
            self._count(row)
            self.report.rows["not_sealed_yet"] += 1
            self.report.oldest_unsealed = min(self.report.oldest_unsealed or row["created_at"], row["created_at"])
            kind = check(row, self.keys)
            if kind == NOT_SIGNED and may_be_from_before:
                self.report.rows["not_signed"] += 1
            elif kind in (NOT_SIGNED, ALTERED, KEY_UNKNOWN):
                self.report.problem(kind, row=row["id"])

    def _count(self, row: Mapping[str, Any]) -> None:
        self.report.rows["checked"] += 1
        self.report.rows["erased"] += 1 if any(row[f"{part}_erased"] for part in PARTS) else 0


def _wrong(row: Mapping[str, Any], seal: AuditSeal, seal_is_good: bool, keys: Mapping[str, Key]) -> Optional[str]:
    """What is wrong with a row that a seal lists, if anything."""
    kind = check(row, keys)
    emptied = [part for part in PARTS if row[f"{part}_erased"]]
    if kind == ALTERED or row_hash(row) != row["row_hash"]:
        return ALTERED
    if seal.signature is not None and any(row[f"{part}_mark"] is None for part in emptied):
        return ALTERED  # there was a key by then, so an erasure would have left a mark
    if kind == NOT_SIGNED:
        if row["signed"]:
            return ALTERED  # its signature was taken away
        return None if seal.signature is None or seal.before_signing else NOT_SIGNED
    if kind == KEY_UNKNOWN and (emptied or not seal_is_good):
        return KEY_UNKNOWN
    return None


class _Ranges:
    """The row numbers that some receipts say have expired."""

    def __init__(self, receipts: Iterable[AuditReceipt]) -> None:
        self.ranges = sorted(tuple(each) for receipt in receipts for each in receipt.body["ids"])

    def __contains__(self, row_id: int) -> bool:
        at = bisect_right(self.ranges, (row_id, float("inf"))) - 1
        return at >= 0 and self.ranges[at][0] <= row_id <= self.ranges[at][1]


__all__ = ["ANCHORED_SEAL_GONE", "ANCHOR_ALTERED", "MAX_LISTED", "MISSING", "SEAL_ALTERED", "SEAL_KEY_UNKNOWN",
           "SEAL_MISSING", "SEAL_NOT_SIGNED", "CheckRunning", "Report", "chains", "check_chain", "snapshot"]
