"""PRD-313 US-206: is the audit log what was written? (§4.6)

``check_chain`` reads one workspace's rows, their seals and their receipts, and lists what does not agree. What an
erasure emptied and what retention removed is counted and not reported, because each left a signed word of its own.
It never repairs anything.

A seal vouches for its rows: it holds the hash of each. So a row signed by a key that is gone still checks, as long
as the seal's key is known.

A chain may start with seals from before there was a key. Its first signed seal holds them, and with them the word of
every receipt and mark was signed (``audit_sealing``). So once a chain has a signed seal, nothing unsigned is taken
for the app's own after it, and no date is relied on: whoever has the database can write any date.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from core.workspaces.audit_canonical import row_hash, rows_hash, seal_hash
from core.workspaces.audit_receipts import ROWS_EXPIRED, SEALS_EXPIRED, WORKSPACE_CLOSED, AuditReceipt, is_genuine
from core.workspaces.audit_seals import AuditSeal, in_chain
from core.workspaces.audit_signing import ALTERED, KEY_UNKNOWN, NOT_SIGNED, PARTS, Key, check, is_signed_by, known_keys
from services.audit_anchor import GONE, REPLACED, NotAnAnchor, against, read_anchor
from services.audit_sealing import signing_is_new

MISSING = "missing"
SEAL_ALTERED, SEAL_MISSING, SEAL_NOT_SIGNED = "seal_altered", "seal_missing", "seal_not_signed"
SEAL_KEY_UNKNOWN, RECEIPT_KEY_UNKNOWN = "seal_key_unknown", "receipt_key_unknown"
CLOSED_BUT_HERE = "workspace_closed_but_here"
ANCHOR_ALTERED, ANCHORED_SEAL_GONE = "anchor_altered", "anchored_seal_gone"
MAX_LISTED = 500
CHECKS_AT_ONCE = 4  # in the whole install: each holds a connection for as long as it reads
_ROWS_AT_ONCE = 5000
_LOCK_NAMESPACE, _PLACES_NAMESPACE = 313206, 313207
_CHAINS = text("SELECT workspace_id FROM audit_seals UNION SELECT workspace_id FROM audit_logs "
               "UNION SELECT r.workspace_id FROM audit_receipts r JOIN workspaces w ON w.id = r.workspace_id WHERE r.kind = :closed")
_IS_HERE = text("SELECT 1 FROM workspaces WHERE id = CAST(:ws AS uuid)")
_SEALED_ROWS = text("""
    SELECT s.seal_id, s.row_id, s.row_hash, s.signed, a.* FROM audit_seal_rows s LEFT JOIN audit_logs a ON a.id = s.row_id
    WHERE s.seal_id = ANY(CAST(:seals AS bigint[])) ORDER BY s.seal_id, s.row_id
""")
_UNSEALED_ROWS = text("""
    SELECT a.* FROM audit_logs a
    WHERE (a.workspace_id = CAST(:ws AS uuid) OR (CAST(:ws AS uuid) IS NULL AND a.workspace_id IS NULL))
      AND NOT EXISTS (SELECT 1 FROM audit_seal_rows s WHERE s.row_id = a.id)
""")


class CheckRunning(RuntimeError):
    """One check of a workspace's log at a time, and few in all: each reads the whole of one."""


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
    return sorted((str(each) if each else None for each in db.execute(_CHAINS, {"closed": WORKSPACE_CLOSED}).scalars()), key=lambda each: each or "")


def check_chain(db: Session, workspace_id: Optional[Any], anchor: Optional[Mapping[str, Any]] = None) -> Report:
    """What is wrong with the workspace's log. ``db`` is a ``snapshot``. Raises ``CheckRunning``, or ``NotAnAnchor``
    for an ``anchor`` that is none or that does not name this workspace."""
    said = str(workspace_id) if workspace_id is not None else None
    _take_a_place(db, said)
    keys = known_keys()
    report = Report(said, signing=bool(keys))
    if anchor is not None:
        _check_anchor(db, anchor, keys, report)
    _Chain(db, said, keys, report).check()
    return report


def _take_a_place(db: Session, said: Optional[str]) -> None:
    """Until ``db``'s transaction ends."""
    if not db.execute(text("SELECT pg_try_advisory_xact_lock(:space, hashtext(:chain))"),
                      {"space": _LOCK_NAMESPACE, "chain": said or ""}).scalar():
        raise CheckRunning("this workspace's audit log is being checked already")
    take = text("SELECT pg_try_advisory_xact_lock(:space, :place)")
    if not any(db.execute(take, {"space": _PLACES_NAMESPACE, "place": place}).scalar() for place in range(CHECKS_AT_ONCE)):
        raise CheckRunning("other audit logs are being checked; try again in a minute")


def _check_anchor(db: Session, anchor: Mapping[str, Any], keys: Mapping[str, Key], report: Report) -> None:
    state = read_anchor(anchor, keys)
    named = [chain for chain in anchor["chains"] if chain["workspace_id"] == report.workspace_id]
    if not named:
        raise NotAnAnchor("the anchor does not name this workspace")
    became = against(db, named[0], keys, anchor_is_signed=state != NOT_SIGNED)
    report.anchor = {"signature": state, "made_at": anchor.get("made_at"), "number": named[0]["number"], "seal": became}
    if state == ALTERED:  # what it says proves nothing, either way
        report.problem(ANCHOR_ALTERED)
    elif became in (GONE, REPLACED):
        report.problem(ANCHORED_SEAL_GONE, seal=named[0]["number"], became=became)


class _Chain:
    def __init__(self, db: Session, workspace_id: Optional[str], keys: Mapping[str, Key], report: Report) -> None:
        self.db, self.workspace_id, self.keys, self.report = db, workspace_id, keys, report
        self.signed_from: Optional[int] = self._seals().filter(AuditSeal.signature.isnot(None)).with_entities(
            func.min(AuditSeal.number)).scalar()
        self.may_be_unsigned = not keys or signing_is_new(db, report.checked_at)
        self.mine = (AuditReceipt.workspace_id.is_(None) if workspace_id is None else AuditReceipt.workspace_id == workspace_id)
        receipts = db.query(AuditReceipt).filter(self.mine, AuditReceipt.kind.in_((ROWS_EXPIRED, SEALS_EXPIRED))).all()
        self.receipts = [receipt for receipt in receipts if self._is_the_apps(receipt)]
        self.start = max((each for each in map(seals_gone, self.receipts) if each), default=None)
        self.no_start = self.start is None and any(r.kind == SEALS_EXPIRED for r in receipts)
        self.expired = ExpiredRows(self.receipts)

    def _seals(self) -> Any:
        return self.db.query(AuditSeal).filter(in_chain(self.workspace_id))

    def _is_the_apps(self, receipt: AuditReceipt) -> bool:
        """One whose key is not here is reported once, and taken at its word, so that its rows are not all missing."""
        if receipt.signature is None:
            return self.signed_from is None
        if receipt.key_id not in self.keys:
            self.report.problem(RECEIPT_KEY_UNKNOWN, receipt=str(receipt.id), key_id=receipt.key_id)
            return True
        return is_genuine(receipt, self.keys)

    def check(self) -> None:
        number, before = self.start or (0, None)
        if self.no_start:
            first = self._seals().with_entities(func.min(AuditSeal.number)).scalar()
            self.report.problem(SEAL_MISSING, before_seal=first)
            number, before = (first or 1) - 1, None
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
        self._check_it_was_not_closed()

    def _check_it_was_not_closed(self) -> None:
        """The daily tidying takes the log of a workspace that is gone from the database. A workspace that is back has
        lost what was in it, and the receipt for that would explain the loss."""
        closed = self.db.query(AuditReceipt).filter(self.mine, AuditReceipt.kind == WORKSPACE_CLOSED).all()
        if any(map(self._is_the_apps, closed)) and self.db.execute(_IS_HERE, {"ws": self.workspace_id}).first():
            self.report.problem(CLOSED_BUT_HERE)

    def _some_at_a_time(self) -> Iterator[List[AuditSeal]]:
        """The seals in order, in groups that have no more rows than can be read at once."""
        some: List[AuditSeal] = []
        for seal in self._seals().order_by(AuditSeal.number).yield_per(1000):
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
        elif seal.previous_hash != before and not (self.no_start and before is None):
            self.report.problem(SEAL_ALTERED, seal=seal.number, why="it does not follow the seal before it")
        if seal.hash != seal_hash({column.name: getattr(seal, column.name) for column in AuditSeal.__table__.columns}):
            self.report.problem(SEAL_ALTERED, seal=seal.number, why="its hash is not the hash of what it says")
        elif seal.signature is None:
            self.report.seals["not_signed"] += 1
            if not self.may_be_unsigned if self.signed_from is None else seal.number > self.signed_from:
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
            if row["row_id"] in self.expired:
                self.report.rows["expired"] += 1
            else:
                self.report.problem(MISSING, row=row["row_id"], seal=seal.number)
            return
        self._count(row)
        kind = _wrong(row, seal, seal_is_good, self.keys, chain_is_signed=self.signed_from is not None)
        if kind:
            self.report.problem(kind, row=row["id"], seal=seal.number)
        elif not row["signed"]:
            self.report.rows["not_signed"] += 1

    def _check_unsealed_rows(self) -> None:
        for row in self.db.execute(_UNSEALED_ROWS, {"ws": self.workspace_id},
                                   execution_options={"yield_per": 1000}).mappings():
            self._count(row)
            self.report.rows["not_sealed_yet"] += 1
            self.report.oldest_unsealed = min(self.report.oldest_unsealed or row["created_at"], row["created_at"])
            kind = check(row, self.keys)
            if kind == NOT_SIGNED and self.may_be_unsigned:
                self.report.rows["not_signed"] += 1
            elif kind in (NOT_SIGNED, ALTERED, KEY_UNKNOWN):
                self.report.problem(kind, row=row["id"])

    def _count(self, row: Mapping[str, Any]) -> None:
        self.report.rows["checked"] += 1
        self.report.rows["erased"] += 1 if any(row[f"{part}_erased"] for part in PARTS) else 0


def _wrong(row: Mapping[str, Any], seal: AuditSeal, seal_is_good: bool, keys: Mapping[str, Key], *,
           chain_is_signed: bool) -> Optional[str]:
    """What is wrong with a row that a seal lists, if anything."""
    kind = check(row, keys)
    emptied = [part for part in PARTS if row[f"{part}_erased"]]
    if kind == ALTERED or row_hash(row) != row["row_hash"]:
        return ALTERED
    if chain_is_signed and any(row[f"{part}_mark"] is None for part in emptied):
        return ALTERED  # each got a mark when it was emptied, or when signing began
    if kind == NOT_SIGNED:
        if row["signed"]:
            return ALTERED  # its signature was taken away
        return None if seal.signature is None or seal.before_signing else NOT_SIGNED
    if kind == KEY_UNKNOWN and (emptied or not seal_is_good):
        return KEY_UNKNOWN
    return None


def _rows_gone(receipt: AuditReceipt) -> List[Tuple[int, int]]:
    """What the receipt says. One without a signature can be anything that somebody wrote."""
    ids = receipt.body.get("ids") if isinstance(receipt.body, Mapping) else None
    return [(each[0], each[1]) for each in ids or () if isinstance(each, list) and len(each) == 2
            and all(isinstance(end, int) for end in each)] if isinstance(ids, list) else []


def seals_gone(receipt: AuditReceipt) -> Optional[Tuple[int, str]]:
    """The number and hash that the first seal should follow, if the receipt says so."""
    if receipt.kind != SEALS_EXPIRED or not isinstance(receipt.body, Mapping):
        return None
    through, said = receipt.body.get("through"), receipt.body.get("hash")
    return (through, said) if isinstance(through, int) and isinstance(said, str) else None


class ExpiredRows:
    """The row numbers that some receipts say have expired."""

    def __init__(self, receipts: Iterable[AuditReceipt]) -> None:
        self.ranges = sorted(each for receipt in receipts if receipt.kind == ROWS_EXPIRED for each in _rows_gone(receipt))

    def __contains__(self, row_id: int) -> bool:
        at = bisect_right(self.ranges, (row_id, float("inf"))) - 1
        return at >= 0 and self.ranges[at][0] <= row_id <= self.ranges[at][1]


__all__ = ["ANCHORED_SEAL_GONE", "ANCHOR_ALTERED", "CLOSED_BUT_HERE", "MAX_LISTED", "MISSING", "RECEIPT_KEY_UNKNOWN", "SEAL_ALTERED", "SEAL_KEY_UNKNOWN",
           "SEAL_MISSING", "SEAL_NOT_SIGNED", "CheckRunning", "ExpiredRows", "Report", "chains", "check_chain", "seals_gone", "snapshot"]
