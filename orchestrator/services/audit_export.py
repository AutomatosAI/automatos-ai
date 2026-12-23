"""PRD-313 US-302: evidence to hand over, a zip file with a range of dates of one workspace's audit log (§4.9).

Whoever gets it can check it alone, with the script in it and nothing but Python. So it carries what the digests
need: each row's salts, the seals that list the rows, and of each other row in those seals the part that names
nobody. The signatures need the key, which never leaves the install. For them the export carries core's own check of
the whole log, and a manifest signed with the key, which core can check later (``read_manifest``).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import func, text
from sqlalchemy.orm import Session

import core.workspaces.audit_canonical as audit_canonical
from core.workspaces.audit import AuditLog
from core.workspaces.audit_canonical import FIXED, SEALED, canonical, moment, sha256
from core.workspaces.audit_receipts import ROWS_EXPIRED, SEALS_EXPIRED, AuditReceipt
from core.workspaces.audit_seals import AuditSeal, in_chain
from core.workspaces.audit_signing import ALTERED, INTACT, KEY_UNKNOWN, NOT_SIGNED, Key, is_signed_by, signature, signing_key
from services.audit_anchor import make_anchor
from services.audit_check import check_chain
from services.audit_view import Filters, matching, shown

EXPORT_VERSION = "automatos-audit-export-1"  # as scripts/check_audit_export.py has it
MAX_ROWS = 200_000
_AT_ONCE = 500
_BIGGEST_MANIFEST = 50_000_000
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_audit_export.py"
_CSV_COLUMNS = ("id", "created_at", "actor_type", "person", "agent", "user_id", "action", "resource_type", "resource_id",
                "resource_name", "details", "actor_erased", "content_erased", "ip_address", "user_agent")
_STUB = ("id", *FIXED, "actor_digest", "content_digest")
_LISTED = text("SELECT row_id, row_hash, signed FROM audit_seal_rows WHERE seal_id = :seal ORDER BY row_id")
_SEALS_OF = text("SELECT min(s.number), max(s.number) FROM audit_seal_rows r JOIN audit_seals s ON s.id = r.seal_id "
                 "WHERE r.row_id = ANY(CAST(:ids AS integer[]))")
_NOT_SEALED = text("SELECT i.id FROM unnest(CAST(:ids AS integer[])) AS i(id) "
                   "WHERE NOT EXISTS (SELECT 1 FROM audit_seal_rows s WHERE s.row_id = i.id) ORDER BY 1")

README = """AUDIT LOG EXPORT

What is in it
  rows.csv             the rows, for people. Open it in a spreadsheet
  rows.jsonl           the same rows as they are kept, one JSON object on each line
  seals.jsonl          the seals: each lists rows by number and hash, and holds the hash of the seal before it
  outside.jsonl        rows of other dates that those seals list too: only what happened, and nobody's name
  receipts.jsonl       which rows and seals were removed because they were too old to keep
  report.json          the install's own check of the whole log, made at the same moment
  anchor.json          the newest seal at that moment. Keep a copy somewhere else
  manifest.json        the dates, the counts and a hash of each file, signed with the install's key if it has one
  check_audit_export.py, audit_canonical.py    the check

How to check it
  Unpack it and run, in that folder:  python3 check_audit_export.py
  It needs Python 3.8 or later, and no account, network or key. It finds a row that was changed, taken out or put in
  without making the hashes agree again.

  Somebody who knows how the hashes are made can change an export, or this script, so that it says everything agrees.
  When that matters, do one of these:
  - ask the operator of the install to run, with the zip file as you got it:
      python -m scripts.check_audit_log --export <the zip file>
    It checks the signature over every file, which nobody can make without the install's key.
  - compare anchor.json with an anchor that was saved elsewhere.
  The two scripts are also in the source of Automatos, in orchestrator/scripts and orchestrator/core/workspaces.

Times are in UTC. "Erased" means that a person's right to erasure emptied that part of the row.

This export holds personal data. An erasure in the install does not reach it: keep it safe, and delete it when it is
no longer needed.
"""


class TooManyRows(ValueError):
    """More than one export may hold."""


@dataclass
class _Archive:
    """The zip file as it is written, and the hash of each file in it."""

    file: zipfile.ZipFile
    hashes: Dict[str, str] = field(default_factory=dict)

    def add(self, name: str, parts: Iterable[str]) -> None:
        digest = hashlib.sha256()
        with self.file.open(name, "w", force_zip64=True) as member:
            for part in parts:
                data = part.encode("utf-8", "backslashreplace")
                digest.update(data)
                member.write(data)
        self.hashes[name] = digest.hexdigest()


def write_export(db: Session, workspace_id: Any, since: Optional[datetime], until: datetime, to: BinaryIO) -> Dict[str, Any]:
    """Write the export to ``to`` and answer its manifest. ``db`` is a ``snapshot`` (``services.audit_check``), so that
    every file is of one moment. The dates are in UTC with no time zone, and ``until`` itself is not in it."""
    rows = _Rows(db, workspace_id, since, until)
    seals = _seals(db, workspace_id, rows, since, until)
    report = check_chain(db, workspace_id).as_dict()
    with zipfile.ZipFile(to, "w", compression=zipfile.ZIP_DEFLATED) as file:
        archive = _Archive(file)
        archive.add("README.txt", [README])
        archive.add("check_audit_export.py", [_SCRIPT.read_text(encoding="utf-8")])
        archive.add("audit_canonical.py", [Path(audit_canonical.__file__).read_text(encoding="utf-8")])
        archive.add("rows.jsonl", _lines(as_kept(row) for row in rows.read()))
        archive.add("rows.csv", _csv(rows))
        elsewhere: List[int] = []
        archive.add("seals.jsonl", _lines(_sealed(db, seal, rows.ids, elsewhere) for seal in seals))
        archive.add("outside.jsonl", _lines(_outside(db, workspace_id, elsewhere)))
        archive.add("receipts.jsonl", _lines(_receipts(db, workspace_id)))
        archive.add("report.json", [_json(report)])
        archive.add("anchor.json", [_json(make_anchor(db, workspace_id))])
        manifest = _signed({
            "version": EXPORT_VERSION, "workspace_id": str(workspace_id), "made_at": datetime.now(timezone.utc).isoformat(),
            "since": moment(since) if since else None, "until": moment(until), "rows": len(rows.ids),
            "not_sealed_yet": list(db.execute(_NOT_SEALED, {"ids": sorted(rows.ids)}).scalars()),
            "intact": report["intact"], "files": archive.hashes,
        })
        file.writestr("manifest.json", _json(manifest))
    return manifest


def read_manifest(path: Path, keys: Mapping[str, Key]) -> Tuple[str, List[str]]:
    """What the signature of an export says, and the files in it that are not the ones it was made with."""
    with zipfile.ZipFile(path) as file:
        if file.getinfo("manifest.json").file_size > _BIGGEST_MANIFEST:
            raise ValueError("its manifest is too big to be an export's")
        manifest = json.loads(file.read("manifest.json"))
        wrong = [name for name, said in manifest["files"].items() if _hash_of(file, name) != said]
        names = Counter(file.namelist())  # of two files with one name, each program that unpacks it takes its own pick
        wrong += sorted(name for name in names if names[name] > 1 or name not in {*manifest["files"], "manifest.json"})
    if manifest.get("signature") is None:
        return NOT_SIGNED, wrong
    if manifest.get("key_id") not in keys:
        return KEY_UNKNOWN, wrong
    return INTACT if is_signed_by(keys, manifest["key_id"], _said(manifest), manifest["signature"]) else ALTERED, wrong


def _hash_of(file: zipfile.ZipFile, name: str) -> Optional[str]:
    if name not in file.namelist():
        return None
    with file.open(name) as member:
        return hashlib.file_digest(member, "sha256").hexdigest()


def _signed(manifest: Dict[str, Any]) -> Dict[str, Any]:
    key = signing_key()
    return {**manifest, "key_id": key.name if key else None, "signature": signature(key, _said(manifest)) if key else None}


def _said(manifest: Mapping[str, Any]) -> str:
    return sha256(canonical({name: value for name, value in manifest.items() if name not in ("key_id", "signature")}))


class _Rows:
    """The rows of the dates asked for. Their numbers are read first, and the rows a few at a time."""

    def __init__(self, db: Session, workspace_id: Any, since: Optional[datetime], until: datetime) -> None:
        self.db, self.workspace_id = db, workspace_id
        wanted = matching(db, workspace_id, Filters(since=since, before=until)).order_by(None).with_entities(AuditLog.id)
        ids = [row_id for (row_id,) in wanted.limit(MAX_ROWS + 1)]
        if len(ids) > MAX_ROWS:
            raise TooManyRows(f"an export holds at most {MAX_ROWS:,} rows; ask for fewer days")
        self.ids = frozenset(ids)

    def read(self) -> Iterator[AuditLog]:
        for some in self.some_at_a_time():
            yield from some

    def some_at_a_time(self) -> Iterator[Sequence[AuditLog]]:
        for ids in _some(sorted(self.ids)):
            yield self.db.query(AuditLog).filter(AuditLog.id.in_(ids)).order_by(AuditLog.id).all()
            self.db.expunge_all()  # a long export must not keep every row


def _some(ids: Sequence[int]) -> Iterator[Sequence[int]]:
    return (ids[at:at + _AT_ONCE] for at in range(0, len(ids), _AT_ONCE))


def _seals(db: Session, workspace_id: Any, rows: _Rows, since: Optional[datetime], until: datetime) -> Iterable[AuditSeal]:
    """The seals from the first to the last that list one of the rows, or that were made on these dates: one of those
    may list a row that somebody removed. None is left out between them, so that the chain can be followed."""
    ends = [end for ids in _some(sorted(rows.ids)) for end in db.execute(_SEALS_OF, {"ids": list(ids)}).one() if end]
    chain = db.query(AuditSeal).filter(in_chain(workspace_id))
    made = chain.filter(AuditSeal.created_at < until.replace(tzinfo=timezone.utc))
    if since is not None:
        made = made.filter(AuditSeal.created_at >= since.replace(tzinfo=timezone.utc))
    for order in (AuditSeal.number, AuditSeal.number.desc()):
        if end := made.order_by(order).with_entities(AuditSeal.number).first():
            ends.append(end[0])
    if not ends:
        return ()
    wanted = chain.filter(AuditSeal.number.between(min(ends), max(ends)))
    if (wanted.with_entities(func.sum(AuditSeal.rows)).scalar() or 0) > MAX_ROWS + len(rows.ids):
        raise TooManyRows("the seals of these dates list too many rows of other dates; ask for other dates")
    return wanted.order_by(AuditSeal.number).yield_per(_AT_ONCE)


def _sealed(db: Session, seal: AuditSeal, here: frozenset, elsewhere: List[int]) -> Dict[str, Any]:
    listed = [list(row) for row in db.execute(_LISTED, {"seal": seal.id})]
    elsewhere.extend(row_id for row_id, _, _ in listed if row_id not in here)
    said = {name: _plain(getattr(seal, name)) for name in (*SEALED, "hash", "key_id", "signature")}
    return {**said, "listed": listed}


def _outside(db: Session, workspace_id: Any, ids: Sequence[int]) -> Iterator[Dict[str, Any]]:
    for some in _some(sorted(ids)):
        wanted = db.query(*(getattr(AuditLog, name) for name in _STUB)).filter(AuditLog.id.in_(some), AuditLog.workspace_id == workspace_id)
        yield from ({name: _plain(value) for name, value in row._mapping.items()} for row in wanted.order_by(AuditLog.id))


def _receipts(db: Session, workspace_id: Any) -> Iterator[Dict[str, Any]]:
    kept = db.query(AuditReceipt).filter(AuditReceipt.workspace_id == workspace_id, AuditReceipt.kind.in_((ROWS_EXPIRED, SEALS_EXPIRED)))
    for each in kept.order_by(AuditReceipt.created_at, AuditReceipt.id):
        yield receipt_as_kept(each)


def receipt_as_kept(receipt: AuditReceipt) -> Dict[str, Any]:
    return {name: _plain(getattr(receipt, name)) for name in ("id", "kind", "workspace_id", "body", "created_at", "key_id", "signature")}


def as_kept(row: AuditLog) -> Dict[str, Any]:
    return {column.name: _plain(getattr(row, column.name)) for column in AuditLog.__table__.columns}


def _plain(value: Any) -> Any:
    """As JSON can hold it, and as the digests read it."""
    if value is None or isinstance(value, (bool, int, float, str, list, dict)):
        return value
    return moment(value)


def _csv(rows: _Rows) -> Iterator[str]:
    yield "\ufeff" + _csv_line(_CSV_COLUMNS)  # the mark by which a spreadsheet knows that it is UTF-8
    for some in rows.some_at_a_time():
        for row, words in zip(some, shown(rows.db, rows.workspace_id, some)):
            said = {**words, "created_at": moment(row.created_at), "ip_address": row.ip_address, "user_agent": row.user_agent,
                    "person": "Not a member" if words["outsider"] else words["person"],
                    "details": json.dumps(words["details"], ensure_ascii=False, default=str)}
            yield _csv_line([said[name] for name in _CSV_COLUMNS])


def _csv_line(values: Sequence[Any]) -> str:
    line = io.StringIO()
    csv.writer(line).writerow([_cell(value) for value in values])
    return line.getvalue()


def _cell(value: Any) -> Any:
    """A spreadsheet runs a cell that starts like a formula, and somebody else chose these words."""
    return f"'{value}" if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def _lines(values: Iterable[Mapping[str, Any]]) -> Iterator[str]:
    return (json.dumps(value, ensure_ascii=False) + "\n" for value in values)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


__all__ = ["EXPORT_VERSION", "MAX_ROWS", "TooManyRows", "read_manifest", "write_export"]
