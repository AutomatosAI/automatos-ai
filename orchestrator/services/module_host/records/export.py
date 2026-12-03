"""PRD-288 §11.3 (D39) — a module's records in a workspace, exported for a manager, and deleted after.

* ``export_page`` serves the module's records here 500 at a time (``EXPORT_PAGE_SIZE``), in one fixed order
  across types (the type's name, then when it was made, then its id), with an opaque cursor. Sensitive values
  are included: the export is a manager's (D36). A type the installed package declares is served as a read
  serves it, with every field; a type it does not declare (an upgrade dropped it, or the package was removed) is
  served with its data as it is stored, so an export always works from the records alone.
* The cursor carries the moment the export started. The page with no ``next_cursor`` stamps
  ``workspace_modules.records_exported_at`` with that moment (making the row if the workspace has none), and
  leaves one audit row. A record changed after the export started is newer than the stamp, so it counts as not
  exported.
* ``delete_all`` (D39) is refused unless the last export's stamp is at or after the newest change to the module's
  records here. It deletes every one of them that the export holds (changed no later than its stamp) except those a
  type's ``keep_days`` still holds, which stay; one audit row with the counts; never an audit row deleted. It
  works from the records alone: a type the installed package no longer declares keeps nothing.

Every time is ``clock.now()`` (Python's clock), never the database's, which stands still in a transaction.

Who may call them (a manager; the workspace's owner after a fresh sign-in for ``delete_all``) is the route's.
None commits.
"""
from __future__ import annotations

import base64
import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import and_, func, or_, true
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from core.models.module_host import ModuleRecord, WorkspaceModule
from services.module_host.records import clock
from services.module_host.records.audit import DONE_DELETED_ALL, DONE_EXPORTED, Writer, summary_row
from services.module_host.records.declared import Declared
from services.module_host.records.query import as_uuid
from services.module_host.records.refusals import REFUSED_DATA, REFUSED_EXPORT, RecordRefused
from services.module_host.records.store import served, served_as_stored, type_view

EXPORT_PAGE_SIZE = 500
CURSOR_ENCODING = "ascii"

BAD_CURSOR = "The cursor is not one this export gave: start the export again without it."
NEVER_EXPORTED = ("Export this module's records first: they are deleted only after an export that finished after "
                  "the last change to any of them.")
CHANGED_SINCE = ("A record of this module changed after the last export finished: export the records again, then "
                 "delete them.")


def _scope(workspace_id: Any, module_id: str) -> Tuple[Any, ...]:
    return ModuleRecord.workspace_id == as_uuid(workspace_id), ModuleRecord.module_id == module_id


# --------------------------------------------------------------------------- export


def export_page(db: Session, workspace_id: Any, module_id: str, version: str, declared: Declared,
                cursor: Optional[str], writer: Writer) -> Dict[str, Any]:
    """§11.3's export answer, ``{module, version, exported_at, types, records, next_cursor}``: ``records`` maps each
    type's name to its records on this page, ``exported_at`` is when this export started. The page with no
    ``next_cursor`` stamps ``workspace_modules.records_exported_at``. ``RecordRefused("data")`` for a cursor this
    export did not give."""
    started, after = _read_cursor(cursor) if cursor else (clock.now(), None)
    rows = db.query(ModuleRecord).filter(*_scope(workspace_id, module_id))
    if after is not None:
        rows = rows.filter(_after(*after))
    found = (rows.order_by(ModuleRecord.type, ModuleRecord.created_at, ModuleRecord.id)
             .limit(EXPORT_PAGE_SIZE + 1).all())
    page = found[:EXPORT_PAGE_SIZE]
    next_cursor = _cursor_text(started, page[-1]) if len(found) > EXPORT_PAGE_SIZE else None
    if next_cursor is None:
        _stamp(db, workspace_id, module_id, started, writer)
    return {"module": module_id, "version": version, "exported_at": started.isoformat(),
            "types": _types(db, workspace_id, module_id, declared), "records": _grouped(page, declared),
            "next_cursor": next_cursor}


def _after(type_name: str, made: datetime, record_id: Any) -> Any:
    """The records after (type, made, id) in the export's order."""
    return or_(ModuleRecord.type > type_name,
               and_(ModuleRecord.type == type_name, ModuleRecord.created_at > made),
               and_(ModuleRecord.type == type_name, ModuleRecord.created_at == made, ModuleRecord.id > record_id))


def _types(db: Session, workspace_id: Any, module_id: str, declared: Declared) -> list:
    """Every declared type, then every type the records here hold that the package no longer declares (by name)."""
    stored = sorted(name for (name,) in db.query(ModuleRecord.type).filter(*_scope(workspace_id, module_id))
                    .distinct().all())
    undeclared = [{"name": name, "label": name, "title": None, "evidence": False, "fields": []}
                  for name in stored if declared.type(name) is None]
    return [type_view(record_type) for record_type in declared.types] + undeclared


def _grouped(page: Any, declared: Declared) -> Dict[str, list]:
    grouped: Dict[str, list] = defaultdict(list)
    for record in page:
        record_type = declared.type(record.type)
        grouped[record.type].append(served_as_stored(record) if record_type is None
                                    else served(record, record_type, with_sensitive=True))
    return dict(grouped)


def _stamp(db: Session, workspace_id: Any, module_id: str, started: datetime, writer: Writer) -> None:
    """``records_exported_at`` = ``started`` on the workspace's row for the module (made, switched off, if it has
    none), and the export's audit row."""
    statement = (insert(WorkspaceModule)
                 .values(workspace_id=as_uuid(workspace_id), module_id=module_id, records_exported_at=started)
                 .on_conflict_do_update(index_elements=[WorkspaceModule.workspace_id, WorkspaceModule.module_id],
                                        set_={"records_exported_at": started}))
    db.execute(statement)
    db.add(summary_row(workspace_id, DONE_EXPORTED, module_id, {"exported_at": started.isoformat()}, writer))
    db.flush()


def _cursor_text(started: datetime, record: ModuleRecord) -> str:
    body = {"t": started.isoformat(), "y": record.type, "c": record.created_at.isoformat(), "i": str(record.id)}
    return base64.urlsafe_b64encode(json.dumps(body, separators=(",", ":")).encode(CURSOR_ENCODING)).decode(
        CURSOR_ENCODING)


def _read_cursor(cursor: str) -> Tuple[datetime, Tuple[str, datetime, Any]]:
    """(when the export started, the last record's (type, made, id)); ``RecordRefused("data")`` otherwise."""
    try:
        body = json.loads(base64.urlsafe_b64decode(cursor.encode(CURSOR_ENCODING)))
        started = datetime.fromisoformat(body["t"])
        made = datetime.fromisoformat(body["c"])
        record_id = as_uuid(body["i"])
        if record_id is None or not isinstance(body["y"], str) or started.utcoffset() is None:
            raise ValueError("off its form")
        return started, (body["y"], made, record_id)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise RecordRefused(REFUSED_DATA, BAD_CURSOR) from None


def exported_at(db: Session, workspace_id: Any, module_id: str) -> Optional[datetime]:
    """When the last export of the module's records in the workspace finished (its start), or None."""
    return (db.query(WorkspaceModule.records_exported_at)
            .filter(WorkspaceModule.workspace_id == as_uuid(workspace_id), WorkspaceModule.module_id == module_id)
            .scalar())


# --------------------------------------------------------------------------- deleting everything


def delete_all(db: Session, workspace_id: Any, module_id: str, declared: Declared, writer: Writer) -> Dict[str, int]:
    """``{"deleted": n, "kept": n}`` (module docstring). ``RecordRefused("export")`` unless an export finished
    after the newest change to the module's records here."""
    stamp = exported_at(db, workspace_id, module_id)
    newest = db.query(func.max(ModuleRecord.updated_at)).filter(*_scope(workspace_id, module_id)).scalar()
    if newest is not None and stamp is None:
        raise RecordRefused(REFUSED_EXPORT, NEVER_EXPORTED)
    if newest is not None and newest > stamp:
        raise RecordRefused(REFUSED_EXPORT, CHANGED_SINCE)
    now = clock.now()
    deleted = (db.query(ModuleRecord)
               .filter(*_scope(workspace_id, module_id), ModuleRecord.updated_at <= (stamp or now),
                       _not_kept(declared, now))
               .delete(synchronize_session=False))
    kept = db.query(func.count(ModuleRecord.id)).filter(*_scope(workspace_id, module_id)).scalar() or 0
    counts = {"deleted": int(deleted or 0), "kept": int(kept)}
    db.add(summary_row(workspace_id, DONE_DELETED_ALL, module_id, counts, writer))
    db.flush()
    return counts


def _not_kept(declared: Declared, now: datetime) -> Any:
    """The records no type's ``keep_days`` holds any more: a record of a type that keeps records, made more than
    ``keep_days`` ago; every record of a type that keeps none (or that the package no longer declares)."""
    held = [and_(ModuleRecord.type == record_type.name,
                 ModuleRecord.created_at > now - timedelta(days=record_type.keep_days))
            for record_type in declared.types if record_type.keep_days is not None]
    return ~or_(*held) if held else true()


__all__ = ["EXPORT_PAGE_SIZE", "delete_all", "export_page", "exported_at"]
