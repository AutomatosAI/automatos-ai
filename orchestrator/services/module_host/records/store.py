"""PRD-288 §11.2, §11.3 (D36, D37, D38) — a module's records in a workspace: read, made, changed, deleted.

One table holds every module's records (``module_records``). Every function here is scoped to one workspace and
one module, and none commits: the route (or the tool) that calls them commits once, so a write and its audit row
(``audit.py``) commit together, or neither does.

* **Writes** check the data against the type as the installed package declares it (``rules.py``), then that each
  ``record`` field names a record of the right type that exists in the same module and workspace: every one when a
  record is made, only those whose value the write changes on a change or an action (a record whose linked record
  was deleted can still be changed).
* **A change** is the fields to change, a null removing an optional field; the whole record is checked again.
  **An action** (D38) is a declared change to one record: the fields it sets, checked the same way. It never
  deletes.
* **A delete** of a record younger than its type's ``keep_days`` is refused, naming the rule and the day it ends
  (D37).
* **A read** serves the fields the installed type declares whose stored values still fit (an upgrade never
  rewrites a record, §11.2). ``served(..., with_sensitive=False)`` leaves each sensitive field out of ``data`` and
  names it in ``withheld`` (D36).

Lists and counts are in ``query.py``; this module exports them under the names the lanes' interface lists.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.module_host import ModuleRecord
from services.module_host.errors import shown
from services.module_host.records import clock
from services.module_host.records.audit import DONE_ACTION, DONE_CHANGED, DONE_CREATED, DONE_DELETED, Writer, record_row
from services.module_host.records.declared import Action, Declared, RecordType
from services.module_host.records.fields import FIELD_MAKER, FIELD_RECORD, fits
from services.module_host.records.query import (
    Query, RecordPage, as_uuid, count_records, list_records, parse_query, parse_where,
)
from services.module_host.records.refusals import REFUSED_DATA, REFUSED_KEPT, REFUSED_MISSING, RecordRefused
from services.module_host.records.rules import changed_data, changed_fields, new_data
from services.module_host.records.written import change_data, create_data

NOT_LINKED = "The field {name} names no {type} record of this module in this workspace."
NOT_THIS_RECORD = "The record is not one of this module's {type} records in this workspace."
NOT_THIS_ACTION = "The action {action} does not act on {type} records."
KEPT = ("{type} records are kept for {days} days after they are made (keep_days), so this one cannot be deleted "
        "until {day}.")


def _iso(moment: Optional[datetime]) -> Optional[str]:
    return moment.isoformat() if moment is not None else None


# --------------------------------------------------------------------------- reading


def get_record(db: Session, workspace_id: Any, module_id: str, record_type: RecordType,
               record_id: Any, *, lock: bool = False) -> Optional[ModuleRecord]:
    """The record ``record_id`` of the type, the module and the workspace, or None (also for a text that is no
    record id). With ``lock``, the row is read ``FOR UPDATE``, held to the caller's commit, so two changes to one
    record at once never overwrite each other."""
    parsed = as_uuid(record_id)
    if parsed is None:
        return None
    rows = (db.query(ModuleRecord)
            .filter(ModuleRecord.id == parsed, ModuleRecord.workspace_id == as_uuid(workspace_id),
                    ModuleRecord.module_id == module_id, ModuleRecord.type == record_type.name))
    return (rows.with_for_update() if lock else rows).first()


def served(record: ModuleRecord, record_type: RecordType, *, with_sensitive: bool) -> Dict[str, Any]:
    """``{id, type, data, withheld, created_at, updated_at}`` as §11.3 serves a record: the fields the type declares
    whose stored values still fit. Without ``with_sensitive``, every sensitive field of the type is left out of
    ``data`` and named in ``withheld``."""
    stored = record.data or {}
    data: Dict[str, Any] = {}
    withheld = []
    for field in record_type.fields:
        if field.sensitive and not with_sensitive:
            withheld.append(field.name)
            continue
        value = stored.get(field.name)
        if value is not None and fits(field, value):
            data[field.name] = value
    return _answer(record, data, withheld)


def served_as_stored(record: ModuleRecord) -> Dict[str, Any]:
    """A record whose type the installed package no longer declares (or a removed package's), served with its data
    as it is stored: the export and the delete of a module's data work from the records alone."""
    return _answer(record, dict(record.data or {}), [])


def _answer(record: ModuleRecord, data: Dict[str, Any], withheld: list) -> Dict[str, Any]:
    return {"id": str(record.id), "type": record.type, "data": data, "withheld": withheld,
            "created_at": _iso(record.created_at), "updated_at": _iso(record.updated_at)}


def type_view(record_type: RecordType) -> Dict[str, Any]:
    """``{name, label, title, evidence, fields: [{name, label, type, required, sensitive, choices, of,
    written_by}]}``: what ``GET /records`` and the export list for a type (the route adds can_read, can_change and
    count). ``written_by`` is ``"module"`` for a field only the module's key writes, else None (PRD-290 US-204)."""
    fields = [{"name": field.name, "label": field.label, "type": field.type, "required": field.required,
               "sensitive": field.sensitive, "choices": list(field.choices), "of": field.of,
               "written_by": field.written_by}
              for field in record_type.fields]
    return {"name": record_type.name, "label": record_type.label, "title": record_type.title,
            "evidence": record_type.evidence, "fields": fields}


# --------------------------------------------------------------------------- writing


def create_record(db: Session, module_id: str, declared: Declared, record_type: RecordType, data: Mapping[str, Any],
                  writer: Writer) -> ModuleRecord:
    """Make a record of the type in the writer's workspace, with its audit row, in ``db``'s transaction: each
    default where the data leaves a field out, each ``maker`` field filled from the writer (``written.py``; the
    audit row carries the maker value). ``RecordRefused("data")`` naming the field when the data breaks the type
    or names a field the writer may not write."""
    checked = new_data(record_type, create_data(record_type, data, writer, module_id))
    _check_links(db, writer.workspace_id, module_id, declared, record_type, checked)
    now = clock.now()
    record = ModuleRecord(id=uuid.uuid4(), workspace_id=as_uuid(writer.workspace_id), module_id=module_id,
                          type=record_type.name, data=checked, created_by=writer.user_id, created_by_key=writer.key_id,
                          updated_by=writer.user_id, updated_by_key=writer.key_id, created_at=now, updated_at=now)
    db.add(record)
    maker = next((checked[field.name] for field in record_type.fields if field.type == FIELD_MAKER), None)
    db.add(record_row(writer, DONE_CREATED, module_id, record_type.name, record.id, tuple(checked), maker=maker))
    db.flush()
    return record


def change_record(db: Session, module_id: str, declared: Declared, record_type: RecordType, record: ModuleRecord,
                  changes: Mapping[str, Any], writer: Writer) -> ModuleRecord:
    """Change the fields ``changes`` names (a null removes an optional one); the whole record is checked again.
    The audit row names the fields that changed. ``RecordRefused("data")`` naming the field, also for a field the
    writer may not write (a ``maker`` field, or a ``written_by: module`` one for anyone but the module's key)."""
    return _apply(db, module_id, declared, record_type, record, changes, writer, None)


def run_action(db: Session, module_id: str, declared: Declared, action: Action, record: ModuleRecord,
               writer: Writer) -> ModuleRecord:
    """Run a declared action on the record (D38): set the fields it declares, checked as a change is. It never
    deletes. ``RecordRefused("missing")`` when the action is not of the record's type."""
    record_type = declared.type(action.type)
    if record_type is None or record.type != action.type:
        raise RecordRefused(REFUSED_MISSING, NOT_THIS_ACTION.format(action=shown(action.name),
                                                                   type=shown(record.type)))
    return _apply(db, module_id, declared, record_type, record, dict(action.set), writer, action.name)


def _apply(db: Session, module_id: str, declared: Declared, record_type: RecordType, record: ModuleRecord,
           changes: Mapping[str, Any], writer: Writer, action: Optional[str]) -> ModuleRecord:
    """A change (or an action's): the fields the writer may write (an action's own ``set`` may name a
    ``written_by`` field), the new data checked, the links it changes, then the row and its audit row."""
    _check_owned(record, module_id, record_type, writer)
    before = dict(record.data or {})
    after = changed_data(record_type, before, change_data(record_type, before, changes,
                                                          writer if action is None else None))
    changed = changed_fields(before, after)
    relinked = {name: after[name] for name in changed if name in after}
    _check_links(db, writer.workspace_id, module_id, declared, record_type, relinked)
    record.data = after
    record.updated_at = clock.now()
    record.updated_by, record.updated_by_key = writer.user_id, writer.key_id
    done = DONE_CHANGED if action is None else DONE_ACTION
    db.add(record_row(writer, done, module_id, record.type, record.id, changed, action))
    db.flush()
    return record


def delete_record(db: Session, module_id: str, record_type: RecordType, record: ModuleRecord, writer: Writer) -> None:
    """Delete the record, with its audit row. ``RecordRefused("kept")`` while its type's ``keep_days`` holds it,
    naming the rule and the day it ends (D37)."""
    _check_owned(record, module_id, record_type, writer)
    until = kept_until(record_type, record.created_at)
    if until is not None and clock.now() < until:
        raise RecordRefused(REFUSED_KEPT, KEPT.format(type=record_type.label, days=record_type.keep_days,
                                                      day=until.date().isoformat()))
    db.add(record_row(writer, DONE_DELETED, module_id, record.type, record.id, ()))
    db.delete(record)
    db.flush()


def kept_until(record_type: Optional[RecordType], created_at: datetime) -> Optional[datetime]:
    """When ``keep_days`` stops holding a record made at ``created_at``; None when the type keeps none (or the
    installed package no longer declares the type)."""
    if record_type is None or record_type.keep_days is None:
        return None
    return created_at + timedelta(days=record_type.keep_days)


def _check_owned(record: ModuleRecord, module_id: str, record_type: RecordType, writer: Writer) -> None:
    """The record is one of this module's records of this type in the writer's workspace."""
    same_place = record.module_id == module_id and record.type == record_type.name
    if not same_place or as_uuid(record.workspace_id) != as_uuid(writer.workspace_id):
        raise RecordRefused(REFUSED_MISSING, NOT_THIS_RECORD.format(type=record_type.label))


def _check_links(db: Session, workspace_id: Any, module_id: str, declared: Declared, record_type: RecordType,
                 data: Mapping[str, Any]) -> None:
    """Each ``record`` field with a value names a record of its type ``of`` that exists in the same module and
    workspace. ``RecordRefused("data")`` naming the field."""
    for field in record_type.fields:
        value = data.get(field.name)
        if field.type != FIELD_RECORD or value is None:
            continue
        found = (db.query(ModuleRecord.id)
                 .filter(ModuleRecord.id == uuid.UUID(value), ModuleRecord.workspace_id == as_uuid(workspace_id),
                         ModuleRecord.module_id == module_id, ModuleRecord.type == field.of)
                 .first())
        if found is None:
            target = declared.type(field.of)
            raise RecordRefused(REFUSED_DATA, NOT_LINKED.format(
                name=shown(field.name), type=target.label if target is not None else field.of))


__all__ = [
    "Query", "RecordPage", "RecordRefused", "Writer", "change_record", "count_records", "create_record",
    "delete_record", "get_record", "kept_until", "list_records", "parse_query", "parse_where", "run_action",
    "served", "served_as_stored", "type_view",
]
