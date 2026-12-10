"""PRD-290 US-204 — who may write which field of a record, what core writes for them, and who made a record.

Three attributes of a field in ``automatos-records/v1`` (``declared.py`` reads them):

* ``"written_by": "module"``: only the module's own key writes the field. A create or a change by anyone else (a
  person through the routes, an agent through the record tools) whose data NAMES the field, even as null, is
  refused naming it. A declared action may set it: the module declared that change itself (``store.run_action``
  does not ask this module).
* ``"default"``: written when a create leaves the field out (absent or null), whoever creates. A change that
  meets a stored record without a required field that has a default (an upgrade added the field) writes the
  default too, so the record stays changeable by those who may not write the field.
* a ``maker`` field: core fills it on create from the writer, and nobody sets it: data naming it, on a create or
  a change, from anyone (the module's key included), is refused naming it.

The maker value (``maker_of``): a person is ``{"by": "person", "person": <their users.id>}``; an agent's tool call
is ``{"by": "agent", "agent": <the agent's id>, "person": <the person it acted for>}``; the module's key is
``{"by": "module", "module": <the module's id>}``; every other slot null. Refusals are
``RecordRefused("data", sentence)``, which the routes answer with 422. Pure: no database.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from services.module_host.errors import shown
from services.module_host.records.audit import Writer
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import (
    FIELD_MAKER, FIELD_ROOM, MAKER_AGENT, MAKER_BY, MAKER_MODULE, MAKER_PERSON, WRITTEN_BY_MODULE,
)
from services.module_host.records.refusals import REFUSED_DATA, RecordRefused

MODULE_WRITES = "The field {name} is written by the module alone, so leave it out."
CORE_FILLS = "The field {name} says who made the record: Automatos fills it, so leave it out."
ROOM_CORE_FILLS = "The field {name} holds the room the record was made in: Automatos fills it, so leave it out."


def maker_of(writer: Writer, module_id: str) -> Dict[str, Any]:
    """Who makes a record, as a ``maker`` field stores it (module docstring)."""
    if writer.key_id is not None:
        return {MAKER_BY: MAKER_MODULE, MAKER_PERSON: None, MAKER_AGENT: None, MAKER_MODULE: module_id}
    if writer.agent_id is not None:
        return {MAKER_BY: MAKER_AGENT, MAKER_PERSON: writer.user_id, MAKER_AGENT: writer.agent_id, MAKER_MODULE: None}
    return {MAKER_BY: MAKER_PERSON, MAKER_PERSON: writer.user_id, MAKER_AGENT: None, MAKER_MODULE: None}


def check_named(record_type: RecordType, data: Any, writer: Writer) -> None:
    """Refuse data that names a ``maker`` field (anyone), or a ``written_by: module`` field (anyone but the
    module's key). Data that is no object is the type check's to refuse (``rules.new_data``)."""
    if not isinstance(data, Mapping):
        return
    for name in data:
        field = record_type.field(name) if isinstance(name, str) else None
        if field is None:
            continue
        if field.type == FIELD_MAKER:
            raise RecordRefused(REFUSED_DATA, CORE_FILLS.format(name=shown(field.name)))
        if field.type == FIELD_ROOM:
            raise RecordRefused(REFUSED_DATA, ROOM_CORE_FILLS.format(name=shown(field.name)))
        if field.written_by == WRITTEN_BY_MODULE and writer.key_id is None:
            raise RecordRefused(REFUSED_DATA, MODULE_WRITES.format(name=shown(field.name)))


def _left_out(data: Mapping[str, Any], name: str) -> bool:
    return data.get(name) is None


def create_data(record_type: RecordType, data: Any, writer: Writer, module_id: str) -> Any:
    """What a create writes, before the type's check: ``data`` once ``check_named`` holds, each default where the
    field is left out, and each ``maker`` field filled from the writer. Data that is no object is returned as it
    is, for the type's check to refuse."""
    check_named(record_type, data, writer)
    if not isinstance(data, Mapping):
        return data
    filled = dict(data)
    for field in record_type.fields:
        if field.type == FIELD_MAKER:
            filled[field.name] = maker_of(writer, module_id)
        elif field.type == FIELD_ROOM:
            if writer.room_id is not None:
                filled[field.name] = str(writer.room_id)
        elif field.default is not None and _left_out(filled, field.name):
            filled[field.name] = field.default
    return filled


def change_data(record_type: RecordType, stored: Mapping[str, Any], changes: Any,
                writer: Optional[Writer]) -> Any:
    """What a change writes, before the type's check: ``changes`` once ``check_named`` holds (``writer`` None for
    a declared action, which may set a ``written_by`` field), plus the default of each required field the stored
    record lacks and the change leaves out."""
    if writer is not None:
        check_named(record_type, changes, writer)
    if not isinstance(changes, Mapping):
        return changes
    missing = {field.name: field.default for field in record_type.fields
               if field.required and field.default is not None and _left_out(stored, field.name)
               and field.name not in changes}
    return {**changes, **missing}


__all__ = ["CORE_FILLS", "MODULE_WRITES", "ROOM_CORE_FILLS", "change_data", "check_named", "create_data", "maker_of"]
