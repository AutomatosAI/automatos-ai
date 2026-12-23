"""PRD-288 §11.2 — a record's data, checked against its type on every write.

* ``new_data(record_type, data)``: a new record's data. No field the type lacks; every required field present
  (null counts as absent); each value of its field's type (``fields.stored_value``, which also gives the stored
  form, a ``datetime`` in UTC); and at most ``MODULE_RECORD_MAX_BYTES`` as compact JSON.
* ``changed_data(record_type, stored, changes)``: a change, given as the fields to change, a null removing an
  optional field. The whole record is checked again: the type's fields as stored, with the changes over them.
  What the stored data holds that the installed type no longer declares is kept as it is and not checked (an
  upgrade never rewrites a record, §11.2), and it counts towards the size.
* ``changed_fields(before, after)``: the names of the fields whose value differs, for the audit row.

Whether a ``record`` field names a record that exists is the store's check (``store.py``), on the database.
Refusals are ``RecordRefused("data", sentence naming the field)``. Pure: no database.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Tuple

from config import config
from services.module_host.errors import shown
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import Unfit, stored_value
from services.module_host.records.refusals import REFUSED_DATA, RecordRefused

TEXT_ENCODING = "utf-8"

NOT_AN_OBJECT = "A record's data is a JSON object of its fields."
NOT_A_FIELD = "The field {name} is not a field of {type}."
REQUIRED = "The field {name} is required: {type} records always have it."
UNFIT = "The field {name} {reason}."
TOO_LARGE = ("The record holds {size} bytes as JSON, and this install takes at most {limit} "
             "(MODULE_RECORD_MAX_BYTES).")


def _refused(message: str, **values: Any) -> RecordRefused:
    return RecordRefused(REFUSED_DATA, message.format(**values))


def _check_known(record_type: RecordType, data: Mapping[str, Any]) -> None:
    """Every key of ``data`` is a field of the type."""
    if not isinstance(data, Mapping):
        raise _refused(NOT_AN_OBJECT)
    unknown = next((name for name in data if not isinstance(name, str) or record_type.field(name) is None), None)
    if unknown is not None:
        raise _refused(NOT_A_FIELD, name=shown(unknown), type=shown(record_type.label))


def _checked_values(record_type: RecordType, data: Mapping[str, Any]) -> Dict[str, Any]:
    """The type's fields from ``data``, each value in its stored form; a required field must have one."""
    checked: Dict[str, Any] = {}
    for field in record_type.fields:
        value = data.get(field.name)
        if value is None:
            if field.required:
                raise _refused(REQUIRED, name=shown(field.name), type=shown(record_type.label))
            continue
        try:
            checked[field.name] = stored_value(field, value)
        except Unfit as unfit:
            raise _refused(UNFIT, name=shown(field.name), reason=unfit.reason) from None
    return checked


def data_size(data: Mapping[str, Any]) -> int:
    """The bytes ``data`` holds as compact JSON."""
    return len(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode(TEXT_ENCODING))


def _check_size(data: Mapping[str, Any]) -> None:
    size, limit = data_size(data), int(config.MODULE_RECORD_MAX_BYTES)
    if size > limit:
        raise _refused(TOO_LARGE, size=size, limit=limit)


def new_data(record_type: RecordType, data: Any) -> Dict[str, Any]:
    """A new record's data, checked whole against ``record_type``, in its stored form (a new dict)."""
    _check_known(record_type, data)
    checked = _checked_values(record_type, data)
    _check_size(checked)
    return checked


def changed_data(record_type: RecordType, stored: Mapping[str, Any], changes: Any) -> Dict[str, Any]:
    """``stored`` with ``changes`` over it (a null removes a field), the type's fields checked again whole; what
    the type no longer declares stays as it is stored. A new dict; ``stored`` is not touched."""
    _check_known(record_type, changes)
    current = {name: value for name, value in stored.items() if record_type.field(name) is not None}
    checked = _checked_values(record_type, {**current, **changes})
    kept = {name: value for name, value in stored.items() if record_type.field(name) is None}
    result = {**kept, **checked}
    _check_size(result)
    return result


def changed_fields(before: Mapping[str, Any], after: Mapping[str, Any]) -> Tuple[str, ...]:
    """The names of the fields whose value differs between ``before`` and ``after``, sorted."""
    names = set(before) | set(after)
    return tuple(sorted(name for name in names if before.get(name) != after.get(name)))


__all__ = ["changed_data", "changed_fields", "data_size", "new_data"]
