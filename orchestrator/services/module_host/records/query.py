"""PRD-288 §11.3 — reading a page of a type's records, and counting them.

* ``parse_query`` reads a request's query string: ``limit`` (1 to 100, 25 when left out), ``cursor``, ``sort``
  (a ``text``, ``number``, ``date`` or ``datetime`` field, or ``created_at``, the default), ``order`` (``asc``
  or ``desc``, the default) and ``where.<field>=<value>`` filters on ``choice``, ``boolean``, ``record`` and
  ``text`` fields. ``parse_where`` checks a ``where`` map alone (a count, a page document's tile). A sensitive
  field is never a filter or a sort (D36), so a cursor only ever holds a value a reader may see.
* ``list_records`` pages with a keyset on (the sort value, the id) and an opaque cursor, so a page never skips
  or repeats a record however the list changes in between. A record with no value in the sorted field comes
  after every record with one, in either order; ``created_at`` always has one, so that list is read straight from
  the index on it. A ``number`` sorts as a number (a stored value that is no longer
  a number counts as none); ``date`` and ``datetime`` sort as their text, which is time order (a ``datetime``
  is stored in UTC in one fixed form, ``fields.utc_text``).
* A filter is an equality, as JSON containment on the data column (``@>``).

Every query is built with SQLAlchemy expressions over the JSONB column, its values bound as parameters, and is
scoped to one workspace, one module and one type.
"""
from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, List, Mapping, Optional, Tuple

from sqlalchemy import Numeric, and_, case, cast, func, or_
from sqlalchemy.orm import Session

from core.models.module_host import ModuleRecord
from services.module_host.errors import shown
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import (
    FIELD_BOOLEAN, FIELD_CHOICE, FIELD_DATE, FIELD_DATETIME, FIELD_NUMBER, FIELD_RECORD, FIELD_TEXT, Field, Unfit,
    stored_value,
)
from services.module_host.records.refusals import REFUSED_DATA, RecordRefused

DEFAULT_LIMIT, LIMIT_MIN, LIMIT_MAX = 25, 1, 100
SORT_CREATED = "created_at"
ORDER_ASC, ORDER_DESC = "asc", "desc"
WHERE_PREFIX = "where."
SORTABLE = (FIELD_TEXT, FIELD_NUMBER, FIELD_DATE, FIELD_DATETIME)
FILTERABLE = (FIELD_CHOICE, FIELD_BOOLEAN, FIELD_RECORD, FIELD_TEXT)
BOOLEAN_TEXT: Mapping[str, bool] = MappingProxyType({"true": True, "false": False})
JSON_NUMBER = "number"
CURSOR_ENCODING = "ascii"
# What a sort key is, for reading it back from a cursor.
KEY_TIME, KEY_NUMBER, KEY_TEXT = "time", "number", "text"
# A cursor's number key, as a list gives it: Postgres writes a numeric without an exponent, and a stored JSON
# number has at most a few hundred places after the point; its digits are at most the 131,072 a numeric holds
# before the point. A key beyond either bound is not one a list gave, and never reaches the database.
NUMBER_KEY_MAX_EXPONENT = 1_000
NUMBER_KEY_MAX_DIGITS = 131_072

BAD_LIMIT = "limit is a whole number from {low} to {high}."
BAD_SORT = "sort {value} is not a field this list can be sorted by: use created_at or a text, number, date or datetime field."
BAD_ORDER = "order {value} is not an order: use asc or desc."
BAD_FILTER = "where.{name} is not a filter of this list: filter on a choice, boolean, record or text field."
BAD_FILTER_VALUE = "The filter on {name} {reason}."
SENSITIVE = "You cannot filter or sort on {label}: it is a sensitive field."
BAD_CURSOR = "The cursor is not one this list gave: start the list again without it."


@dataclass(frozen=True)
class Query:
    """A checked list request: the filters (field to stored value), the sort, its order, the page size and the
    cursor (None for the first page)."""

    where: Mapping[str, Any]
    sort: str
    descending: bool
    limit: int
    cursor: Optional[str]


@dataclass(frozen=True)
class RecordPage:
    """One page of records, and the cursor of the next (None on the last)."""

    records: Tuple[ModuleRecord, ...]
    next_cursor: Optional[str]


@dataclass(frozen=True)
class _Cursor:
    key: Any
    record_id: uuid.UUID


def _refused(message: str, **values: Any) -> RecordRefused:
    return RecordRefused(REFUSED_DATA, message.format(**values))


def as_uuid(value: Any) -> Optional[uuid.UUID]:
    """``value`` as a UUID, or None when it is not one."""
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


# --------------------------------------------------------------------------- the request


def parse_query(record_type: RecordType, params: Mapping[str, str]) -> Query:
    """From a request's query string: limit, cursor, sort, order and ``where.<field>`` (§11.3).
    ``RecordRefused("data")`` naming what is wrong. Other parameters are not this list's and are left alone."""
    sort = params.get("sort") or SORT_CREATED
    _check_sort(record_type, sort)
    order = params.get("order") or ORDER_DESC
    if order not in (ORDER_ASC, ORDER_DESC):
        raise _refused(BAD_ORDER, value=shown(order))
    where = {name[len(WHERE_PREFIX):]: value for name, value in params.items() if name.startswith(WHERE_PREFIX)}
    return Query(where=parse_where(record_type, where), sort=sort, descending=order == ORDER_DESC,
                 limit=_limit(params.get("limit")), cursor=params.get("cursor") or None)


def _limit(value: Optional[str]) -> int:
    if value is None or value == "":
        return DEFAULT_LIMIT
    text = str(value)
    if not text.isascii() or not text.isdigit() or not LIMIT_MIN <= int(text) <= LIMIT_MAX:
        raise _refused(BAD_LIMIT, low=LIMIT_MIN, high=LIMIT_MAX)
    return int(text)


def _check_sort(record_type: RecordType, sort: str) -> None:
    if sort == SORT_CREATED:
        return
    field = record_type.field(sort)
    if field is None or field.type not in SORTABLE:
        raise _refused(BAD_SORT, value=shown(sort))
    _not_sensitive(field)


def parse_where(record_type: RecordType, where: Mapping[str, Any]) -> Mapping[str, Any]:
    """A ``where`` map checked against the type: each name a ``choice``, ``boolean``, ``record`` or ``text`` field,
    each value one that fits it (a boolean may be given as the text true or false). A new read-only map of field to
    stored value. ``RecordRefused("data")`` naming the field."""
    checked = {}
    for name, value in where.items():
        field = record_type.field(name) if isinstance(name, str) else None
        if field is None or field.type not in FILTERABLE:
            raise _refused(BAD_FILTER, name=shown(name))
        _not_sensitive(field)
        checked[name] = _where_value(field, value)
    return MappingProxyType(checked)


def _not_sensitive(field: Field) -> None:
    """Nobody filters, counts or sorts on a sensitive field (D36): so no answer, count or cursor reveals one."""
    if field.sensitive:
        raise _refused(SENSITIVE, label=shown(field.label))


def _where_value(field: Field, value: Any) -> Any:
    if field.type == FIELD_BOOLEAN and isinstance(value, str):
        value = BOOLEAN_TEXT.get(value, value)
    try:
        return stored_value(field, value)
    except Unfit as unfit:
        raise _refused(BAD_FILTER_VALUE, name=shown(field.name), reason=unfit.reason) from None


# --------------------------------------------------------------------------- the database


def _conditions(workspace_id: Any, module_id: str, type_name: str, where: Mapping[str, Any]) -> List[Any]:
    """The WHERE terms of one type's records of one module in one workspace, with the filters."""
    terms = [ModuleRecord.workspace_id == as_uuid(workspace_id), ModuleRecord.module_id == module_id,
             ModuleRecord.type == type_name]
    return terms + [ModuleRecord.data.contains({name: value}) for name, value in where.items()]


def _sort_key(record_type: RecordType, sort: str) -> Tuple[Any, str]:
    """The expression a list sorts by, and its kind (for the cursor)."""
    if sort == SORT_CREATED:
        return ModuleRecord.created_at, KEY_TIME
    element = ModuleRecord.data[sort]
    if record_type.field(sort).type == FIELD_NUMBER:
        as_number = cast(element.astext, Numeric)
        return case((func.jsonb_typeof(element) == JSON_NUMBER, as_number), else_=None), KEY_NUMBER
    return element.astext, KEY_TEXT


def _after(key: Any, cursor: _Cursor, descending: bool, always_set: bool) -> Any:
    """The records after ``cursor`` in the list's order: (has no value, the value, the id). A key that is
    ``always_set`` (the record's own time) is bounded by the cursor's value alone, so the index can start there."""
    def beyond(left: Any, right: Any) -> Any:
        return left < right if descending else left > right

    id_beyond = beyond(ModuleRecord.id, cursor.record_id)
    if cursor.key is None:  # among the records with no value, which come last in either order
        return and_(key.is_(None), id_beyond)
    if always_set:
        up_to = key <= cursor.key if descending else key >= cursor.key
        return and_(up_to, or_(beyond(key, cursor.key), id_beyond))
    return or_(key.is_(None), beyond(key, cursor.key), and_(key == cursor.key, id_beyond))


def list_records(db: Session, workspace_id: Any, module_id: str, record_type: RecordType, query: Query) -> RecordPage:
    """One page of the type's records in the workspace, filtered and sorted as ``query`` says (module docstring).
    ``RecordRefused("data")`` for a cursor this list did not give."""
    key, kind = _sort_key(record_type, query.sort)
    rows = db.query(ModuleRecord, key).filter(*_conditions(workspace_id, module_id, record_type.name, query.where))
    always_set = query.sort == SORT_CREATED  # a NOT NULL column: no record of the list is without it
    if query.cursor is not None:
        rows = rows.filter(_after(key, _read_cursor(query, kind), query.descending, always_set))
    direction = (lambda term: term.desc()) if query.descending else (lambda term: term.asc())
    without_a_value_last = [] if always_set else [case((key.is_(None), 1), else_=0)]
    rows = rows.order_by(*without_a_value_last, direction(key), direction(ModuleRecord.id))
    found = rows.limit(query.limit + 1).all()
    page = found[:query.limit]
    more = len(found) > query.limit
    next_cursor = _cursor_text(query, page[-1][1], page[-1][0].id) if more else None
    return RecordPage(records=tuple(record for record, _ in page), next_cursor=next_cursor)


def count_records(db: Session, workspace_id: Any, module_id: str, record_type: RecordType,
                  where: Mapping[str, Any]) -> int:
    """How many of the type's records in the workspace match ``where`` (checked by ``parse_where``)."""
    terms = _conditions(workspace_id, module_id, record_type.name, where)
    return int(db.query(func.count(ModuleRecord.id)).filter(*terms).scalar() or 0)


# --------------------------------------------------------------------------- the cursor


def _cursor_text(query: Query, key: Any, record_id: uuid.UUID) -> str:
    """An opaque cursor: the sort, its order, the last record's sort value and id."""
    if isinstance(key, datetime):
        key = key.isoformat()
    elif isinstance(key, Decimal):
        key = str(key)
    body = {"s": query.sort, "o": ORDER_DESC if query.descending else ORDER_ASC, "k": key, "i": str(record_id)}
    return base64.urlsafe_b64encode(json.dumps(body, separators=(",", ":")).encode(CURSOR_ENCODING)).decode(
        CURSOR_ENCODING)


def _read_cursor(query: Query, kind: str) -> _Cursor:
    """The cursor of ``query`` read back; ``RecordRefused("data")`` when it is not one this list gave."""
    order = ORDER_DESC if query.descending else ORDER_ASC
    try:
        body = json.loads(base64.urlsafe_b64decode(query.cursor.encode(CURSOR_ENCODING)))
        if not isinstance(body, dict) or body.get("s") != query.sort or body.get("o") != order:
            raise ValueError("another list's cursor")
        return _Cursor(key=_key_of(body.get("k"), kind), record_id=uuid.UUID(str(body["i"])))
    except (ValueError, KeyError, TypeError, InvalidOperation):
        raise _refused(BAD_CURSOR) from None


def _key_of(value: Any, kind: str) -> Any:
    """A cursor's sort value as the kind its list sorts by (None stays None)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("a sort value is text in a cursor")
    if kind == KEY_TIME:
        return datetime.fromisoformat(value)
    if kind == KEY_NUMBER:
        return _number_key(value)
    return value


def _number_key(value: str) -> Decimal:
    """A cursor's number sort value: finite, and one Postgres's ``numeric`` can hold (``ValueError`` otherwise, so
    a huge exponent is a bad cursor and never reaches the database)."""
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("a number sort value is finite")
    shape = number.as_tuple()
    if abs(shape.exponent) > NUMBER_KEY_MAX_EXPONENT or len(shape.digits) > NUMBER_KEY_MAX_DIGITS:
        raise ValueError("a number sort value fits Postgres's numeric")
    return number


__all__ = [
    "DEFAULT_LIMIT", "LIMIT_MAX", "LIMIT_MIN", "Query", "RecordPage", "SORT_CREATED", "as_uuid", "count_records",
    "list_records", "parse_query", "parse_where",
]
