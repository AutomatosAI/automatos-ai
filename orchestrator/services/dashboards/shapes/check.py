"""PRD-300 §5.6: the rules of a shape. ``checked_shape`` returns it as a new plain dict or refuses it.

A shape is an object with ``kind`` and only the keys its kind takes (``KEYS_OF``); an unknown key is refused by
name, and so is a missing one:

========================  ==========================================================================
kind                      keys
========================  ==========================================================================
value                     field
count                     rows, where?, compare?
sum, avg, min, max        rows, field, where?, compare?
series                    rows, x {field, bucket?}, y {agg, field?}, where?
top                       rows, by, y {agg, field?}, limit, where?
table                     rows, columns (1 to 8 of {key, field}), limit, sort? {by, order}, where?
========================  ==========================================================================

``rows``, ``field`` and ``by`` are JSON Pointers (``pointers.py``). The parts that are objects or lists are checked
in ``check_parts.py`` and ``check_where.py``. The answer is a new dict: ``kind`` first, then the kind's keys in the
order above, so two shapes that say the same thing are the same dict.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from services.dashboards.shapes.check_common import checked_object, checked_pointer, listed
from services.dashboards.shapes.check_parts import (
    checked_columns, checked_compare, checked_limit, checked_sort, checked_x, checked_y,
)
from services.dashboards.shapes.check_where import checked_where
from services.dashboards.shapes.errors import ShapeRefused, shown

SHAPE_KINDS = ("value", "count", "sum", "avg", "min", "max", "series", "top", "table")
VALUE, COUNT, SUM, AVG, MIN, MAX, SERIES, TOP, TABLE = SHAPE_KINDS
NUMBER_KINDS = (COUNT, SUM, AVG, MIN, MAX)
KIND, ROWS, FIELD, BY, X, Y, LIMIT, COLUMNS, SORT, WHERE, COMPARE = (
    "kind", "rows", "field", "by", "x", "y", "limit", "columns", "sort", "where", "compare")

_FIELD_SUMS = ((KIND, ROWS, FIELD), (WHERE, COMPARE))
# Each kind's keys: (required, optional). ``kind`` itself is required of every one.
KEYS_OF: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    VALUE: ((KIND, FIELD), ()),
    COUNT: ((KIND, ROWS), (WHERE, COMPARE)),
    SUM: _FIELD_SUMS, AVG: _FIELD_SUMS, MIN: _FIELD_SUMS, MAX: _FIELD_SUMS,
    SERIES: ((KIND, ROWS, X, Y), (WHERE,)),
    TOP: ((KIND, ROWS, BY, Y, LIMIT), (WHERE,)),
    TABLE: ((KIND, ROWS, COLUMNS, LIMIT), (SORT, WHERE)),
}

NOT_AN_OBJECT = ("{where}: the shape is {value}: a shape is an object with a \"kind\", such as "
                 "{{\"kind\": \"count\", \"rows\": \"/orders\"}}.")
NO_KIND = "{where}: the shape has no \"kind\": give one of {kinds}."
UNKNOWN_KIND = "{where}: the shape's kind is {value}, which is not one of {kinds}."

Checker = Callable[[Any, str], Any]
_POINTER_SUBJECTS = {ROWS: "the shape's \"rows\"", FIELD: "the shape's \"field\"", BY: "the shape's \"by\""}


def _pointer_checker(key: str) -> Checker:
    """The check of a top-level pointer key, naming it."""
    def check(value: Any, where: str) -> str:
        return checked_pointer(value, where, _POINTER_SUBJECTS[key])
    return check


CHECKERS: Dict[str, Checker] = {
    ROWS: _pointer_checker(ROWS), FIELD: _pointer_checker(FIELD), BY: _pointer_checker(BY),
    X: checked_x, Y: checked_y, LIMIT: checked_limit, COLUMNS: checked_columns, WHERE: checked_where,
    COMPARE: checked_compare,
}


def checked_shape(value: Any, *, where: str) -> Dict[str, Any]:
    """``value`` as a shape of PRD §5.6: a new plain dict. Refuses an unknown kind, an unknown or missing key, a
    pointer that is not a JSON Pointer, a bucket, an aggregate or a limit out of range, more than five ``where``
    tests. ``where`` names the feed in the sentence (for example "the feed 'orders_week'")."""
    kind = _kind_of(value, where)
    shape = checked_object(value, KEYS_OF[kind], where, f"the {kind} shape")
    for key in shape:
        if key in CHECKERS:
            shape[key] = CHECKERS[key](shape[key], where)
    if SORT in shape:
        shape[SORT] = checked_sort(shape[SORT], shape[COLUMNS], where)
    return shape


def _kind_of(value: Any, where: str) -> str:
    """The shape's kind, one of ``SHAPE_KINDS``."""
    if not isinstance(value, dict):
        raise ShapeRefused(NOT_AN_OBJECT.format(where=where, value=shown(value)))
    if KIND not in value:
        raise ShapeRefused(NO_KIND.format(where=where, kinds=listed(SHAPE_KINDS)))
    kind = value[KIND]
    if not isinstance(kind, str) or kind not in KEYS_OF:
        raise ShapeRefused(UNKNOWN_KIND.format(where=where, value=shown(kind), kinds=listed(SHAPE_KINDS)))
    return kind


__all__ = ["KEYS_OF", "NUMBER_KINDS", "SHAPE_KINDS", "checked_shape"]
