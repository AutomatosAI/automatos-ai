"""PRD-300 §5.6: the parts of a shape that are objects or lists, each checked into a new plain value.

* ``x`` ``{field, bucket?}``: a ``series``' groups; ``bucket`` is one of ``BUCKETS``.
* ``y`` ``{agg, field?}``: what a group gives; ``agg`` is one of ``AGGREGATES`` and ``field`` is required unless it
  is ``count``.
* ``compare`` ``{field, bucket}``: the date field that says which period a row is in.
* ``limit``: a whole number from ``LIMIT_MIN`` to ``LIMIT_MAX``.
* ``columns``: ``COLUMNS_MIN`` to ``COLUMNS_MAX`` of ``{key, field}``; a key matches ``COLUMN_KEY_PATTERN``, each
  once.
* ``sort`` ``{by, order}``: ``by`` names a column's key; ``order`` is one of ``ORDERS``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from services.dashboards.shapes.buckets import BUCKETS
from services.dashboards.shapes.check_common import (
    checked_choice, checked_object, checked_pointer, checked_whole, listed,
)
from services.dashboards.shapes.errors import ShapeRefused, shown

AGGREGATES = ("count", "sum", "avg", "min", "max")
COUNT = "count"
LIMIT_MIN, LIMIT_MAX = 1, 50
COLUMNS_MIN, COLUMNS_MAX = 1, 8
COLUMN_KEY_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
COLUMN_KEY = re.compile(COLUMN_KEY_PATTERN)
ORDERS = ("asc", "desc")
FIELD, BUCKET, AGG, KEY, BY, ORDER = "field", "bucket", "agg", "key", "by", "order"

X_KEYS = ((FIELD,), (BUCKET,))
Y_KEYS = ((AGG,), (FIELD,))
COMPARE_KEYS = ((FIELD, BUCKET), ())
COLUMN_KEYS = ((KEY, FIELD), ())
SORT_KEYS = ((BY, ORDER), ())

Y_NEEDS_FIELD = ("{where}: the shape's \"y\" is {agg} and gives no \"field\": every agg but count needs the "
                 "field it reads in each row.")
COLUMNS_NOT_A_LIST = (f"{{where}}: the shape's \"columns\" is {{value}}: it is a list of {COLUMNS_MIN} to "
                      f"{COLUMNS_MAX} columns, each {{{{\"key\", \"field\"}}}}.")
COLUMN_KEY_FORM = ("{where}: the key of column {place} is {value}: a column's key is a lower-case letter, then up "
                   "to 31 lower-case letters, digits or underscores.")
COLUMN_KEY_TWICE = "{where}: the key {value} is on two columns: each column's key appears once."
SORT_NOT_A_COLUMN = "{where}: the shape's \"sort\" is by {value}, which is not a column's key: it is one of {keys}."


def checked_x(value: Any, where: str) -> Dict[str, Any]:
    """A ``series``' ``x``."""
    subject = "the shape's \"x\""
    x = checked_object(value, X_KEYS, where, subject)
    x[FIELD] = checked_pointer(x[FIELD], where, "the field of the shape's \"x\"")
    if BUCKET in x:
        x[BUCKET] = checked_choice(x[BUCKET], BUCKETS, where, "the bucket of the shape's \"x\"")
    return x


def checked_y(value: Any, where: str) -> Dict[str, Any]:
    """A ``series``' or a ``top``'s ``y``."""
    y = checked_object(value, Y_KEYS, where, "the shape's \"y\"")
    y[AGG] = checked_choice(y[AGG], AGGREGATES, where, "the agg of the shape's \"y\"")
    if FIELD in y:
        y[FIELD] = checked_pointer(y[FIELD], where, "the field of the shape's \"y\"")
    elif y[AGG] != COUNT:
        raise ShapeRefused(Y_NEEDS_FIELD.format(where=where, agg=y[AGG]))
    return y


def checked_compare(value: Any, where: str) -> Dict[str, Any]:
    """A ``compare``: the date field and the size of the two periods."""
    compare = checked_object(value, COMPARE_KEYS, where, "the shape's \"compare\"")
    compare[FIELD] = checked_pointer(compare[FIELD], where, "the field of the shape's \"compare\"")
    compare[BUCKET] = checked_choice(compare[BUCKET], BUCKETS, where, "the bucket of the shape's \"compare\"")
    return compare


def checked_limit(value: Any, where: str) -> int:
    """A ``top``'s or a ``table``'s ``limit``."""
    return checked_whole(value, (LIMIT_MIN, LIMIT_MAX), where, "the shape's \"limit\"")


def checked_columns(value: Any, where: str) -> List[Dict[str, Any]]:
    """A ``table``'s ``columns``: each ``{key, field}``, each key once."""
    if not isinstance(value, list) or not COLUMNS_MIN <= len(value) <= COLUMNS_MAX:
        raise ShapeRefused(COLUMNS_NOT_A_LIST.format(where=where, value=_described_list(value)))
    columns = [_checked_column(item, place, where) for place, item in enumerate(value, start=1)]
    seen = set()
    for column in columns:
        if column[KEY] in seen:
            raise ShapeRefused(COLUMN_KEY_TWICE.format(where=where, value=shown(column[KEY])))
        seen.add(column[KEY])
    return columns


def _checked_column(value: Any, place: int, where: str) -> Dict[str, Any]:
    """One column: a key of the column form, and a pointer into a row."""
    column = checked_object(value, COLUMN_KEYS, where, f"column {place}")
    if not isinstance(column[KEY], str) or COLUMN_KEY.fullmatch(column[KEY]) is None:
        raise ShapeRefused(COLUMN_KEY_FORM.format(where=where, place=place, value=shown(column[KEY])))
    column[FIELD] = checked_pointer(column[FIELD], where, f"the field of column {place}")
    return column


def checked_sort(value: Any, columns: Sequence[Dict[str, Any]], where: str) -> Dict[str, Any]:
    """A ``table``'s ``sort``: by one of its columns' keys, in one of ``ORDERS``."""
    sort = checked_object(value, SORT_KEYS, where, "the shape's \"sort\"")
    keys = [column[KEY] for column in columns]
    if sort[BY] not in keys:
        raise ShapeRefused(SORT_NOT_A_COLUMN.format(where=where, value=shown(sort[BY]), keys=listed(keys)))
    sort[ORDER] = checked_choice(sort[ORDER], ORDERS, where, "the order of the shape's \"sort\"")
    return sort


def _described_list(value: Any) -> str:
    """How a refusal names a ``columns`` that is not a list of the right length."""
    if isinstance(value, list):
        return f"a list of {len(value)}"
    return shown(value)


__all__ = [
    "AGGREGATES", "COLUMN_KEY_PATTERN", "LIMIT_MAX", "LIMIT_MIN", "ORDERS", "checked_columns", "checked_compare",
    "checked_limit", "checked_sort", "checked_x", "checked_y",
]
