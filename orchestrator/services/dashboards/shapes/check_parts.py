"""PRD-300 §5.6: the parts of a shape that are objects or lists, each checked into a new plain value.

* ``x`` ``{field, bucket?}``: a ``series``' groups; ``bucket`` is one of ``BUCKETS``.
* ``y`` ``{agg, field?}``: what a group gives; ``agg`` is one of ``AGGREGATES`` and ``field`` is required unless it
  is ``count``.
* ``compare`` ``{field, bucket}``: the date field that says which period a row is in.
* ``limit``: a whole number from ``LIMIT_MIN`` to ``LIMIT_MAX``.
* ``columns``: ``COLUMNS_MIN`` to ``COLUMNS_MAX`` of ``{key, field}``; a key matches ``COLUMN_KEY_PATTERN``, each
  once.
* ``sort`` ``{by, order}``: ``by`` names a column's key; ``order`` is one of ``ORDERS``.

More chart kinds (14 Dec 2026):

* a ``grid``'s ``x`` (its columns) and ``group`` (its rows) are each ``{field, bucket?}``, and a grid's bucket may also
  be one of the cyclic buckets (``weekday``, ``hour_of_day``); the group never by ``hour_of_day`` (24 rows, more
  than a grid's ``GRID_GROUPS_MAX``): that goes on ``x``;
* a ``pairs``' ``x`` and ``y`` are each ``{field}`` alone: two numbers a row gives, never a bucket or an aggregate;
* ``trend`` ``{field, bucket}`` on a count, sum, avg, min or max: the date field and the size of its buckets.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

from services.a2ui_pages.chart_kinds import GRID_GROUPS_MAX
from services.dashboards.shapes.buckets import BUCKETS, GRID_BUCKETS, HOUR_OF_DAY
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
TREND_KEYS = ((FIELD, BUCKET), ())
PAIR_AXIS_KEYS = ((FIELD,), ())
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
GROUP_BY_HOUR = (f"{{where}}: the shape's \"group\" is by {HOUR_OF_DAY}, 24 rows, and a grid has at most "
                 f"{GRID_GROUPS_MAX}: put {HOUR_OF_DAY} on \"x\", the columns.")


def _checked_axis(value: Any, where: str, name: str, buckets: Tuple[str, ...]) -> Dict[str, Any]:
    """An axis ``{field, bucket?}`` named ``name`` in the sentences, its bucket one of ``buckets``."""
    axis = checked_object(value, X_KEYS, where, f"the shape's \"{name}\"")
    axis[FIELD] = checked_pointer(axis[FIELD], where, f"the field of the shape's \"{name}\"")
    if BUCKET in axis:
        axis[BUCKET] = checked_choice(axis[BUCKET], buckets, where, f"the bucket of the shape's \"{name}\"")
    return axis


def checked_x(value: Any, where: str) -> Dict[str, Any]:
    """A ``series``' ``x``."""
    return _checked_axis(value, where, "x", BUCKETS)


def checked_grid_x(value: Any, where: str) -> Dict[str, Any]:
    """A ``grid``'s ``x``, its columns: a dated or a cyclic bucket, or none."""
    return _checked_axis(value, where, "x", GRID_BUCKETS)


def checked_group(value: Any, where: str) -> Dict[str, Any]:
    """A ``grid``'s ``group``, its rows: as its ``x``, but never by the hour of the day."""
    group = _checked_axis(value, where, "group", GRID_BUCKETS)
    if group.get(BUCKET) == HOUR_OF_DAY:
        raise ShapeRefused(GROUP_BY_HOUR.format(where=where))
    return group


def checked_pair_axis(name: str) -> Any:
    """The check of a ``pairs``' ``x`` or ``y``, named ``name``: ``{field}`` alone."""
    def check(value: Any, where: str) -> Dict[str, Any]:
        axis = checked_object(value, PAIR_AXIS_KEYS, where, f"the shape's \"{name}\"")
        axis[FIELD] = checked_pointer(axis[FIELD], where, f"the field of the shape's \"{name}\"")
        return axis
    return check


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


def checked_trend(value: Any, where: str) -> Dict[str, Any]:
    """A number shape's ``trend``: the date field and the size of its buckets."""
    trend = checked_object(value, TREND_KEYS, where, "the shape's \"trend\"")
    trend[FIELD] = checked_pointer(trend[FIELD], where, "the field of the shape's \"trend\"")
    trend[BUCKET] = checked_choice(trend[BUCKET], BUCKETS, where, "the bucket of the shape's \"trend\"")
    return trend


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
    "AGGREGATES", "COLUMN_KEY_PATTERN", "GROUP_BY_HOUR", "LIMIT_MAX", "LIMIT_MIN", "ORDERS", "PAIR_AXIS_KEYS",
    "TREND_KEYS", "checked_columns", "checked_compare", "checked_grid_x", "checked_group", "checked_limit",
    "checked_pair_axis", "checked_sort", "checked_trend", "checked_x", "checked_y",
]
