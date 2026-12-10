"""PRD-300 §5.6: the two shapes that group rows, ``series`` and ``top``.

``series`` groups the rows by ``x.field`` and gives ``{"points": [{"x", "y"}]}`` in order of ``x``:

* with a ``bucket``, ``x`` is the key of the row's bucket (``buckets.bucket_key``); a row with no date there is left
  out, and every empty bucket between the first and the last is filled (``y`` is 0 for ``count`` and ``sum``,
  nothing for the others);
* without one, ``x`` is the value as text (``values.key_text``); a row with none is left out. Keys that hold a
  number come first, in order of the number, then the others in order of their text.

At most ``POINTS_MAX`` points: the newest (the last in order) are kept.

``top`` groups the rows by the value at ``by`` (as text; a row without one is left out) and gives
``{"rows": [{"key", "value"}]}``, the largest value first, then by key, with nothing last, cut at ``limit``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.dashboards.shapes.aggregate import aggregate
from services.dashboards.shapes.buckets import bucket_key, bucket_start, previous_start
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import Number, date_of, key_text, number_of

POINTS_MAX = 366
FIELD, BUCKET, AGG = "field", "bucket", "agg"
X, Y, POINTS, ROWS, KEY, VALUE = "x", "y", "points", "rows", "key", "value"

SortKey = Tuple[int, Any, str]


def series_points(rows: Sequence[Any], x: Mapping[str, Any], y: Mapping[str, Any]) -> Dict[str, Any]:
    """A ``series``' shaped data (module docstring)."""
    if BUCKET in x:
        points = _bucketed_points(rows, x[FIELD], x[BUCKET], y)
    else:
        points = _keyed_points(rows, x[FIELD], y)
    return {POINTS: points}


def _bucketed_points(rows: Sequence[Any], field: str, bucket: str, y: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One point for each bucket from the first row's to the last row's, empty ones filled, the newest kept."""
    groups: Dict[datetime, List[Any]] = {}
    for row in rows:
        moment = date_of(read_pointer(row, field))
        if moment is not None:
            groups.setdefault(bucket_start(moment, bucket), []).append(row)
    if not groups:
        return []
    first, start = min(groups), max(groups)
    starts = [start]
    while start > first and len(starts) < POINTS_MAX:
        start = previous_start(start, bucket)
        starts.append(start)
    return [{X: bucket_key(each, bucket), Y: _y_of(groups.get(each, []), y)} for each in reversed(starts)]


def _keyed_points(rows: Sequence[Any], field: str, y: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """One point for each value at ``field``, as text, in the order of the module docstring, the last kept."""
    groups = _grouped(rows, field)
    keys = sorted(groups, key=natural_order)[-POINTS_MAX:]
    return [{X: key, Y: _y_of(groups[key], y)} for key in keys]


def top_rows(rows: Sequence[Any], by: str, y: Mapping[str, Any], limit: int) -> Dict[str, Any]:
    """A ``top``'s shaped data (module docstring)."""
    groups = _grouped(rows, by)
    ranked = sorted(((key, _y_of(members, y)) for key, members in groups.items()), key=_largest_first)
    return {ROWS: [{KEY: key, VALUE: value} for key, value in ranked[:limit]]}


def _grouped(rows: Sequence[Any], field: str) -> Dict[str, List[Any]]:
    """The rows by the value at ``field`` as text; a row with no such value is left out."""
    groups: Dict[str, List[Any]] = {}
    for row in rows:
        key = key_text(read_pointer(row, field))
        if key is not None:
            groups.setdefault(key, []).append(row)
    return groups


def _y_of(members: Sequence[Any], y: Mapping[str, Any]) -> Optional[Number]:
    """A group's ``y``: its aggregate over its rows."""
    return aggregate(members, y[AGG], y.get(FIELD))


def natural_order(key: str) -> SortKey:
    """How keys are ordered: those that hold a number first, by the number; then the rest by their text."""
    number = number_of(key)
    return (0, number, key) if number is not None else (1, 0, key)


def _largest_first(item: Tuple[str, Optional[Number]]) -> SortKey:
    """How ``top`` orders its groups: the largest value first, then by key; a group whose value is nothing last."""
    key, value = item
    return (0, -value, key) if value is not None else (1, 0, key)


__all__ = ["POINTS_MAX", "natural_order", "series_points", "top_rows"]
