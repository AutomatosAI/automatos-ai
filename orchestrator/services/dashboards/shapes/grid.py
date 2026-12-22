"""PRD-300 more chart kinds (14 Dec 2026): the ``grid`` shape, a heatmap's cells (and a stack's parts from one feed).

``{"kind": "grid", "rows", "x": {field, bucket?}, "group": {field, bucket?}, "y": {agg, field?}, "where"?}`` gives
``{"points": [{"x", "group", "y"}], "total"}``: one number for each column (``x``) and row (``group``).

* **An axis** reads each row's value at its field: with a dated bucket the key of the bucket its date is in
  (``buckets.bucket_key``), with a cyclic bucket (``weekday``, ``hour_of_day``) the day of the week or the hour of
  the day (``buckets.cyclic_key``), and without one the value as text (``values.key_text``), cut to the
  catalogue's ``POINT_X_MAX`` characters (a point's x and group take no more). A row with nothing there is left
  out.
* **The columns**: dated ones from the first to the last, each empty bucket between filled, the newest
  ``GRID_COLUMNS_MAX`` kept; cyclic ones every key of the cycle, in its order; any others in ``natural_order``, the
  last ``GRID_COLUMNS_MAX`` kept.
* **The rows**: the ``GRID_GROUPS_MAX`` groups with the largest total (the agg over all their rows) kept; bucketed
  ones then in time (or the cycle's) order, the others largest first. ``total`` is how many groups there are in all.
* **The cells**: the agg over the rows of each column and row. A pair with no rows is 0 for count and sum, and left
  out for avg, min and max, as is a cell whose agg is nothing.

Pure: nothing it is given is changed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.catalogue import POINT_X_MAX
from services.a2ui_pages.chart_kinds import GRID_COLUMNS_MAX, GRID_GROUPS_MAX, POINT_GROUP, POINT_X, POINT_Y
from services.dashboards.shapes.aggregate import aggregate
from services.dashboards.shapes.buckets import (
    CYCLIC_BUCKETS, bucket_key, bucket_start, bucket_starts, cyclic_key, cyclic_keys,
)
from services.dashboards.shapes.groups import largest_first, natural_order
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import date_of, key_text

FIELD, BUCKET, AGG = "field", "bucket", "agg"
POINTS, TOTAL = "points", "total"
EMPTY_IS_ZERO = ("count", "sum")

Cell = Tuple[str, str]


def _key_of(row: Any, axis: Mapping[str, Any]) -> Optional[str]:
    """The row's key on ``axis`` (module docstring), or None when it has none."""
    found = read_pointer(row, axis[FIELD])
    bucket = axis.get(BUCKET)
    if bucket is None:
        text = key_text(found)
        return None if text is None else text[:POINT_X_MAX]
    moment = date_of(found)
    if moment is None:
        return None
    return cyclic_key(moment, bucket) if bucket in CYCLIC_BUCKETS else bucket_key(bucket_start(moment, bucket), bucket)


def _dated_keys(keys: Sequence[str], bucket: str, most: int) -> List[str]:
    """Every bucket's key from the first of ``keys`` to the last, the newest ``most`` kept."""
    starts = [date_of(key) for key in keys]
    known = [start for start in starts if start is not None]
    if not known:
        return []
    return [bucket_key(start, bucket) for start in bucket_starts(min(known), max(known), bucket, most)]


def _column_keys(seen: Sequence[str], axis: Mapping[str, Any]) -> List[str]:
    """The grid's columns (module docstring)."""
    bucket = axis.get(BUCKET)
    if bucket in CYCLIC_BUCKETS:
        return list(cyclic_keys(bucket))
    if bucket is not None:
        return _dated_keys(seen, bucket, GRID_COLUMNS_MAX)
    return sorted(seen, key=natural_order)[-GRID_COLUMNS_MAX:]


def _in_axis_order(keys: Sequence[str], axis: Mapping[str, Any]) -> List[str]:
    """Bucketed keys in time (or the cycle's) order."""
    bucket = axis[BUCKET]
    if bucket in CYCLIC_BUCKETS:
        cycle = cyclic_keys(bucket)
        return sorted(keys, key=cycle.index)
    return sorted(keys)


def _group_keys(members: Mapping[str, List[Any]], axis: Mapping[str, Any], y: Mapping[str, Any]) -> List[str]:
    """The grid's rows (module docstring): the largest totals kept, in their order."""
    ranked = sorted(((key, aggregate(rows, y[AGG], y.get(FIELD))) for key, rows in members.items()),
                    key=largest_first)
    kept = [key for key, _ in ranked[:GRID_GROUPS_MAX]]
    return _in_axis_order(kept, axis) if axis.get(BUCKET) is not None else kept


def _sorted_rows(rows: Sequence[Any], x: Mapping[str, Any],
                 group: Mapping[str, Any]) -> Tuple[Dict[Cell, List[Any]], Dict[str, List[Any]]]:
    """The rows by their cell, and by their group; a row with no column or no group is left out."""
    cells: Dict[Cell, List[Any]] = {}
    groups: Dict[str, List[Any]] = {}
    for row in rows:
        column, row_group = _key_of(row, x), _key_of(row, group)
        if column is not None and row_group is not None:
            cells.setdefault((column, row_group), []).append(row)
            groups.setdefault(row_group, []).append(row)
    return cells, groups


def _cell(column: str, row_group: str, members: Optional[List[Any]],
          y: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """One cell's point, or None when it is left out (module docstring)."""
    if not members and y[AGG] not in EMPTY_IS_ZERO:
        return None
    value = aggregate(members or [], y[AGG], y.get(FIELD))
    return None if value is None else {POINT_X: column, POINT_GROUP: row_group, POINT_Y: value}


def grid_points(rows: Sequence[Any], x: Mapping[str, Any], group: Mapping[str, Any],
                y: Mapping[str, Any]) -> Dict[str, Any]:
    """A ``grid`` shape's data (module docstring): a new dict, the points column by column, each column's rows in
    the rows' order."""
    cells, groups = _sorted_rows(rows, x, group)
    if not cells:
        return {POINTS: [], TOTAL: 0}
    columns = _column_keys(sorted({column for column, _ in cells}), x)
    row_groups = _group_keys(groups, group, y)
    points = [_cell(column, row_group, cells.get((column, row_group)), y)
              for column in columns for row_group in row_groups]
    return {POINTS: [point for point in points if point is not None], TOTAL: len(groups)}


__all__ = ["grid_points"]
