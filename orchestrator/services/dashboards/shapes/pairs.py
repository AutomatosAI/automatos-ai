"""PRD-300 more chart kinds (14 Dec 2026): the ``pairs`` shape, a scatter's points.

``{"kind": "pairs", "rows", "x": {"field"}, "y": {"field"}, "label"?: <pointer>, "where"?}`` gives
``{"points": [{"x", "y", "label"?}], "total"}``:

* each row whose ``x`` and ``y`` are both numbers (``values.number_of``: a number, or text that is only one) is one
  point, in the answer's order; any other row is skipped;
* ``label`` is the row's value at the label pointer as text (``values.key_text``), cut to ``POINT_X_MAX``
  characters, and left out when the row has none there;
* the first ``PAIRS_MAX`` points are kept, and ``total`` says how many rows gave two numbers, so a scatter can say
  "Showing 500 of 1,240";
* the data is never over ``size.SHAPED_MAX_BYTES``: where 500 points with long labels would be, points are dropped
  from the end until it fits, ``total`` unchanged, so the scatter's "Showing N of total" stays true. Every other
  shape is refused over the cap (``apply``); a pairs shape is cut, since its size comes from labels nobody chose.

Pure: nothing it is given is changed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from services.a2ui_pages.catalogue import POINT_X_MAX
from services.a2ui_pages.chart_kinds import PAIRS_MAX, POINT_LABEL, POINT_X, POINT_Y
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.size import SHAPED_MAX_BYTES, shaped_size
from services.dashboards.shapes.values import key_text, number_of, rounded

FIELD = "field"
POINTS, TOTAL = "points", "total"
# A point's bytes in the list are its own JSON and the comma before the next one.
POINT_SEPARATOR_BYTES = 1


def _pair_of(row: Any, x: str, y: str, label: Optional[str]) -> Optional[Dict[str, Any]]:
    """One row as a point, or None when its x or its y is not a number."""
    across, up = rounded(number_of(read_pointer(row, x))), rounded(number_of(read_pointer(row, y)))
    if across is None or up is None:
        return None
    point: Dict[str, Any] = {POINT_X: across, POINT_Y: up}
    named = key_text(read_pointer(row, label)) if label is not None else None
    if named:
        point[POINT_LABEL] = named[:POINT_X_MAX]
    return point


def _fitted(points: List[Dict[str, Any]], total: int) -> Dict[str, Any]:
    """The data with as many of ``points`` as fit within ``SHAPED_MAX_BYTES``, dropped from the end; a new dict."""
    over = shaped_size({POINTS: points, TOTAL: total}) - SHAPED_MAX_BYTES
    kept = len(points)
    while over > 0 and kept:
        kept -= 1
        over -= shaped_size(points[kept]) + POINT_SEPARATOR_BYTES
    return {POINTS: points[:kept], TOTAL: total}


def pairs_points(rows: Sequence[Any], x: Mapping[str, Any], y: Mapping[str, Any],
                 label: Optional[str]) -> Dict[str, Any]:
    """A ``pairs`` shape's data (module docstring): a new dict."""
    points: List[Dict[str, Any]] = []
    total = 0
    for row in rows:
        point = _pair_of(row, x[FIELD], y[FIELD], label)
        if point is None:
            continue
        total += 1
        if len(points) < PAIRS_MAX:
            points.append(point)
    return _fitted(points, total)


__all__ = ["pairs_points"]
