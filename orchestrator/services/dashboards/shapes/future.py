"""PRD-300 §5.6: rows dated after ``now`` on an axis whose dated buckets keep only the newest.

A ``series`` with a dated bucket keeps its newest ``POINTS_MAX`` buckets, and a ``grid`` with a dated ``x`` keeps its
newest ``GRID_COLUMNS_MAX`` columns, so one row dated 2099 would push every real point off. A row dated after ``now``
is still drawn when the buckets, it included, fit: a due date, a renewal or a booking ahead is real data. Only when
the rows ahead would push the older buckets past the cap are the rows dated after ``now`` at that axis left out
(``present_rows``), and the caller counts them (the rows given less the rows kept) so the outcome says how many.

A ``compare`` needs none of this, since its stretches end at ``now`` (``aggregate.split_by_period``), and neither
does a ``trend``, whose buckets end at ``now``'s. A grid's dated ``group`` keeps the largest groups, never the
newest, so a row ahead pushes nothing off there. ``now`` is the caller's: nothing here reads a clock. A row with no
date at an axis is not ahead: it is kept, for each part to treat as before.

Pure: nothing it is given is changed.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.chart_kinds import GRID_COLUMNS_MAX
from services.dashboards.shapes.buckets import CYCLIC_BUCKETS, bucket_start, bucket_starts
from services.dashboards.shapes.check import FIELD, GRID, KIND, SERIES, X
from services.dashboards.shapes.groups import POINTS_MAX
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import date_of

BUCKET = "bucket"
# The kinds whose x keeps only its newest dated buckets, and how many.
NEWEST_KEPT = {SERIES: POINTS_MAX, GRID: GRID_COLUMNS_MAX}
Axis = Tuple[str, str, int]


def dated_axis(shape: Mapping[str, Any]) -> Optional[Axis]:
    """``(field, bucket, most kept)`` of a checked shape's x when it keeps only its newest dated buckets, else None."""
    most = NEWEST_KEPT.get(shape[KIND])
    bucket = shape[X].get(BUCKET) if most is not None else None
    if bucket is None or bucket in CYCLIC_BUCKETS:
        return None
    return shape[X][FIELD], bucket, most


def _fits(moments: Sequence[datetime], bucket: str, most: int) -> bool:
    """Whether the buckets from the oldest moment's to the newest's number at most ``most``: counted up to one more
    than ``most``, never further, however far apart they are."""
    first, last = bucket_start(min(moments), bucket), bucket_start(max(moments), bucket)
    return len(bucket_starts(first, last, bucket, most + 1)) <= most


def present_rows(rows: Sequence[Any], shape: Mapping[str, Any], now: datetime) -> List[Any]:
    """The rows in their order, less those dated after ``now`` at the shape's dated axis when, with them, its buckets
    would not fit (module docstring). A new list; the rows themselves are not copied."""
    axis = dated_axis(shape)
    if axis is None:
        return list(rows)
    field, bucket, most = axis
    dated = [(row, date_of(read_pointer(row, field))) for row in rows]
    moments = [moment for _, moment in dated if moment is not None]
    if not any(moment > now for moment in moments) or _fits(moments, bucket, most):
        return list(rows)
    return [row for row, moment in dated if moment is None or moment <= now]


__all__ = ["dated_axis", "present_rows"]
