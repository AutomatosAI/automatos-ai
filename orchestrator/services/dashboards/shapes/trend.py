"""PRD-300 more chart kinds (14 Dec 2026): a figure's ``trend``, its recent course drawn as a small line under it.

A count, sum, avg, min or max shape may take ``"trend": {"field", "bucket"}``, of the same form as ``compare``: the
date field that says which bucket a row is in, and the size of the buckets (one of ``BUCKETS``). Its shaped data then
holds, beside the figure, ``"trend": [{"x", "y"}]``:

* exactly ``TREND_POINTS`` buckets, the last the one that holds ``now``, oldest first, each ``x`` the bucket's key
  (``buckets.bucket_key``);
* each ``y`` the shape's own agg over the rows of that bucket: 0 for a count or a sum of none, nothing for an avg,
  min or max of none (the page skips a point with no ``y``). A row with no date at the field, or outside the
  buckets, is in none.

Pure: nothing it is given is changed, and nothing here reads a clock.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from services.a2ui_pages.chart_kinds import POINT_X, POINT_Y, TREND_POINTS
from services.dashboards.shapes.aggregate import aggregate
from services.dashboards.shapes.buckets import bucket_key, bucket_start, bucket_starts
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import date_of

FIELD, BUCKET = "field", "bucket"


def trend_points(rows: Sequence[Any], agg: str, field: Optional[str], trend: Mapping[str, Any],
                 now: datetime) -> List[Dict[str, Any]]:
    """A number shape's ``trend`` (module docstring): a new list of ``TREND_POINTS`` points."""
    bucket = trend[BUCKET]
    starts = bucket_starts(None, bucket_start(now, bucket), bucket, TREND_POINTS)
    members: Dict[datetime, List[Any]] = {start: [] for start in starts}
    for row in rows:
        moment = date_of(read_pointer(row, trend[FIELD]))
        start = bucket_start(moment, bucket) if moment is not None else None
        if start in members:
            members[start].append(row)
    return [{POINT_X: bucket_key(start, bucket), POINT_Y: aggregate(members[start], agg, field)} for start in starts]


__all__ = ["trend_points"]
