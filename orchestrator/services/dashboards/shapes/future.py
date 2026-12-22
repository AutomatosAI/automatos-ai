"""PRD-300 §5.6: rows dated after ``now`` in a shape that buckets rows by time.

A shape buckets by time through a ``series``' ``x`` with a bucket, a ``compare`` and a ``trend``. A row whose date at
any of those fields is after ``now`` is left out of the whole shape (``present_rows``): one row dated 2099 can never
push every real point off a series, a figure and its course count the same rows, and the current bucket of a
``compare`` ends at ``now``. ``now`` is the caller's: nothing here reads a clock. A row with no date at a field is
not in the future: it is kept, for each part to treat as before. The caller counts the rows left out (the rows given
less the rows kept), so a feed's outcome can say how many.

Pure: nothing it is given is changed.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, List, Mapping, Sequence, Tuple

from services.dashboards.shapes.check import COMPARE, FIELD, KIND, SERIES, TREND, X
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import date_of

BUCKET = "bucket"
DATED_PARTS = (COMPARE, TREND)


def time_fields(shape: Mapping[str, Any]) -> Tuple[str, ...]:
    """The fields a checked shape buckets its rows by time at, each once, in the order the shape names them."""
    series = (shape[X][FIELD],) if shape[KIND] == SERIES and BUCKET in shape[X] else ()
    parts = tuple(shape[part][FIELD] for part in DATED_PARTS if part in shape)
    return tuple(dict.fromkeys(series + parts))


def is_future(row: Any, fields: Sequence[str], now: datetime) -> bool:
    """Whether the row's date at any of ``fields`` is after ``now``."""
    return any(_after(read_pointer(row, field), now) for field in fields)


def _after(found: Any, now: datetime) -> bool:
    """``found`` is a date after ``now``."""
    moment = date_of(found)
    return moment is not None and moment > now


def present_rows(rows: Sequence[Any], shape: Mapping[str, Any], now: datetime) -> List[Any]:
    """The rows not dated after ``now`` at any field the shape buckets by time, in their order; every row when it
    buckets by none. A new list; the rows themselves are not copied."""
    fields = time_fields(shape)
    if not fields:
        return list(rows)
    return [row for row in rows if not is_future(row, fields, now)]


__all__ = ["is_future", "present_rows", "time_fields"]
