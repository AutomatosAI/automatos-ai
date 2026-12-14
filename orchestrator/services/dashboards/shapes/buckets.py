"""PRD-300 §5.6: buckets, the periods a ``series`` groups its rows by and a ``compare`` splits them into.

A bucket is an hour, a day, a week (from Monday) or a month (from its first day), always in UTC. Its key, the ``x``
of a point, is the date its period starts on (``YYYY-MM-DD``) for a day, a week and a month, and the hour it starts
at (``YYYY-MM-DDTHH:00:00Z``) for an hour. Keys of one size sort in time order as text.

A grid shape (more chart kinds, 14 Dec 2026, the lead's ruling) also takes the two cyclic buckets, ``weekday`` and
``hour_of_day``: the day of the week (``Mon`` to ``Sun``) or the hour of the day (``00:00`` to ``23:00``) a row's date
falls in, in UTC, whatever its week or its day, so a heatmap shows when things happen. Their keys come in the cycle's
order (``cyclic_keys``). A series and a compare take only the four dated buckets.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from services.dashboards.shapes.values import as_utc

BUCKETS = ("hour", "day", "week", "month")
HOUR, DAY, WEEK, MONTH = BUCKETS
CYCLIC_BUCKETS = ("weekday", "hour_of_day")
WEEKDAY, HOUR_OF_DAY = CYCLIC_BUCKETS
GRID_BUCKETS = BUCKETS + CYCLIC_BUCKETS
WEEKDAY_KEYS: Tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
HOURS_IN_DAY = 24
HOUR_OF_DAY_KEYS: Tuple[str, ...] = tuple(f"{hour:02d}:00" for hour in range(HOURS_IN_DAY))
MONTHS_IN_YEAR = 12
HOUR_KEY_FORMAT = "%Y-%m-%dT%H:00:00Z"
DATE_KEY_FORMAT = "%Y-%m-%d"
STEP = {HOUR: timedelta(hours=1), DAY: timedelta(days=1), WEEK: timedelta(weeks=1)}


def bucket_start(moment: datetime, bucket: str) -> datetime:
    """The start, in UTC, of the ``bucket`` that holds ``moment``."""
    start = as_utc(moment).replace(minute=0, second=0, microsecond=0)
    if bucket == HOUR:
        return start
    start = start.replace(hour=0)
    if bucket == WEEK:
        return start - timedelta(days=start.weekday())
    if bucket == MONTH:
        return start.replace(day=1)
    return start


def previous_start(start: datetime, bucket: str) -> datetime:
    """The start of the bucket before the one that starts at ``start``."""
    if bucket != MONTH:
        return start - STEP[bucket]
    if start.month == 1:
        return start.replace(year=start.year - 1, month=MONTHS_IN_YEAR)
    return start.replace(month=start.month - 1)


def bucket_key(start: datetime, bucket: str) -> str:
    """A bucket's key, the ``x`` of its point (module docstring)."""
    return start.strftime(HOUR_KEY_FORMAT if bucket == HOUR else DATE_KEY_FORMAT)


def bucket_starts(first: Optional[datetime], last: datetime, bucket: str, most: int) -> List[datetime]:
    """The starts of the buckets from ``first``'s to ``last``'s (both bucket starts), oldest first, at most ``most``:
    the newest are kept. With no ``first``, exactly ``most`` buckets ending with ``last``'s."""
    start = last
    starts = [start]
    while (first is None or start > first) and len(starts) < most:
        start = previous_start(start, bucket)
        starts.append(start)
    return list(reversed(starts))


def cyclic_key(moment: datetime, bucket: str) -> str:
    """The key of the cyclic ``bucket`` (``weekday`` or ``hour_of_day``) that holds ``moment``, in UTC."""
    utc = as_utc(moment)
    return WEEKDAY_KEYS[utc.weekday()] if bucket == WEEKDAY else HOUR_OF_DAY_KEYS[utc.hour]


def cyclic_keys(bucket: str) -> Tuple[str, ...]:
    """Every key of the cyclic ``bucket``, in the cycle's order: Monday first, or midnight first."""
    return WEEKDAY_KEYS if bucket == WEEKDAY else HOUR_OF_DAY_KEYS


__all__ = [
    "BUCKETS", "CYCLIC_BUCKETS", "GRID_BUCKETS", "HOUR_OF_DAY", "HOUR_OF_DAY_KEYS", "WEEKDAY", "WEEKDAY_KEYS",
    "bucket_key", "bucket_start", "bucket_starts", "cyclic_key", "cyclic_keys", "previous_start",
]
