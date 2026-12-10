"""PRD-300 §5.6: buckets, the periods a ``series`` groups its rows by and a ``compare`` splits them into.

A bucket is an hour, a day, a week (from Monday) or a month (from its first day), always in UTC. Its key, the ``x``
of a point, is the date its period starts on (``YYYY-MM-DD``) for a day, a week and a month, and the hour it starts
at (``YYYY-MM-DDTHH:00:00Z``) for an hour. Keys of one size sort in time order as text.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from services.dashboards.shapes.values import as_utc

BUCKETS = ("hour", "day", "week", "month")
HOUR, DAY, WEEK, MONTH = BUCKETS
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


__all__ = ["BUCKETS", "bucket_key", "bucket_start", "previous_start"]
