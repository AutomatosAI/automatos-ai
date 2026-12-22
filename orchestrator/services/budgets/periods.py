"""The periods a spending limit counts in: UTC calendar days and months (PRD-307 §10.2)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Tuple

DAY = "day"
MONTH = "month"
DAY_KEY = "%Y-%m-%d"
MONTH_KEY = "%Y-%m"
PAST_ANY_MONTH = timedelta(days=32)


@dataclass(frozen=True)
class Period:
    """One UTC day or month: ``start`` is in it, ``end`` is when the next one starts."""

    kind: str
    key: str
    start: datetime
    end: datetime


def periods_at(at: datetime) -> Tuple[Period, Period]:
    """The UTC day and the UTC month ``at`` is in."""
    day = at.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    month = day.replace(day=1)
    next_month = (month + PAST_ANY_MONTH).replace(day=1)
    return (Period(DAY, day.strftime(DAY_KEY), day, day + timedelta(days=1)),
            Period(MONTH, month.strftime(MONTH_KEY), month, next_month))
