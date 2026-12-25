"""Which days a query asks a date column about, read from its SQL.

A query names a day (``shipped_on = '2026-10-05'``) or a period: ``>= '2026-10-01' AND
< '2026-11-01'``, ``BETWEEN '2026-10-01' AND '2026-10-31'``. Whether 0 rows means "none" or
"not yet" turns on the last of those days, not the first: a period that has started may
still fill. Only dates written out are read, with an ``INTERVAL`` added to or taken from them.
"""
from __future__ import annotations

import re
from calendar import monthrange
from datetime import date, timedelta
from typing import List, NamedTuple, Optional, Tuple

_UNIT_DAYS = {"day": 1, "week": 7}
_UNIT_MONTHS = {"month": 1, "quarter": 3, "year": 12}
_UNITS = "|".join([*_UNIT_DAYS, *_UNIT_MONTHS])
# ``'2026-10-05'``, ``DATE '2026-10-05'``, ``CAST('2026-10-05' AS DATE)``, ``'2026-10-05'::date``;
# then any ``+ INTERVAL '1 month'``. Two groups: the date, and what is added to it.
_DATE = (
    r"\(?\s*(?:CAST\(\s*)?(?:DATE\s*)?'(\d{4}-\d{2}-\d{2})[^']*'(?:\s*AS\s+[\w ]+\))?(?:::\w+)?"
    rf"((?:\s*[+-]\s*INTERVAL\s*'?\d+'?\s*(?:{_UNITS})s?'?)*)"
)
_SHIFTS = re.compile(rf"([+-])\s*INTERVAL\s*'?(\d+)'?\s*({_UNITS})", re.IGNORECASE)
_FROM = re.compile(r"\b(\w+)\s*(=|>=|>|\bBETWEEN\b)\s*" + _DATE, re.IGNORECASE)
_UNTIL = re.compile(r"\b(\w+)\s*(<=|<)\s*" + _DATE, re.IGNORECASE)
_BETWEEN = re.compile(r"\b(\w+)\s+BETWEEN\s+" + _DATE + r"\s*\)?\s+AND\s+" + _DATE, re.IGNORECASE)


class AskedDates(NamedTuple):
    """The first and last day a query asks ``column`` about; one day when it names no end."""

    column: str
    first: date
    last: date


def _plus(day: date, count: int, unit: str) -> date:
    """``day`` moved by ``count`` units, as SQL does it: a month on from 31 January is the
    last day of February."""
    if unit in _UNIT_DAYS:
        return day + timedelta(days=count * _UNIT_DAYS[unit])
    years, month = divmod(day.month - 1 + count * _UNIT_MONTHS[unit], 12)
    year = day.year + years
    return date(year, month + 1, min(day.day, monthrange(year, month + 1)[1]))


def _day(written: str, shifts: str) -> Optional[date]:
    """The day a written date and what is added to it come to, or None when there is no such day."""
    try:
        day = date.fromisoformat(written)
        for sign, count, unit in _SHIFTS.findall(shifts):
            day = _plus(day, int(f"{sign}{count}"), unit.lower())
    except (ValueError, OverflowError):
        return None
    return day


def _ends(sql: str) -> List[Tuple[str, date]]:
    """Each (column, last day included) that a ``<``, a ``<=`` or a BETWEEN sets."""
    ends = [(column, _day(written, shifts), operator == "<")
            for column, operator, written, shifts in _UNTIL.findall(sql)]
    ends += [(column, _day(written, shifts), False) for column, _, _, written, shifts in _BETWEEN.findall(sql)]
    return [
        (column.lower(), day - timedelta(days=1) if excluded else day)
        for column, day, excluded in ends if day and day > date.min
    ]


def dates_asked(sql: str) -> List[AskedDates]:
    """Every day or period ``sql`` compares a column with, in the order written. A period
    ends at the nearest end the query sets for that column on or after its start."""
    ends = _ends(sql)
    asked: List[AskedDates] = []
    for column, operator, written, shifts in _FROM.findall(sql):
        first = _day(written, shifts)
        if first is None:
            continue
        after = [end for name, end in ends if name == column.lower() and end >= first]
        asked.append(AskedDates(column, first, first if operator == "=" else min(after, default=first)))
    return asked


def last_day_of(column: str, first_recorded: str, last_recorded: str, day: date) -> date:
    """The last day a row dated ``day`` stands for. In a column that holds the first day of
    each month (or of a quarter or a year, when its name says so) that is the period's last
    day; so it is in one named for weeks. In any other column it is ``day`` itself."""
    unit = next((u for u in ("week", "quarter", "year") if u in column.lower().split("_")), "month")
    dated_by_month = all(text[8:10] == "01" for text in (first_recorded, last_recorded, day.isoformat()))
    if unit != "week" and not dated_by_month:
        return day
    try:
        return _plus(day, 1, unit) - timedelta(days=1)
    except (ValueError, OverflowError):  # past the last day a date can hold
        return day
