"""The times of a schedule, on the clock of one place.

They are counted on the wall clock there, with no offset, and each is then one moment. So a time that the clocks skip in spring starts one
run, at the moment the clocks jump past it, and a time that comes twice in autumn starts one run, the first time. The cron
trigger of APScheduler is not used: on the night a time comes twice, it gives that same time for ever."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional
from zoneinfo import ZoneInfo

from croniter import croniter

FIELDS = 5
LOOKED_AT = 60  # times, to find the shortest gap between two
_CLOCKS_MOVE = timedelta(hours=3)  # more than any clock is moved at once
_DAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
_WORKDAYS = [1, 2, 3, 4, 5]


@dataclass(frozen=True)
class Slot:
    """One time of a schedule. ``local`` is what the clock on the wall says, and is the same for a time that comes twice."""

    local: str
    at: datetime


def _checked(at: Any) -> str:
    if not isinstance(at, str) or len(at.split()) != FIELDS:
        raise ValueError(f"It has to be {FIELDS} fields")
    if not croniter.is_valid(at):
        raise ValueError(f"“{at}” is not one")
    return at


def _slot(local: datetime, zone: str) -> Slot:
    return Slot(local.isoformat(timespec="minutes"), local.replace(tzinfo=ZoneInfo(zone), fold=0).astimezone(timezone.utc))


def latest(at: str, zone: str, after: datetime, until: datetime) -> Optional[Slot]:
    """The last time after ``after`` and no later than ``until``."""
    walk = croniter(at, until.astimezone(ZoneInfo(zone)).replace(tzinfo=None) + _CLOCKS_MOVE)
    while (slot := _slot(walk.get_prev(datetime), zone)).at > until:
        pass
    return slot if slot.at > after else None


def following(at: str, zone: str, after: datetime) -> Slot:
    """The first time after ``after``."""
    walk = croniter(at, after.astimezone(ZoneInfo(zone)).replace(tzinfo=None) - _CLOCKS_MOVE)
    while (slot := _slot(walk.get_next(datetime), zone)).at <= after:
        pass
    return slot


def shortest_gap(at: Any) -> timedelta:
    """Between two of its next times. A schedule that never comes, such as 30 February, is a ``ValueError``."""
    walk = croniter(_checked(at), datetime(2027, 1, 1))
    try:
        found = [walk.get_next(datetime) for _ in range(LOOKED_AT)]
    except ValueError as problem:
        raise ValueError(f"“{at}” never comes") from problem
    return min(later - earlier for earlier, later in zip(found, found[1:]))


def in_words(at: str, zone: str) -> str:
    """``Every Monday at 09:00, London time``. One that has no short words is given as it is written."""
    minute, hour, day, month, weekday = at.split()
    when = _of_the_day(minute, hour, weekday) if (day, month) == ("*", "*") else _of_the_month(minute, hour, day) if (month, weekday) == ("*", "*") else None
    return f"{when or f'At the times that “{at}” gives'}, {zone.split('/')[-1].replace('_', ' ')} time"


def _of_the_day(minute: str, hour: str, weekday: str) -> Optional[str]:
    if minute.isdigit() and hour.isdigit():
        return f"{_on(weekday)} at {int(hour):02}:{int(minute):02}"
    if weekday != "*":
        return None
    if hour == "*" and _steps_through(minute, 60):
        return f"Every {int(minute[2:])} minutes"
    if minute.isdigit() and (hour == "*" or _steps_through(hour, 24)):
        every = "Every hour" if hour == "*" else f"Every {int(hour[2:])} hours"
        return every if int(minute) == 0 else f"{every}, {int(minute)} minutes past"
    return None


def _steps_through(field: str, whole: int) -> bool:
    """``*/15``, and not ``*/25``: that one begins anew each hour, so it is not every 25 minutes."""
    every = field.removeprefix("*/")
    return field.startswith("*/") and every.isdigit() and int(every) > 1 and whole % int(every) == 0


def _of_the_month(minute: str, hour: str, day: str) -> Optional[str]:
    return f"On day {int(day)} of every month at {int(hour):02}:{int(minute):02}" if all(one.isdigit() for one in (minute, hour, day)) else None


def _on(weekday: str) -> str:
    from services.workflow_engine.words import listed

    days: List[Any] = croniter.expand(f"0 0 * * {weekday}")[0][4]
    if days == ["*"]:
        return "Every day"
    numbers = sorted({int(one) % 7 for one in days})
    return "Every weekday" if numbers == _WORKDAYS else f"Every {listed([_DAYS[one] for one in numbers])}"
