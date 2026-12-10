"""PRD-300 §5.5: time words, the one way a feed's parameter or a shape's ``where`` names a moment.

A time word is ``{"time": "now" | "start_of_day" | "start_of_week" | "start_of_month", "offset_days"?: n,
"as"?: "iso" | "date" | "unix"}``. It is resolved at each run, against the ``now`` the caller passes (nothing here
reads a clock): the start of the day, the week (a Monday) or the month that holds ``now``, in UTC, or ``now``
itself; then ``offset_days`` days added (a whole number from ``OFFSET_DAYS_MIN`` to ``OFFSET_DAYS_MAX``); then
written as ISO text (``2026-12-07T00:00:00Z``), a date (``2026-12-07``) or whole seconds since 1970. The default is
ISO text.

In a feed's parameters, a dict that has the key ``time`` and no key outside the three is meant as a time word, and
must be a valid one, at any depth. Any other dict is a plain parameter and is left alone.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Dict, Mapping

from services.dashboards.shapes.check_common import listed
from services.dashboards.shapes.errors import ShapeRefused, shown
from services.dashboards.shapes.values import as_utc

TIME_WORDS = ("now", "start_of_day", "start_of_week", "start_of_month")
TIME_FORMATS = ("iso", "date", "unix")
NOW, START_OF_DAY, START_OF_WEEK, START_OF_MONTH = TIME_WORDS
ISO, DATE, UNIX = TIME_FORMATS
TIME_KEY, OFFSET_KEY, AS_KEY = "time", "offset_days", "as"
TIME_WORD_KEYS = frozenset((TIME_KEY, OFFSET_KEY, AS_KEY))
OFFSET_DAYS_MIN, OFFSET_DAYS_MAX = -3660, 3660
ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
DATE_FORMAT = "%Y-%m-%d"
# A feed's parameters are a small object; deeper than this is refused rather than walked.
PARAMS_MAX_DEPTH = 16

NOT_A_TIME_WORD = ("{where}: {value} is not a time word: a time word is an object such as "
                   "{{\"time\": \"start_of_week\", \"offset_days\": -7}}.")
TIME_WORD_KEY = ("{where}: the time word has the key {key}, which a time word does not have: it has \"time\" and, "
                 "optionally, \"offset_days\" and \"as\".")
NO_TIME = "{where}: the time word has no \"time\": give one of {words}."
UNKNOWN_TIME = "{where}: the time word's \"time\" is {value}, which is not one of {words}."
BAD_OFFSET = ("{where}: the time word's \"offset_days\" is {value}: it is a whole number of days from "
              f"{OFFSET_DAYS_MIN} to {OFFSET_DAYS_MAX}.")
UNKNOWN_FORMAT = "{where}: the time word's \"as\" is {value}, which is not one of {formats}."
PARAMS_NOT_AN_OBJECT = ("{where}: the parameters are {value}: a feed's parameters are an object of names and "
                        "values.")
PARAMS_TOO_DEEP = (f"{{where}}: the parameters are nested more than {PARAMS_MAX_DEPTH} levels deep: keep a feed's "
                   "parameters to the few the action takes.")
PARAMETER_WHERE = "{where}, the parameter {path}"


def meant_as_time_word(value: Any) -> bool:
    """True for a dict that has the key "time" and no key outside {"time", "offset_days", "as"}."""
    return isinstance(value, dict) and TIME_KEY in value and all(key in TIME_WORD_KEYS for key in value)


def checked_time_word(value: Any, *, where: str) -> Dict[str, Any]:
    """``value`` as a valid time word: a new dict with ``time`` and, when given, ``offset_days`` (an int) and
    ``as``. ``ShapeRefused`` naming ``where`` and the key that is wrong otherwise."""
    if not isinstance(value, dict):
        raise ShapeRefused(NOT_A_TIME_WORD.format(where=where, value=shown(value)))
    extra = next((key for key in value if key not in TIME_WORD_KEYS), None)
    if extra is not None:
        raise ShapeRefused(TIME_WORD_KEY.format(where=where, key=shown(extra)))
    if TIME_KEY not in value:
        raise ShapeRefused(NO_TIME.format(where=where, words=listed(TIME_WORDS)))
    if value[TIME_KEY] not in TIME_WORDS:
        raise ShapeRefused(UNKNOWN_TIME.format(where=where, value=shown(value[TIME_KEY]), words=listed(TIME_WORDS)))
    checked: Dict[str, Any] = {TIME_KEY: value[TIME_KEY]}
    if OFFSET_KEY in value:
        checked[OFFSET_KEY] = _checked_offset(value[OFFSET_KEY], where)
    if AS_KEY in value:
        checked[AS_KEY] = _checked_format(value[AS_KEY], where)
    return checked


def _checked_format(value: Any, where: str) -> str:
    """``as``: one of ``TIME_FORMATS``."""
    if value not in TIME_FORMATS:
        raise ShapeRefused(UNKNOWN_FORMAT.format(where=where, value=shown(value), formats=listed(TIME_FORMATS)))
    return value


def _checked_offset(value: Any, where: str) -> int:
    """``offset_days`` as an int: a whole number (``7.0`` counts) within the bounds, never a boolean."""
    whole = isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
    if isinstance(value, bool) or not whole or not OFFSET_DAYS_MIN <= value <= OFFSET_DAYS_MAX:
        raise ShapeRefused(BAD_OFFSET.format(where=where, value=shown(value)))
    return int(value)


def time_word_moment(word: Mapping[str, Any], now: datetime) -> datetime:
    """The moment a checked time word names at ``now``, in UTC: the start of its period, plus its offset."""
    moment = as_utc(now)
    time = word[TIME_KEY]
    if time != NOW:
        moment = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    if time == START_OF_WEEK:
        moment = moment - timedelta(days=moment.weekday())
    elif time == START_OF_MONTH:
        moment = moment.replace(day=1)
    return moment + timedelta(days=word.get(OFFSET_KEY, 0))


def resolve_time_word(word: Mapping[str, Any], now: datetime) -> Any:
    """The time word's value at ``now``: ISO text, a date text, or whole seconds since 1970, by its ``as``
    (ISO by default). ``ShapeRefused`` for a word that is not valid."""
    checked = checked_time_word(dict(word) if isinstance(word, Mapping) else word, where="the time word")
    moment = time_word_moment(checked, now)
    written_as = checked.get(AS_KEY, ISO)
    if written_as == UNIX:
        return math.floor(moment.timestamp())
    return moment.strftime(DATE_FORMAT if written_as == DATE else ISO_FORMAT)


def checked_params(params: Any, *, where: str) -> Dict[str, Any]:
    """A feed's parameters: an object (or nothing: {}), every dict in it that is meant as a time word valid, at any
    depth. A new dict; ``ShapeRefused`` naming ``where`` and the parameter otherwise."""
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ShapeRefused(PARAMS_NOT_AN_OBJECT.format(where=where, value=shown(params)))
    return {key: _checked_param(item, str(key), where, 1) for key, item in params.items()}


def _checked_param(value: Any, path: str, where: str, depth: int) -> Any:
    """One parameter's value, walked: a time word checked, an object or a list walked, anything else as it is."""
    if depth > PARAMS_MAX_DEPTH:
        raise ShapeRefused(PARAMS_TOO_DEEP.format(where=where))
    if meant_as_time_word(value):
        return checked_time_word(value, where=PARAMETER_WHERE.format(where=where, path=shown(path)))
    if isinstance(value, dict):
        return {key: _checked_param(item, f"{path}.{key}", where, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_checked_param(item, f"{path}[{index}]", where, depth + 1) for index, item in enumerate(value)]
    return value


def resolved_params(params: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
    """``params`` with every time word, at any depth, replaced by its value at ``now``. Anything else is left as it
    is. A new dict; ``params`` is not changed."""
    return {key: _resolved(item, now, 1) for key, item in params.items()}


def _resolved(value: Any, now: datetime, depth: int) -> Any:
    """One parameter's value with its time words resolved."""
    if depth > PARAMS_MAX_DEPTH:
        raise ShapeRefused(PARAMS_TOO_DEEP.format(where="the feed's parameters"))
    if meant_as_time_word(value):
        return resolve_time_word(value, now)
    if isinstance(value, dict):
        return {key: _resolved(item, now, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolved(item, now, depth + 1) for item in value]
    return value


__all__ = [
    "TIME_FORMATS", "TIME_WORDS", "checked_params", "checked_time_word", "meant_as_time_word", "resolve_time_word",
    "resolved_params", "time_word_moment",
]
