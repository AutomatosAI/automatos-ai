"""PRD-288 §11.1, §11.2 — a record type's field, and whether one value fits it.

``Field`` is one field of a declared record type (``declared.py`` reads them from a module's records files).
``stored_value(field, value)`` answers the form a value is stored in, or raises ``Unfit`` with the phrase that
says what the field takes:

* ``text``: text of at most 500 characters; ``long_text``: at most 20,000. No NUL (Postgres's JSON refuses it).
* ``number``: a finite JSON number, never true or false.
* ``boolean``: true or false.
* ``date``: ``YYYY-MM-DD``, a real day.
* ``datetime``: ISO 8601 with an offset, stored in UTC in one fixed form (``2026-12-03T09:30:00.000000Z``), so
  that text order is time order and a list sorts by it.
* ``choice``: one of the field's choices.
* ``record``: a record's id, stored in its canonical form. Whether that record exists, in the same module and
  workspace and of the right type, is the store's check (it needs the database).

``fits(field, value)`` says whether a stored value still fits its field: a read serves only those (§11.2).
Pure: no database.
"""
from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Mapping, Optional, Tuple

from services.marketplace_bundles.schema import is_plain_text

FIELD_TEXT, FIELD_LONG_TEXT, FIELD_NUMBER, FIELD_BOOLEAN = "text", "long_text", "number", "boolean"
FIELD_DATE, FIELD_DATETIME, FIELD_CHOICE, FIELD_RECORD = "date", "datetime", "choice", "record"
FIELD_TYPES = (FIELD_TEXT, FIELD_LONG_TEXT, FIELD_NUMBER, FIELD_BOOLEAN, FIELD_DATE, FIELD_DATETIME, FIELD_CHOICE,
               FIELD_RECORD)
TEXT_MAX = 500
LONG_TEXT_MAX = 20_000
# The longest ISO 8601 date and time read: a date, a time to the microsecond and an offset, with room to spare.
DATETIME_TEXT_MAX = 64
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
UTC_SUFFIX = "Z"
TIMESPEC = "microseconds"

IS_TEXT = "must be text of at most {limit} characters"
IS_NUMBER = "must be a number"
IS_BOOLEAN = "must be true or false"
IS_DATE = "must be a date written YYYY-MM-DD"
IS_DATETIME = "must be a date and time in ISO 8601 with its offset, such as 2026-12-03T09:30:00+00:00"
IS_CHOICE = "must be one of: {choices}"
IS_RECORD = "must be the id of a record"


@dataclass(frozen=True)
class Field:
    """One field of a record type: its name, label, type, whether it is required and sensitive, its choices (a
    ``choice`` field's; empty otherwise) and the type a ``record`` field points at (None otherwise)."""

    name: str
    label: str
    type: str
    required: bool
    sensitive: bool
    choices: Tuple[str, ...]
    of: Optional[str]


class Unfit(ValueError):
    """A value that does not fit its field; ``reason`` completes the sentence "The field <name> ..."."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _text(limit: int) -> Callable[[Field, Any], Any]:
    def check(field: Field, value: Any) -> Any:
        if not isinstance(value, str) or len(value) > limit or not is_plain_text(value):
            raise Unfit(IS_TEXT.format(limit=f"{limit:,}"))
        return value

    return check


def _number(field: Field, value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Unfit(IS_NUMBER)
    if isinstance(value, float) and not math.isfinite(value):
        raise Unfit(IS_NUMBER)
    return value


def _boolean(field: Field, value: Any) -> Any:
    if not isinstance(value, bool):
        raise Unfit(IS_BOOLEAN)
    return value


def _date(field: Field, value: Any) -> Any:
    if not isinstance(value, str) or _DATE.fullmatch(value) is None:
        raise Unfit(IS_DATE)
    try:
        date.fromisoformat(value)
    except ValueError:
        raise Unfit(IS_DATE) from None
    return value


def _datetime(field: Field, value: Any) -> Any:
    if not isinstance(value, str) or len(value) > DATETIME_TEXT_MAX:
        raise Unfit(IS_DATETIME)
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise Unfit(IS_DATETIME) from None
    if moment.utcoffset() is None:
        raise Unfit(IS_DATETIME)
    try:
        return utc_text(moment)
    except (OverflowError, ValueError):  # a moment near year 1 or 9999 that leaves the calendar in UTC
        raise Unfit(IS_DATETIME) from None


def _choice(field: Field, value: Any) -> Any:
    if not isinstance(value, str) or value not in field.choices:
        raise Unfit(IS_CHOICE.format(choices=", ".join(field.choices)))
    return value


def _record(field: Field, value: Any) -> Any:
    if not isinstance(value, str):
        raise Unfit(IS_RECORD)
    try:
        return str(uuid.UUID(value))
    except ValueError:
        raise Unfit(IS_RECORD) from None


_CHECKS: Mapping[str, Callable[[Field, Any], Any]] = {
    FIELD_TEXT: _text(TEXT_MAX), FIELD_LONG_TEXT: _text(LONG_TEXT_MAX), FIELD_NUMBER: _number,
    FIELD_BOOLEAN: _boolean, FIELD_DATE: _date, FIELD_DATETIME: _datetime, FIELD_CHOICE: _choice,
    FIELD_RECORD: _record,
}


def utc_text(moment: datetime) -> str:
    """``moment`` (with an offset) in UTC, in the one fixed form a record stores: text order is time order."""
    as_utc = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return f"{as_utc.isoformat(timespec=TIMESPEC)}{UTC_SUFFIX}"


def stored_value(field: Field, value: Any) -> Any:
    """``value`` in the form a record stores it in for ``field``; ``Unfit`` with what the field takes. ``value`` is
    never None here: an absent value is the caller's to judge (required or not)."""
    return _CHECKS[field.type](field, value)


def fits(field: Field, value: Any) -> bool:
    """Whether a stored ``value`` still fits ``field`` (a read serves only those)."""
    try:
        stored_value(field, value)
    except Unfit:
        return False
    return True


__all__ = [
    "FIELD_BOOLEAN", "FIELD_CHOICE", "FIELD_DATE", "FIELD_DATETIME", "FIELD_LONG_TEXT", "FIELD_NUMBER",
    "FIELD_RECORD", "FIELD_TEXT", "FIELD_TYPES", "LONG_TEXT_MAX", "TEXT_MAX", "Field", "Unfit", "fits",
    "stored_value", "utc_text",
]
