"""PRD-300 §5.6: what counts as a number, a date, a key and a cell when a shape reads an answer.

* **A number** is an int or a float, or text that holds one (``"12.50"`` is 12.5). A boolean is not a number, and
  NaN and infinity are not numbers. A result is rounded to at most ``DECIMALS`` decimal places. Text may also be
  written as people write figures (``_formatted_number``): digits grouped in threes by commas or by spaces, never
  mixed (``"1,200.00"``, ``"1 200"``); one currency sign or one of ``CURRENCY_CODES`` before or after
  (``"$1,200"``, ``"€5"``, ``"5 EUR"``); a percent sign after (``"12%"`` is 12); and an accounting negative in
  brackets (``"(300)"`` is -300). Anything that could be read two ways is not a number: a comma that does not group
  three digits (``"1,5"``), two signs, a currency and a percent together, an exponent with any of these.
* **A date** is ISO 8601 text (a date alone is midnight; no zone means UTC), or a number of seconds since 1970 (one
  above ``MILLISECONDS_ABOVE`` is milliseconds). Text that holds only a number is not read as a date: an answer's
  ``"2026"`` is a year written as text, not 2,026 seconds after 1970. Everything is compared in UTC.
* **A key** (a group of ``series`` without a bucket, or of ``top``) is the value as text: text as it is, a whole
  number without a point, ``true`` or ``false``. An object, a list or nothing has no key.
* **A cell** of a ``table`` is text (cut at ``TEXT_MAX_CHARS``), a number, a boolean or nothing.

Every function here is pure and never raises: a value that is not what is asked for is simply ``None``.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Optional, Union

Number = Union[int, float]

DECIMALS = 6
TEXT_MAX_CHARS = 500
NUL = "\x00"  # a NUL character: Postgres JSONB cannot store one
# Longer text is not read as a number or a date: it is not one, and a very long run of digits is slow to convert.
NUMBER_TEXT_MAX_CHARS = 64
DATE_TEXT_MAX_CHARS = 64
MILLISECONDS_ABOVE = 100_000_000_000
MILLISECONDS_PER_SECOND = 1000
NUMBER_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
WHOLE_NUMBER_TEXT = re.compile(r"[+-]?\d+")
CURRENCY_SIGNS = "$€£¥"
# The ISO 4217 codes a figure is commonly written with; any other three letters are not read as a currency.
CURRENCY_CODES = frozenset((
    "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "CNY", "HKD", "SGD", "INR", "SEK", "NOK", "DKK", "PLN",
    "CZK", "HUF", "BRL", "MXN", "ZAR", "AED", "SAR", "KRW",
))
# A figure as people write it (module docstring): the parts are checked against each other in ``_formatted_number``.
_MARK = rf"[{re.escape(CURRENCY_SIGNS)}]|[A-Z]{{3}}"
FORMATTED_NUMBER_TEXT = re.compile(
    rf"(?P<open>\()?(?P<lead>[+-])?(?:(?P<before>{_MARK}) ?)?(?P<inner>[+-])?"
    r"(?P<digits>[0-9]{1,3}(?P<sep>[, \u00a0\u202f])[0-9]{3}(?:(?P=sep)[0-9]{3})*|[0-9]+)(?P<fraction>\.[0-9]+)?"
    rf"(?: ?(?P<after>{_MARK})| ?(?P<percent>%))?(?P<close>\))?")
MINUS = "-"
TRUE_TEXT, FALSE_TEXT = "true", "false"

TEXT, NUMBER, BOOLEAN, NOTHING, OBJECT, LIST, OTHER = (
    "text", "number", "boolean", "nothing", "object", "list", "other")


def number_of(value: Any) -> Optional[Number]:
    """``value`` as a number, or None when it is not one (module docstring)."""
    return _number(value, formatted=True)


def plain_number_of(value: Any) -> Optional[Number]:
    """``value`` as a number written plainly (digits with an optional sign, point and exponent), or None: what an
    ``is`` test compares, so "5%" or "$5" is never equal to 5 there."""
    return _number(value, formatted=False)


def _number(value: Any, formatted: bool) -> Optional[Number]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _number_in_text(value.strip(), formatted)
    return None


def _number_in_text(text: str, formatted: bool) -> Optional[Number]:
    """The number ``text`` holds, or None: digits with an optional sign, point and exponent, or (``formatted``) a
    figure as people write it (``_formatted_number``); nothing else."""
    if len(text) > NUMBER_TEXT_MAX_CHARS:
        return None
    if NUMBER_TEXT.fullmatch(text) is None:
        return _formatted_number(text) if formatted else None
    if WHOLE_NUMBER_TEXT.fullmatch(text) is not None:
        return int(text)
    number = float(text)
    return number if math.isfinite(number) else None


def _formatted_number(text: str) -> Optional[Number]:
    """The number a figure written as people write it holds (module docstring), or None when it could be read two
    ways."""
    found = FORMATTED_NUMBER_TEXT.fullmatch(text)
    if found is None or not _parts_agree(found):
        return None
    plain = found["digits"].replace(found["sep"] or ",", "") + (found["fraction"] or "")
    number: Number = int(plain) if found["fraction"] is None else float(plain)
    negative = found["open"] is not None or MINUS in (found["lead"], found["inner"])
    return -number if negative else number


def _parts_agree(found: "re.Match[str]") -> bool:
    """A figure's parts allow one reading only: both brackets or none, and no sign inside them; at most one sign;
    at most one currency, a known one, and never with a percent sign."""
    if (found["open"] is None) != (found["close"] is None):
        return False
    signs = [sign for sign in (found["lead"], found["inner"]) if sign is not None]
    if len(signs) > (0 if found["open"] is not None else 1):
        return False
    currencies = [mark for mark in (found["before"], found["after"]) if mark is not None]
    if len(currencies) > 1 or not all(_is_currency(mark) for mark in currencies):
        return False
    return not (currencies and found["percent"] is not None) and _digits_agree(found, bool(currencies))


def _digits_agree(found: "re.Match[str]", with_currency: bool) -> bool:
    """The digits allow one reading only: a grouped figure never starts its first group with 0 ("0,500" and
    "007 123" are not grouped thousands), and a currency figure with a point and exactly three digits after it but
    no grouping ("€1.234", "1.200 €") may be written with a point for thousands, so it is not read."""
    if found["sep"] is not None and found["digits"].startswith("0"):
        return False
    fraction = found["fraction"]
    return not (with_currency and found["sep"] is None and fraction is not None and len(fraction) == 4)


def _is_currency(mark: str) -> bool:
    """A currency sign, or one of ``CURRENCY_CODES``."""
    return mark in CURRENCY_SIGNS or mark in CURRENCY_CODES


def rounded(number: Optional[Number]) -> Optional[Number]:
    """A result as a shape gives it: an int as it is, a float at most ``DECIMALS`` places (never -0.0), and
    nothing for nothing or for a float that is not finite (a sum can overflow)."""
    if number is None or isinstance(number, int):
        return number
    if not math.isfinite(number):
        return None
    return round(number, DECIMALS) + 0.0


def date_of(value: Any) -> Optional[datetime]:
    """``value`` as a moment in UTC, or None when it is not a date (module docstring)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _date_of_number(value)
    if isinstance(value, str) and len(value) <= DATE_TEXT_MAX_CHARS:
        try:
            return as_utc(datetime.fromisoformat(value))
        except (ValueError, OverflowError):
            return None
    return None


def _date_of_number(number: Number) -> Optional[datetime]:
    """Seconds since 1970 (milliseconds above ``MILLISECONDS_ABOVE``) as a moment in UTC, or None out of range."""
    if isinstance(number, float) and not math.isfinite(number):
        return None
    try:
        seconds = number / MILLISECONDS_PER_SECOND if number > MILLISECONDS_ABOVE else number
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def as_utc(moment: datetime) -> datetime:
    """``moment`` in UTC: a moment with no zone is taken to be in UTC already. ``OverflowError`` when moving it to
    UTC leaves the years a datetime holds (``0001-01-01T00:00:00+05:00``): ``date_of`` catches it."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def key_text(value: Any) -> Optional[str]:
    """``value`` as a group's key (module docstring), cut at ``TEXT_MAX_CHARS``, without NUL characters (which
    the stored JSON cannot hold); None when it has none."""
    if isinstance(value, str):
        return value.replace(NUL, "")[:TEXT_MAX_CHARS]
    if isinstance(value, bool):
        return TRUE_TEXT if value else FALSE_TEXT
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return str(int(value)) if value.is_integer() else repr(value)
    return None


def cell_of(value: Any) -> Any:
    """``value`` as a table's cell: text cut at ``TEXT_MAX_CHARS`` and without NUL characters (which the stored
    JSON cannot hold), a number, a boolean, or nothing for anything else (an object, a list, a float that is not
    finite)."""
    if isinstance(value, str):
        return value.replace(NUL, "")[:TEXT_MAX_CHARS]
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return rounded(value)
    return None


def type_name(value: Any) -> str:
    """The plain name of ``value``'s JSON type: text, number, boolean, nothing, object or list (other for a value
    JSON does not have)."""
    if value is None:
        return NOTHING
    if isinstance(value, bool):
        return BOOLEAN
    if isinstance(value, (int, float)):
        return NUMBER
    if isinstance(value, str):
        return TEXT
    if isinstance(value, dict):
        return OBJECT
    if isinstance(value, (list, tuple)):
        return LIST
    return OTHER


__all__ = [
    "BOOLEAN", "DECIMALS", "LIST", "NOTHING", "NUMBER", "Number", "OBJECT", "OTHER", "TEXT", "TEXT_MAX_CHARS",
    "as_utc", "cell_of", "date_of", "key_text", "number_of", "plain_number_of", "rounded", "type_name",
]
