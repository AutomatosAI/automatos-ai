"""PRD-300 §5.6: applying a shape's ``where``. A row counts when every test holds.

* ``is`` compares text to text, a number to a number (text that holds a number counts: ``"12.50"`` is 12.5) and a
  boolean to a boolean. Anything else, and a field that is not there, does not hold.
* ``after`` and ``before`` resolve their time word at ``now`` and compare the row's date with it. ``after`` holds
  from that moment on (the moment itself included) and ``before`` until just before it, so ``after`` one moment and
  ``before`` another hold for a period with no gap and no overlap. A row with no date at the field does not hold.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, List, Mapping, Sequence

from services.dashboards.shapes.check_where import AFTER, BEFORE, FIELD, IS
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.times import time_word_moment
from services.dashboards.shapes.values import date_of, plain_number_of

RowTest = Callable[[Any], bool]


def passing_rows(rows: Sequence[Any], tests: Sequence[Mapping[str, Any]], now: datetime) -> List[Any]:
    """The rows for which every test holds, in their order. A new list; the rows themselves are not copied."""
    row_tests = [_row_test(test, now) for test in tests]
    return [row for row in rows if all(holds(row) for holds in row_tests)]


def _row_test(test: Mapping[str, Any], now: datetime) -> RowTest:
    """One checked test as a function of a row; a time word is resolved once, here."""
    field = test[FIELD]
    if IS in test:
        wanted = test[IS]
        return lambda row: same_value(read_pointer(row, field), wanted)
    if AFTER in test:
        start = time_word_moment(test[AFTER], now)
        return lambda row: _date_holds(read_pointer(row, field), lambda moment: moment >= start)
    end = time_word_moment(test[BEFORE], now)
    return lambda row: _date_holds(read_pointer(row, field), lambda moment: moment < end)


def _date_holds(found: Any, holds: Callable[[datetime], bool]) -> bool:
    """True when ``found`` is a date and ``holds`` of it."""
    moment = date_of(found)
    return moment is not None and holds(moment)


def same_value(found: Any, wanted: Any) -> bool:
    """Whether an ``is`` test holds: boolean to boolean, number to number, text to text (module docstring)."""
    if isinstance(wanted, bool) or isinstance(found, bool):
        return isinstance(found, bool) and isinstance(wanted, bool) and found == wanted
    found_number, wanted_number = plain_number_of(found), plain_number_of(wanted)
    if found_number is not None and wanted_number is not None:
        return found_number == wanted_number
    return isinstance(found, str) and isinstance(wanted, str) and found == wanted


__all__ = ["passing_rows", "same_value"]
