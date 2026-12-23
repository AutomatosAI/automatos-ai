"""PRD-300 §5.6: the five aggregates, and ``compare``, which gives one of them for this period and the one before.

* ``count`` is how many rows there are.
* ``sum``, ``avg``, ``min`` and ``max`` read the field of each row and use the rows whose field is a number
  (``values.number_of``); a row without one is skipped. ``sum`` of none is 0; ``avg``, ``min`` and ``max`` of none
  are nothing. A row whose field is there but is not a number is not counted, and ``uncounted`` says how many such
  rows there are, so the feed's outcome can say so; a row whose field is missing or null is simply empty.
* ``compare`` sets the stretch of the bucket that holds ``now`` so far (from its start to ``now``) against the same
  stretch of the bucket before it (from its start, for as long a time, and never past its end): on a Monday at 09:00
  this week counts from Monday 00:00 to 09:00, and so does last week, not the whole of last week. A row in neither,
  or with no date there, is left out. It gives ``{"value", "previous", "change"}``, the change being the value
  minus the previous, or nothing when either is nothing.

Every result is rounded (``values.rounded``). A result too large for a float (an answer can hold an integer of any
size) is nothing rather than an error.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from services.dashboards.shapes.buckets import bucket_start, previous_start
from services.dashboards.shapes.check_parts import AGGREGATES
from services.dashboards.shapes.pointers import MISSING, read_pointer
from services.dashboards.shapes.values import Number, date_of, number_of, rounded

COUNT, SUM, AVG, MIN, MAX = AGGREGATES
FIELD, BUCKET = "field", "bucket"
VALUE, PREVIOUS, CHANGE = "value", "previous", "change"

_OF_NUMBERS: Dict[str, Callable[[List[Number]], Number]] = {
    AVG: lambda numbers: sum(numbers) / len(numbers),
    MIN: min,
    MAX: max,
}


def aggregate(rows: Sequence[Any], agg: str, field: Optional[str]) -> Optional[Number]:
    """``agg`` over ``rows`` (module docstring); ``field`` is the pointer into each row (unused for ``count``)."""
    if agg == COUNT:
        return len(rows)
    numbers = [number for number in (number_of(read_pointer(row, field)) for row in rows) if number is not None]
    if agg == SUM:
        return _guarded(sum, numbers)
    if not numbers:
        return None
    return _guarded(_OF_NUMBERS[agg], numbers)


def uncounted(rows: Sequence[Any], field: Optional[str]) -> int:
    """How many of ``rows`` hold something at ``field`` that is not a number (neither missing nor null), and so are
    not counted by ``sum``, ``avg``, ``min`` or ``max``; 0 when there is no field (``count``)."""
    if field is None:
        return 0
    return sum(1 for row in rows if _not_a_number(read_pointer(row, field)))


def _not_a_number(found: Any) -> bool:
    """Something is there, and it is not a number."""
    return found is not MISSING and found is not None and number_of(found) is None


def _guarded(compute: Callable[[List[Number]], Number], numbers: List[Number]) -> Optional[Number]:
    """``compute(numbers)`` rounded, or nothing when an integer too large for a float overflows."""
    try:
        return rounded(compute(numbers))
    except OverflowError:
        return None


def compared(rows: Sequence[Any], agg: str, field: Optional[str], compare: Mapping[str, Any],
             now: datetime) -> Dict[str, Optional[Number]]:
    """``{"value", "previous", "change"}``: ``agg`` over the rows of the bucket that holds ``now``, up to ``now``,
    and over those of the same stretch of the bucket before it (``split_by_period``)."""
    this, before = split_by_period(rows, compare[FIELD], compare[BUCKET], now)
    value, previous = aggregate(this, agg, field), aggregate(before, agg, field)
    change = None
    if value is not None and previous is not None:
        change = _guarded(lambda pair: pair[0] - pair[1], [value, previous])
    return {VALUE: value, PREVIOUS: previous, CHANGE: change}


def split_by_period(rows: Sequence[Any], field: str, bucket: str, now: datetime) -> Tuple[List[Any], List[Any]]:
    """The rows whose date at ``field`` is in the bucket that holds ``now``, from its start to ``now``, and those in
    the same stretch of the bucket before it: from its start for as long as ``now`` is into its own, never past the
    start of the current one (module docstring). Both ends of a stretch are in it."""
    current = bucket_start(now, bucket)
    previous = previous_start(current, bucket)
    previous_end = min(previous + (now - current), current)
    this: List[Any] = []
    before: List[Any] = []
    for row in rows:
        moment = date_of(read_pointer(row, field))
        if moment is None:
            continue
        if current <= moment <= now:
            this.append(row)
        elif previous <= moment <= previous_end and moment < current:
            before.append(row)
    return this, before


__all__ = ["aggregate", "compared", "split_by_period", "uncounted"]
