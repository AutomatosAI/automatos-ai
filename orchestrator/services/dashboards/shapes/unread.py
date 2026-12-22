"""PRD-300 §5.6 (16 Dec 2026): the fields a shape asks for that an answer does not give. Pure.

A shape that names a field no row has still gives data: a sum of nothing is 0, an average is nothing, a table's column
is blank. The feed then looks as if it works and shows a wrong figure. ``unread_fields(shape, answer)`` finds each such
field, once the shape's rows are known:

* ``missing``: no row has anything there (an answer may leave out what it has no value for, so this alone is not
  proof of a mistake: ``feeds.unread_said`` asks the provider's schema as well);
* ``no_number``, ``no_date``, ``no_cell``: rows have something there, and in none is it what the shape needs (a
  number to add up, a date to group by, one text, number or boolean to show).

Every row of the answer is read, before ``where`` narrows them, so a wrong ``where`` field is found too and nothing is
said about how many rows pass one. An answer with no rows says nothing about a field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from services.dashboards.shapes.check import (
    BY, COLUMNS, COMPARE, COUNT, FIELD, GROUP, KIND, LABEL, PAIRS, ROWS, TREND, VALUE, WHERE, X, Y,
)
from services.dashboards.shapes.check_where import IS
from services.dashboards.shapes.pointers import MISSING, read_pointer
from services.dashboards.shapes.values import date_of, number_of

NUMBER, DATE, CELL = "no_number", "no_date", "no_cell"
NOT_THERE = "missing"
BUCKET, AGG, KEY = "bucket", "agg", "key"

_FITS: Mapping[str, Callable[[Any], bool]] = {
    NUMBER: lambda found: number_of(found) is not None,
    DATE: lambda found: date_of(found) is not None,
    CELL: lambda found: not isinstance(found, (dict, list)),
}


@dataclass(frozen=True)
class Asked:
    """One field a shape reads: what the sentence calls it, its pointer, and what it needs to find there."""

    part: str
    pointer: str
    needs: str


@dataclass(frozen=True)
class Unread:
    """A field the answer does not give (``problem``: ``missing``, ``no_number``, ``no_date`` or ``no_cell``)."""

    asked: Asked
    problem: str


def _axis(shape: Mapping[str, Any], key: str, pairs: bool) -> List[Asked]:
    """An ``x`` or a ``group``: a number in ``pairs``, a date with a bucket, else a text or number to group by."""
    part = shape.get(key)
    if not isinstance(part, Mapping):
        return []
    needs = NUMBER if pairs else DATE if part.get(BUCKET) else CELL
    return [Asked(f"\"{key}\"", part[FIELD], needs)]


def _amount(shape: Mapping[str, Any]) -> List[Asked]:
    """What is added up or averaged: the ``field`` of a figure, or of ``y``. A count reads no field."""
    y = shape.get(Y)
    if isinstance(y, Mapping) and FIELD in y and y.get(AGG) != COUNT:
        return [Asked("\"y\"", y[FIELD], NUMBER)]
    if FIELD in shape:
        return [Asked("\"field\"", shape[FIELD], CELL if shape[KIND] == VALUE else NUMBER)]
    return []


def asked_fields(shape: Mapping[str, Any]) -> Tuple[Asked, ...]:
    """Every field a checked shape reads from a row (a ``value`` shape's from the answer), in the order it names
    them."""
    pairs = shape[KIND] == PAIRS
    named = [Asked(f"\"{key}\"", shape[key], CELL) for key in (BY, LABEL) if key in shape]
    columns = [Asked(f"column \"{column[KEY]}\"", column[FIELD], CELL) for column in shape.get(COLUMNS) or ()]
    dated = [Asked(f"\"{key}\"", shape[key][FIELD], DATE) for key in (COMPARE, TREND) if key in shape]
    tests = [Asked(f"where test {place}", test[FIELD], CELL if IS in test else DATE)
             for place, test in enumerate(shape.get(WHERE) or (), start=1)]
    return (*_axis(shape, X, pairs), *_axis(shape, GROUP, False), *_amount(shape), *named, *columns, *dated, *tests)


def _problem(asked: Asked, rows: Sequence[Any]) -> str:
    """What is wrong with one field over ``rows``, or the empty text. A field that is there and empty in every row
    is fine: the provider has no value for it."""
    fits = _FITS[asked.needs]
    there = held = False
    for row in rows:
        found = read_pointer(row, asked.pointer)
        if found is MISSING:
            continue
        there = True
        if found is not None and found != "":
            held = True
            if fits(found):
                return ""
    if not there:
        return NOT_THERE
    return asked.needs if held else ""


def unread_fields(shape: Mapping[str, Any], answer: Any) -> Tuple[Unread, ...]:
    """The fields ``shape`` asks for that no row of ``answer`` gives (module docstring)."""
    rows = [answer] if shape[KIND] == VALUE else read_pointer(answer, shape[ROWS])
    if not isinstance(rows, list) or not rows:
        return ()
    found: Dict[Tuple[str, str], Unread] = {}
    for asked in asked_fields(shape):
        problem = _problem(asked, rows)
        if problem:
            found.setdefault((asked.pointer, problem), Unread(asked, problem))
    return tuple(found.values())


__all__ = ["Asked", "CELL", "DATE", "NOT_THERE", "NUMBER", "Unread", "asked_fields", "unread_fields"]
