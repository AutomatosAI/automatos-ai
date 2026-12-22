"""PRD-300 §5.4, §5.6: the list positions a shape made by a server key or an agent may name. Pure.

A server key and an agent are shown no figures (``figureless``), and a list's length is a figure. So a shape they
write names a list's item by position only at its start: a pointer segment that is a list index (``LIST_INDEX``)
other than ``0`` is refused, wherever the shape holds a pointer. A list is read whole through ``rows``. A person's
shapes are not judged here.

A segment such as ``2024`` is refused too, though it may be an object's key: a pointer does not say whether it walks
an object or a list. A person can save that shape.

The pointers of a checked shape (``check.checked_shape``) are its ``rows``, ``field``, ``by`` and ``label``, the
``field`` of its ``x``, ``y``, ``group``, ``compare`` and ``trend``, and the ``field`` of each of its ``columns``
and of each ``where`` test.
"""
from __future__ import annotations

from typing import Any, Iterator, Mapping, Optional, Sequence

from services.dashboards.shapes.pointers import LIST_INDEX, segments_of

FIRST_POSITION = "0"
TOP_POINTERS = ("rows", "field", "by", "label")
PART_POINTERS = ("x", "y", "group", "compare", "trend")
LIST_PARTS = ("columns", "where")
FIELD = "field"

PAST_THE_START = ("{where}: the pointer \"{pointer}\" names position {position} of a list. A dashboard made by a "
                  "server key or an agent names a list's item by position only at its start (0); read the whole list "
                  "through the shape's \"rows\".")


def pointers_of(shape: Mapping[str, Any]) -> Iterator[str]:
    """Every pointer of a checked shape (module docstring), in the order the shape holds them."""
    for key in TOP_POINTERS:
        if isinstance(shape.get(key), str):
            yield shape[key]
    for key in PART_POINTERS:
        part = shape.get(key)
        if isinstance(part, Mapping) and isinstance(part.get(FIELD), str):
            yield part[FIELD]
    for key in LIST_PARTS:
        items = shape.get(key)
        for item in items if isinstance(items, Sequence) and not isinstance(items, str) else ():
            if isinstance(item, Mapping) and isinstance(item.get(FIELD), str):
                yield item[FIELD]


def position_past_the_start(pointer: str) -> Optional[str]:
    """The first segment of ``pointer`` that is a list position other than the first, or None."""
    return next((segment for segment in segments_of(pointer)
                 if segment != FIRST_POSITION and LIST_INDEX.fullmatch(segment) is not None), None)


def makers_position_problem(shape: Mapping[str, Any], where: str) -> Optional[str]:
    """The sentence for the first pointer of ``shape`` that names a list position past the start, or None.
    ``where`` names the feed ("the feed 'orders_week'")."""
    for pointer in pointers_of(shape):
        position = position_past_the_start(pointer)
        if position is not None:
            return PAST_THE_START.format(where=where, pointer=pointer, position=position)
    return None


__all__ = ["FIRST_POSITION", "PAST_THE_START", "makers_position_problem", "pointers_of", "position_past_the_start"]
