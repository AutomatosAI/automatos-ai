"""PRD-300 §5.6 and D10: whether an answer looks cut off. A feed makes one call each run and never pages, so an
answer that looks like the first page of more is marked ``partial`` and its tile says so.

An answer looks cut off when:

* its rows are a non-empty list whose length equals a limit parameter: a whole number under a parameter whose name,
  with case, ``_`` and ``-`` set aside, is one of ``LIMIT_PARAM_NAMES`` (``per_page``, ``pageSize``, ``max-results``
  ...); or
* it carries a next-page marker, at its top level or in an object up to ``MARKER_DEPTH`` objects down (so
  ``data.pageInfo.hasNextPage`` is found; a list is never walked into, so a row's own keys are never read): a
  non-empty value under one of ``NEXT_PAGE_KEYS``, or ``true`` under one of ``MORE_FLAGS``. Empty is nothing,
  ``false``, the empty text, the empty list and the empty object.

``looks_first_page`` is a second, separate sign for a figure (a count, sum, avg, min or max): no parameter of the
call is a limit (``LIMIT_PARAM_NAMES``), and the rows number exactly one of ``COMMON_PAGE_SIZES``, the sizes APIs
answer by default when no limit is asked for. The figure may then cover only the first page. Neither sign follows
pages: a feed makes one call each run.
"""
from __future__ import annotations

import math
from typing import Any, Iterator, Mapping, Optional, Sequence, Set

from services.dashboards.shapes.check import NUMBER_KINDS

LIMIT_PARAM_NAMES = frozenset(("limit", "perpage", "pagesize", "maxresults", "count", "top", "first"))
NAME_PUNCTUATION = ("_", "-")
NEXT_PAGE_KEYS = ("next_cursor", "nextCursor", "next_page_token", "nextPageToken", "next_page", "nextPage",
                  "next_page_url", "nextPageUrl", "next_url", "nextUrl", "next_link", "nextLink", "@odata.nextLink",
                  "next")
MORE_FLAGS = ("has_more", "hasMore", "has_next_page", "hasNextPage", "has_next", "hasNext")
# How many objects down from the answer a marker may sit: data.pageInfo.hasNextPage is two down.
MARKER_DEPTH = 3
# The page sizes APIs commonly answer when no limit is asked for.
COMMON_PAGE_SIZES = frozenset((10, 20, 25, 30, 50, 100))


def looks_cut_off(answer: Any, rows: Optional[Sequence[Any]], params: Mapping[str, Any]) -> bool:
    """True when ``rows`` is as long as a limit parameter asked for, or the answer carries a next-page marker
    (module docstring)."""
    return _rows_at_limit(rows, params) or any(_marked(place) for place in _marker_places(answer))


def _rows_at_limit(rows: Optional[Sequence[Any]], params: Mapping[str, Any]) -> bool:
    """``rows`` is a non-empty list whose length equals a limit parameter."""
    if not isinstance(rows, list) or not rows:
        return False
    return len(rows) in _limits(params)


def _limits(params: Mapping[str, Any]) -> Set[int]:
    """The whole numbers under the parameters whose names say they are a limit."""
    limits: Set[int] = set()
    for name, value in params.items():
        whole = _whole(value)
        if whole is not None and _plain_name(str(name)) in LIMIT_PARAM_NAMES:
            limits.add(whole)
    return limits


def _plain_name(name: str) -> str:
    """A parameter's name with case, ``_`` and ``-`` set aside."""
    plain = name.lower()
    for mark in NAME_PUNCTUATION:
        plain = plain.replace(mark, "")
    return plain


def _whole(value: Any) -> Optional[int]:
    """``value`` as a whole number (``50.0`` counts; a boolean never does), or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def looks_first_page(kind: str, rows: Optional[Sequence[Any]], params: Mapping[str, Any]) -> bool:
    """True when a figure's rows may be only the first page of more (module docstring): a number kind, no limit
    parameter, and exactly a common page size of rows."""
    if kind not in NUMBER_KINDS or not isinstance(rows, list):
        return False
    if any(_plain_name(str(name)) in LIMIT_PARAM_NAMES for name in params):
        return False
    return len(rows) in COMMON_PAGE_SIZES


def _marker_places(answer: Any, depth: int = 0) -> Iterator[Mapping[str, Any]]:
    """The objects a marker may sit in: the answer, and each object under it through objects only, at most
    ``MARKER_DEPTH`` down."""
    if not isinstance(answer, dict):
        return
    yield answer
    if depth >= MARKER_DEPTH:
        return
    for value in answer.values():
        yield from _marker_places(value, depth + 1)


def _marked(place: Mapping[str, Any]) -> bool:
    """``place`` carries a next-page marker."""
    if any(place.get(flag) is True for flag in MORE_FLAGS):
        return True
    return any(key in place and _non_empty(place[key]) for key in NEXT_PAGE_KEYS)


def _non_empty(value: Any) -> bool:
    """Anything but nothing, false, the empty text, the empty list and the empty object."""
    if value is None or value is False:
        return False
    if isinstance(value, (str, list, dict)):
        return len(value) > 0
    return True


__all__ = [
    "COMMON_PAGE_SIZES", "LIMIT_PARAM_NAMES", "MARKER_DEPTH", "MORE_FLAGS", "NEXT_PAGE_KEYS", "looks_cut_off",
    "looks_first_page",
]
