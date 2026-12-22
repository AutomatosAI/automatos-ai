"""PRD-300 more chart kinds (14 Dec 2026): what a ``Chart``'s kind takes, checked on the page alone, refused with
``PageRefused('shape')``.

Run by ``shape.py`` on a Chart whose properties passed their kinds. The rules are each kind's
(``chart_kinds.CHART_KIND_RULES``):

1. its number of series is in the kind's range (an ``or_grid`` kind also takes one series);
2. a scatter's written points have a number for ``x``: a scatter plots two numbers;
3. a heatmap's written points, and those of a one-series stacked chart, each carry a ``group``: the row (or the
   part of the stack) the number is in.

Only written points are checked here: points bound to a feed are fitted to the feed's shape by the dashboards'
``chart_fit.py``. The four kinds a page could be before (``FIRST_KINDS``: bar, line, area, parts) take 1 to 5
series, as the catalogue already holds, and no rule on their points, so a page saved before passes as it did.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.chart_kinds import (
    GRID_DATA, PAIRS_DATA, POINT_GROUP, POINT_X, agreeing, data_of, rule_of, series_words,
)
from services.a2ui_pages.errors import SHAPE, PageRefused

KIND_KEY, SERIES_KEY, POINTS_KEY = "kind", "series", "points"
TAKES = "takes"

SERIES_FOR_KIND = "{where}: the component {label} is {said} with {count} series: {said} {verb} {takes}."
SCATTER_X_TEXT = ("{where}: series[{i}].points[{j}].x of the component {label} is text: a scatter plots two "
                  "numbers, so its x is a number.")
NEEDS_GROUP = ("{where}: series[{i}].points[{j}] of the component {label} has no group: {said} with one series "
               "{verb} points {{x, y, group}}, the column, the number and the row.")


def _written_points(series: Sequence[Any]) -> Tuple[Tuple[int, int, Mapping[str, Any]], ...]:
    """Every point written in the page (a bound list is an object, never a list), as ``(series index, point index,
    point)``."""
    return tuple((i, j, point)
                 for i, entry in enumerate(series)
                 if isinstance(entry, Mapping) and isinstance(entry.get(POINTS_KEY), list)
                 for j, point in enumerate(entry[POINTS_KEY]) if isinstance(point, Mapping))


def _point_problem(data: str, point: Mapping[str, Any]) -> Optional[str]:
    """The template of the problem of one written point, or None."""
    x = point.get(POINT_X)
    if data == PAIRS_DATA and (isinstance(x, bool) or not isinstance(x, (int, float))):
        return SCATTER_X_TEXT
    if data == GRID_DATA and POINT_GROUP not in point:
        return NEEDS_GROUP
    return None


def check_chart(item: Mapping[str, Any], label: str, where: str) -> None:
    """A Chart ``item`` (its properties already of their kinds) fits its kind (module docstring);
    ``PageRefused('shape')`` naming ``where`` and the component's ``label`` otherwise."""
    rule = rule_of(item.get(KIND_KEY))
    series = item.get(SERIES_KEY)
    if rule is None or not isinstance(series, list):
        return
    if not rule.takes(len(series)):
        raise PageRefused(SHAPE, SERIES_FOR_KIND.format(where=where, label=label, said=rule.said,
                                                        verb=agreeing(rule, TAKES), count=len(series),
                                                        takes=series_words(rule)))
    data = data_of(rule, len(series))
    for i, j, point in _written_points(series):
        problem = _point_problem(data, point)
        if problem is not None:
            raise PageRefused(SHAPE, problem.format(where=where, label=label, i=i, j=j, said=rule.said,
                                                       verb=agreeing(rule, TAKES)))


__all__ = ["NEEDS_GROUP", "SCATTER_X_TEXT", "SERIES_FOR_KIND", "check_chart"]
