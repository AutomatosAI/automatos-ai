"""PRD-300 more chart kinds (14 Dec 2026): the fifteen kinds a ``Chart`` may be, and what each takes. Pure.

The owner chose them all, in one pull request (it supersedes the earlier "never a pie"). One closed word, ``kind``,
names each, so a small model writes one word and the change tool switches a kind with one flat parameter. The four
kinds a page could be before stay first and unchanged (``bar``, ``line``, ``area``, ``parts``: 1 to 5 series, no
rule on their points), so every page saved before still passes every check.

Each kind's rule (``ChartKindRule``):

* ``least`` to ``most`` series;
* ``data``: the points it draws. ``points`` are ``{x, y}`` from a ``series`` shape; ``pairs`` are two numbers each
  (``{x, y, label?}``) from a ``pairs`` shape; ``grid`` is a number for each column and row (``{x, group, y}``) from
  a ``grid`` shape;
* ``or_grid``: it may instead be ONE series whose points carry a ``group`` (stacked bars or areas from one grid
  feed);
* ``one_scale``: its series share one scale, so a check holds them to one measure (a chart has one axis);
* ``said``: how a sentence names it, in the middle of one ("a pie", "stacked bars"); the page's
  ``labels-charts.ts`` (``CHART_KIND_SAID``) holds the same words, so its sentences and the server's agree.

``orchestrator/contracts/a2ui-chart-kinds.json`` is this table, the shapes each data takes, the keys of a point, the
limits and the page's sentences for a kind switch, as the browser reads them; a test holds the two equal. This module
imports nothing of core's, so the catalogue, the shapes and the checks all read it.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

POINTS_DATA, PAIRS_DATA, GRID_DATA = "points", "pairs", "grid"
DATA_KINDS: Tuple[str, ...] = (POINTS_DATA, PAIRS_DATA, GRID_DATA)
# The shapes that give each data (the shape kinds of services.dashboards.shapes.check).
SERIES_SHAPE, PAIRS_SHAPE, GRID_SHAPE = "series", "pairs", "grid"
SHAPES_FOR_DATA: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    POINTS_DATA: (SERIES_SHAPE,), PAIRS_DATA: (PAIRS_SHAPE,), GRID_DATA: (GRID_SHAPE,),
})
# A point's keys: x and y always; group (a heatmap's row, a stack's segment) and label (a scatter point's name)
# when its kind reads them. Every other kind ignores the two.
POINT_X, POINT_Y, POINT_GROUP, POINT_LABEL = "x", "y", "group", "label"
POINT_KEYS: Tuple[str, ...] = (POINT_X, POINT_Y, POINT_GROUP, POINT_LABEL)

# The limits of the new data, the shapes' and the catalogue's alike.
TREND_POINTS = 12          # a number shape's trend: exactly this many buckets, the last holding now
TREND_POINTS_MAX = 31      # a Stat's trend, written or bound: at most this many points
PAIRS_MAX = 500            # a pairs shape keeps the first this many points (the catalogue's POINTS_MAX)
GRID_COLUMNS_MAX = 31      # a grid shape keeps the newest (or last) this many columns
GRID_GROUPS_MAX = 12       # and the this many rows with the largest totals

ONE_SERIES = "one series"
# A kind's words name one thing ("a pie") or many ("stacked bars"): a verb agrees with them (``agreeing``).
ONE_THING = ("a ", "an ")
ONE_THING_ENDING = "s"
SERIES_RANGE = "{least} to {most} series"
OR_GRID_WORDS = ", or one series whose points carry a group"


@dataclass(frozen=True)
class ChartKindRule:
    """One kind of chart and what it takes (module docstring)."""

    name: str
    least: int
    most: int
    data: str
    or_grid: bool
    one_scale: bool
    said: str

    def takes(self, count: int) -> bool:
        """Whether a chart of this kind may have ``count`` series (one more way when ``or_grid``)."""
        return self.least <= count <= self.most or (self.or_grid and count == 1)


def _rule(name: str, series: Tuple[int, int], data: str, said: str, *, or_grid: bool = False,
          one_scale: bool = False) -> ChartKindRule:
    least, most = series
    return ChartKindRule(name=name, least=least, most=most, data=data, or_grid=or_grid, one_scale=one_scale,
                         said=said)


ONE, UP_TO_THREE, UP_TO_FIVE, TWO_TO_FIVE = (1, 1), (1, 3), (1, 5), (2, 5)

# The order is the contract (plan §8.1): the four kinds a saved page may hold first, unchanged.
CHART_KIND_RULES: Tuple[ChartKindRule, ...] = (
    _rule("bar", UP_TO_FIVE, POINTS_DATA, "bars"),
    _rule("line", UP_TO_FIVE, POINTS_DATA, "lines"),
    _rule("area", UP_TO_FIVE, POINTS_DATA, "an area"),
    _rule("parts", UP_TO_FIVE, POINTS_DATA, "a divided bar"),
    _rule("bar-horizontal", UP_TO_FIVE, POINTS_DATA, "bars across"),
    _rule("bar-stacked", TWO_TO_FIVE, POINTS_DATA, "stacked bars", or_grid=True, one_scale=True),
    _rule("bar-line", TWO_TO_FIVE, POINTS_DATA, "bars and a line", one_scale=True),
    _rule("area-stacked", TWO_TO_FIVE, POINTS_DATA, "stacked areas", or_grid=True, one_scale=True),
    _rule("pie", ONE, POINTS_DATA, "a pie"),
    _rule("donut", ONE, POINTS_DATA, "a donut"),
    _rule("treemap", ONE, POINTS_DATA, "a treemap"),
    _rule("funnel", ONE, POINTS_DATA, "a funnel"),
    _rule("radar", UP_TO_THREE, POINTS_DATA, "a radar", one_scale=True),
    _rule("scatter", UP_TO_THREE, PAIRS_DATA, "a scatter"),
    _rule("heatmap", ONE, GRID_DATA, "a heatmap"),
)
CHART_KINDS: Tuple[str, ...] = tuple(rule.name for rule in CHART_KIND_RULES)
# The kinds a page could be before this change: no new rule ever touches them (old documents stay valid).
FIRST_KINDS: Tuple[str, ...] = CHART_KINDS[:4]
RULES_BY_NAME: Mapping[str, ChartKindRule] = MappingProxyType({rule.name: rule for rule in CHART_KIND_RULES})


def rule_of(kind: object) -> Optional[ChartKindRule]:
    """The rule of the kind named ``kind``, or None when it names none."""
    return RULES_BY_NAME.get(kind) if isinstance(kind, str) else None


def series_words(rule: ChartKindRule) -> str:
    """How many series a kind takes, in words: "one series", "1 to 3 series", "2 to 5 series, or one series whose
    points carry a group"."""
    words = ONE_SERIES if rule.least == rule.most == 1 else SERIES_RANGE.format(least=rule.least, most=rule.most)
    return words + (OR_GRID_WORDS if rule.or_grid else "")


def agreeing(rule: ChartKindRule, verb: str) -> str:
    """``verb``, written as one thing takes it ("takes"), as the kind's words take it: "a pie takes", "stacked bars
    take". Read from the words themselves, so no kind needs a verb of its own."""
    one = rule.said.startswith(ONE_THING)
    return verb if one or not verb.endswith(ONE_THING_ENDING) else verb[:-len(ONE_THING_ENDING)]


def data_of(rule: ChartKindRule, count: int) -> str:
    """The data a chart of this kind with ``count`` series draws: a one-series ``or_grid`` chart draws a grid."""
    return GRID_DATA if rule.or_grid and count == 1 else rule.data


__all__ = [
    "CHART_KINDS", "CHART_KIND_RULES", "ChartKindRule", "DATA_KINDS", "FIRST_KINDS", "GRID_COLUMNS_MAX", "GRID_DATA",
    "GRID_GROUPS_MAX", "GRID_SHAPE", "PAIRS_DATA", "PAIRS_MAX", "PAIRS_SHAPE", "POINTS_DATA", "POINT_GROUP",
    "POINT_KEYS", "POINT_LABEL", "POINT_X", "POINT_Y", "RULES_BY_NAME", "SERIES_SHAPE", "SHAPES_FOR_DATA",
    "TREND_POINTS", "TREND_POINTS_MAX", "agreeing", "data_of", "rule_of", "series_words",
]
