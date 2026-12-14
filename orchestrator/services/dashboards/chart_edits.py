"""PRD-300 more chart kinds (14 Dec 2026): a chart's kind, a target's ring and a figure's trend line, as pure edits
of a document. The rules are the page's (``frontend/lib/dashboards/chart-edit.ts``), so Auto's change tool and a
manager's hand make the same document; the sentences are the server's own, written for Auto (the page says a refusal
in a person's words).

A switch of kind keeps the chart's data, and so is allowed, only where the data is of the new kind's family and its
number of series is in the new kind's range:

* points (a series shape, or written points): bars, lines, areas, the parts of a whole, a radar;
* a grid (a grid shape, or one written series of a stacked kind or a heatmap): a heatmap, and one-series stacked
  bars or areas;
* pairs (a pairs shape, or a written scatter): a scatter only.

The family is read from the feed each series binds to; a written series, or one whose feed the page does not
declare, is of its kind's own family. No edit here changes a feed: a tile's source is changed by asking Auto, never
by hand, so the trend line is shown only where the figure's own feed already has a trend.

Each answers an ``edits.Edited``: a NEW document, or the one given and the sentence that says why it stays.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from services.a2ui_pages.catalogue import CHART_KINDS, COMPONENT_KEY, FEEDS_ROOT, RING, TREND
from services.a2ui_pages.chart_kinds import (
    GRID_DATA, PAIRS_DATA, POINTS_DATA, ChartKindRule, agreeing, rule_of, series_words,
)
from services.a2ui_pages.document import feeds_of
from services.a2ui_pages.kinds import PATH_KEY, is_binding
from services.dashboards.edits import NOT_A_CHART, Edited, change_part, without_key
from services.dashboards.figure_feed import own_feed

CHART, STAT, PROGRESS = "Chart", "Stat", "Progress"
KIND_KEY, SERIES_KEY, POINTS_KEY, SHAPE_KEY, SHAPE_KIND = "kind", "series", "points", "shape", "kind"
SCATTER = "scatter"
TAKES = "takes"
FEED_PREFIX = f"/{FEEDS_ROOT}/"
DATA_OF_SHAPE: Mapping[str, str] = {"pairs": PAIRS_DATA, "grid": GRID_DATA}

# The server's sentences, written for Auto: the same rules as the page's, which words its own for a person.
KIND_SERIES = "{Said} {verb} {takes}, and this chart has {count}: keep {takes}, or choose bars, lines or an area."
KIND_NEEDS_PAIRS = "A scatter plots pairs of numbers, which this chart's feed does not give: ask Auto for a scatter."
KIND_NEEDS_GRID = "A heatmap needs rows and columns, which this chart's feed does not give: ask Auto for a heatmap."
KIND_KEEPS_PAIRS = "This chart's feed gives pairs of numbers, so it stays a scatter: ask Auto for another chart."
KIND_KEEPS_GRID = "This chart's feed gives rows and columns, so it is a heatmap, stacked bars or stacked areas."
NOT_A_PROGRESS_RING = "Only a figure against its target can be drawn as a ring."
NOT_A_FIGURE_TREND = "Only a figure has a trend line."
TREND_NEEDS_DATES = "This figure's feed does not count by date, so it has no trend: ask Auto to add one."


def kind_series(rule: ChartKindRule, count: int) -> str:
    """``KIND_SERIES`` for ``rule`` and a chart of ``count`` series."""
    said = rule.said[:1].upper() + rule.said[1:]
    return KIND_SERIES.format(Said=said, verb=agreeing(rule, TAKES), takes=series_words(rule), count=count)


def _series_of(part: Mapping[str, Any]) -> List[Any]:
    series = part.get(SERIES_KEY)
    return series if isinstance(series, list) else []


def _kind_rule(part: Mapping[str, Any]) -> ChartKindRule:
    """The rule of the chart's kind as written, or bar's where it names none."""
    return rule_of(part.get(KIND_KEY)) or rule_of(CHART_KINDS[0])


def _own_data(part: Mapping[str, Any]) -> str:
    """The data family the chart's own kind holds when nothing bound says otherwise."""
    rule = _kind_rule(part)
    return GRID_DATA if rule.or_grid and len(_series_of(part)) == 1 else rule.data


def _bound_key(points: Any) -> Optional[str]:
    """The key of the feed a series' points bind to, or None for points written in the page."""
    if not is_binding(points) or not str(points[PATH_KEY]).startswith(FEED_PREFIX):
        return None
    return str(points[PATH_KEY])[len(FEED_PREFIX):].split("/", 1)[0] or None


def _shape_kind(feed: Any) -> Optional[str]:
    shape = feed.get(SHAPE_KEY) if isinstance(feed, Mapping) else None
    kind = shape.get(SHAPE_KIND) if isinstance(shape, Mapping) else None
    return kind if isinstance(kind, str) else None


def chart_data_of(part: Mapping[str, Any], feeds: Mapping[str, Any]) -> str:
    """The chart's data family: from the feeds its series bind to, else its own kind's (``chartDataOf``)."""
    families = []
    for entry in _series_of(part):
        key = _bound_key(entry.get(POINTS_KEY)) if isinstance(entry, Mapping) else None
        shape = _shape_kind(feeds.get(key)) if key is not None else None
        families.append(_own_data(part) if shape is None else DATA_OF_SHAPE.get(shape, POINTS_DATA))
    if not families:
        return _own_data(part)
    return next((family for family in families if family != POINTS_DATA), POINTS_DATA)


def _kept_family_refusal(data: str, rule: ChartKindRule, count: int) -> Optional[str]:
    """Why a chart whose data is pairs or a grid cannot become ``rule``'s kind, or None."""
    if data == PAIRS_DATA:
        if rule.name != SCATTER:
            return KIND_KEEPS_PAIRS
        return None if rule.least <= count <= rule.most else kind_series(rule, count)
    return None if (rule.data == GRID_DATA or rule.or_grid) and count == 1 else KIND_KEEPS_GRID


def kind_refusal(part: Mapping[str, Any], feeds: Mapping[str, Any], kind: str) -> Optional[str]:
    """The sentence that refuses switching the chart ``part`` to ``kind``, or None when its data fits
    (``kindRefusal``; module docstring)."""
    rule = rule_of(kind)
    if part.get(COMPONENT_KEY) != CHART or rule is None:
        return NOT_A_CHART
    count = len(_series_of(part))
    data = chart_data_of(part, feeds)
    if data != POINTS_DATA:
        return _kept_family_refusal(data, rule, count)
    if rule.data == PAIRS_DATA:
        return KIND_NEEDS_PAIRS
    if rule.data == GRID_DATA:
        return KIND_NEEDS_GRID
    return None if rule.least <= count <= rule.most else kind_series(rule, count)


def set_chart_kind(document: Mapping[str, Any], part_id: str, kind: str) -> Edited:
    """A chart's kind, where its data fits the new kind (``setChartKind``); nothing else of the chart changes."""
    feeds = feeds_of(document)
    return change_part(document, part_id, lambda part: kind_refusal(part, feeds, kind),
                       lambda part: {**part, KIND_KEY: kind})


def set_progress_ring(document: Mapping[str, Any], part_id: str, on: bool) -> Edited:
    """Whether a figure against its target is drawn as a ring (``setProgressRing``): on is written ``ring: true``,
    off by leaving it out, as a Progress without it is a bar."""
    def edit(part: Mapping[str, Any]) -> Dict[str, Any]:
        rest = without_key(part, RING)
        return {**rest, RING: True} if on else rest

    return change_part(document, part_id,
                       lambda part: None if part.get(COMPONENT_KEY) == PROGRESS else NOT_A_PROGRESS_RING, edit)


def has_trend_feed(document: Mapping[str, Any], part: Mapping[str, Any]) -> bool:
    """Whether the figure's own feed (``figure_feed.own_feed``: its ``feed``, else the feed its ``value`` reads) has
    a shape with a trend: only then is its line shown."""
    key = own_feed(part)
    feed = feeds_of(document).get(key) if key is not None else None
    shape = feed.get(SHAPE_KEY) if isinstance(feed, Mapping) else None
    return isinstance(shape, Mapping) and isinstance(shape.get(TREND), Mapping)


def _trend_refusal(document: Mapping[str, Any], part: Mapping[str, Any], on: bool) -> Optional[str]:
    if part.get(COMPONENT_KEY) != STAT:
        return NOT_A_FIGURE_TREND
    return None if not on or has_trend_feed(document, part) else TREND_NEEDS_DATES


def set_stat_trend(document: Mapping[str, Any], part_id: str, on: bool) -> Edited:
    """Whether a figure shows its trend line (``setStatTrend``): on binds ``trend`` to ``/feeds/<its own
    feed>/data/trend``, which needs that feed's shape to have a trend; off leaves ``trend`` out."""
    def edit(part: Mapping[str, Any]) -> Dict[str, Any]:
        rest = without_key(part, TREND)
        if not on:
            return rest
        return {**rest, TREND: {PATH_KEY: f"{FEED_PREFIX}{own_feed(part)}/data/{TREND}"}}

    return change_part(document, part_id, lambda part: _trend_refusal(document, part, on), edit)


__all__ = [
    "KIND_KEEPS_GRID", "KIND_KEEPS_PAIRS", "KIND_NEEDS_GRID", "KIND_NEEDS_PAIRS", "KIND_SERIES", "NOT_A_FIGURE_TREND",
    "NOT_A_PROGRESS_RING", "TREND_NEEDS_DATES", "chart_data_of", "has_trend_feed", "kind_refusal",
    "kind_series", "set_chart_kind", "set_progress_ring", "set_stat_trend",
]
