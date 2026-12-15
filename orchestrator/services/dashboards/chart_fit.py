"""PRD-300 more chart kinds (14 Dec 2026): a dashboard's charts and figures fit the feeds they read. Pure.

Run by ``checks.checked_document`` after the feeds' structure passed, so every draft, save, approval, Auto's change
tool and its tile tool are held to it. Each refusal is a ``PageProblem`` (422) with one sentence. In this order:

* **A chart of a new kind** binds each series' points to ``/feeds/<key>/data/points``, and that feed's shape gives
  the kind's data (``chart_kinds.SHAPES_FOR_DATA``): a series shape for points, a pairs shape for a scatter, a grid
  shape for a heatmap and for a stacked chart of one series. A telemetry feed (PRD-308) answers several series at
  once, so each of its series binds to ``/feeds/<key>/data/series/<n>/points``.
* **One scale**: the series of a kind that draws them on one axis (bars and a line, the stacked kinds, a radar)
  measure the same thing: all a count, or all an agg of the same field. A chart has one scale and no second axis,
  so two measures of different units or size are two tiles side by side.
* **A figure's trend** binds to ``/feeds/<its own feed>/data/trend`` (``figure_feed.own_feed``: its ``feed``, else the
  feed its ``value`` reads), and that feed's shape has a ``trend``: one tile, one feed, so the frame never shows
  one feed's state above another feed's line.

The four kinds a page could be before (``FIRST_KINDS``: bar, line, area, parts) are held to one rule only, so
every dashboard saved before still passes: **a series of a first kind bound to a telemetry feed** binds to
``.../data/series/<n>/points`` of a feed whose shape is a series (``NOT_TELEMETRY_POINTS``, ``WRONG_SHAPE``), since a
telemetry feed keeps nothing at ``.../data/points`` and such a chart would pass and draw empty (15 Dec 2026). A
series' feed is the key after ``/feeds/`` whatever follows it, so a near-miss path on a telemetry feed
(``.../data/series/0/pointz``, ``.../data/a/b``, ``/feeds/<key>/points``) is refused too, and ``<n>`` has no
leading zero (``figure_feed.TELEMETRY_POINTS``). Any
chart's series, of a first kind or a new one, bound to a telemetry feed whose LogQL log query has a series shape is
refused too (``LOG_QUERY_NOT_SERIES``): a log query answers rows, never series, so it would draw empty as well. Any
other series of a first kind is never refused here, whatever it binds: one bound to any other feed, to a feed key the
page does not declare, or written as literal points. Nor is a series of a new kind written as literal points (it has
no feed). The same-measure test reads the aggregate and the field's name: two feeds may use one name for two units,
which it cannot see. A telemetry feed's shape names neither (its query does), so its series are left out of that test.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.chart_kinds import (
    FIRST_KINDS, GRID_DATA, PAIRS_DATA, POINTS_DATA, SHAPES_FOR_DATA, ChartKindRule, agreeing, data_of, rule_of,
)
from services.dashboards.feeds.definition import KIND_DATASOURCE, Feed
from services.dashboards.feeds.describe import AGGREGATE_SAID, field_said
from services.dashboards.figure_feed import Bound, bound_feed, is_telemetry_points, own_feed, path_feed
from services.dashboards.shapes.check import NUMBER_KINDS, SERIES
from services.dashboards.telemetry.shaped import LOG_QUERY_NOT_SERIES, is_log_series
from services.module_host.errors import shown
from services.module_host.module_pages import UNFIT, PageProblem

CHART, STAT = "Chart", "Stat"
COMPONENT_KEY, ID_KEY, LABEL_KEY, KIND_KEY, SERIES_KEY = "component", "id", "label", "kind", "series"
POINTS_KEY, TREND_KEY, SHAPE_KIND, AGG, FIELD, Y = "points", "trend", "kind", "agg", "field", "y"
COUNT = "count"
READS = "reads"
POINTS_PATH, TREND_PATH = "points", "trend"
NEEDS_WORDS: Mapping[str, str] = {
    POINTS_DATA: "a series shape",
    PAIRS_DATA: "a pairs shape (each row a point of two numbers)",
    GRID_DATA: "a grid shape",
}

WRONG_SHAPE = ("The chart {tile} is {said}, and its series {n} reads the feed '{key}', a {shape} shape: {said} "
               "{verb} {needs}.")
NOT_POINTS = "The chart {tile} binds its series {n} to {path}: a chart's points are at /feeds/<key>/data/points."
NOT_TELEMETRY_POINTS = ("The chart {tile} binds its series {n} to {path}: a telemetry feed's points are at "
                        "/feeds/<key>/data/series/0/points for its first series, series/1 for its second.")
NOT_ONE_SCALE = ("The chart {tile} is {said}, and its series measure different things ({first} and {second}): a "
                 "chart has one scale and no second axis, so give each measure its own tile, side by side.")
TREND_NOT_OWN = ("The figure {tile} binds its trend to the feed '{key}', not its own feed '{own}': a trend comes "
                 "from the figure's own feed.")
TREND_NO_FEED = ("The figure {tile} binds its trend to the feed '{key}' and names no feed of its own: give it "
                 "feed '{key}', the feed its value reads.")
TREND_NOT_TREND = "The figure {tile} binds its trend to {path}: a figure's trend is at /feeds/<key>/data/trend."
TREND_NO_TREND = ("The figure {tile} binds its trend to the feed '{key}', whose shape has no trend: give its "
                  "count, sum, avg, min or max shape a trend {{\"field\", \"bucket\"}}.")

Measure = Tuple[Optional[str], str]


def _refused(sentence: str) -> PageProblem:
    return PageProblem(UNFIT, sentence)


def _tile(item: Mapping[str, Any]) -> str:
    """A tile named for a sentence: its label and id, or its id."""
    label = item.get(LABEL_KEY)
    return f"{shown(label)} ({item.get(ID_KEY)})" if isinstance(label, str) else shown(item.get(ID_KEY))


def _measure(shape: Mapping[str, Any]) -> Measure:
    """What a series shape measures: ``(None, "count")`` for a count, else ``(its field, its agg)``."""
    y = shape.get(Y) if isinstance(shape.get(Y), Mapping) else {}
    agg = str(y.get(AGG, ""))
    return (None, agg) if agg == COUNT else (y.get(FIELD), agg)


def _measure_said(measure: Measure) -> str:
    field, agg = measure
    return AGGREGATE_SAID.get(agg, agg).format(rows="rows", field=field_said(field or ""))


def _points_refusal(feed: Optional[Feed], name: str) -> Optional[str]:
    """The sentence for a series bound somewhere its feed keeps no points, or None where it keeps them."""
    if feed is not None and feed.kind == KIND_DATASOURCE:
        return None if is_telemetry_points(name) else NOT_TELEMETRY_POINTS
    return None if feed is not None and name == POINTS_PATH else NOT_POINTS


def _series_of(item: Mapping[str, Any]) -> List[Any]:
    return item.get(SERIES_KEY) if isinstance(item.get(SERIES_KEY), list) else []


def _series_bound(entry: Any) -> Optional[Bound]:
    """A series' binding, its feed's key read from ``/feeds/<key>/`` whatever follows it (``figure_feed.path_feed``):
    a near-miss path such as ``.../data/series/0/pointz`` still names its feed, so a telemetry feed refuses it."""
    bound = bound_feed(entry.get(POINTS_KEY)) if isinstance(entry, Mapping) else None
    if bound is None or bound[1]:
        return bound
    return (bound[0], path_feed(bound[0]), "")


def _bound_series(item: Mapping[str, Any]) -> List[Tuple[int, Bound]]:
    """Each series of the chart bound to a path, counted from 1 as a sentence names it, with its binding."""
    found = []
    for n, entry in enumerate(_series_of(item), start=1):
        bound = _series_bound(entry)
        if bound is not None:
            found.append((n, bound))
    return found


def _fitted_shape(item: Mapping[str, Any], rule: ChartKindRule, needs: str, feeds: Mapping[str, Feed], n: int,
                  bound: Bound) -> Mapping[str, Any]:
    """The shape series ``n`` reads, bound where its feed keeps points and of the shape ``needs`` takes."""
    path, key, name = bound
    refusal = _points_refusal(feeds.get(key), name)
    if refusal is not None:
        raise _refused(refusal.format(tile=_tile(item), n=n, path=shown(path)))
    feed = feeds[key]
    shape = feed.shape
    if shape.get(SHAPE_KIND) not in SHAPES_FOR_DATA[needs]:
        raise _refused(WRONG_SHAPE.format(tile=_tile(item), said=rule.said, verb=agreeing(rule, READS), n=n,
                                          key=key, shape=shape.get(SHAPE_KIND), needs=NEEDS_WORDS[needs]))
    if is_log_series(feed.kind, feed.source, shape):
        raise _refused(LOG_QUERY_NOT_SERIES.format(key=key))
    return shape


def _series_feeds(item: Mapping[str, Any], rule: ChartKindRule,
                  feeds: Mapping[str, Feed]) -> List[Mapping[str, Any]]:
    """The shapes the chart's bound series read, each fitted to the kind's data (module docstring)."""
    needs = data_of(rule, len(_series_of(item)))
    return [_fitted_shape(item, rule, needs, feeds, n, bound) for n, bound in _bound_series(item)]


def _check_first_kind(item: Mapping[str, Any], rule: ChartKindRule, feeds: Mapping[str, Feed]) -> None:
    """A first kind's series bound to a telemetry feed fit it (module docstring); no other series is refused."""
    for n, bound in _bound_series(item):
        feed = feeds.get(bound[1])
        if feed is not None and feed.kind == KIND_DATASOURCE:
            _fitted_shape(item, rule, POINTS_DATA, feeds, n, bound)


def _check_one_scale(item: Mapping[str, Any], rule: ChartKindRule, shapes: Sequence[Mapping[str, Any]]) -> None:
    """The bound series of a one-scale kind measure one thing (module docstring)."""
    measures = [_measure(shape) for shape in shapes if shape.get(SHAPE_KIND) == SERIES and Y in shape]
    # A count has no field and every other agg has one, so one field (or none) is one measure.
    other = next((measure for measure in measures[1:] if measure[0] != measures[0][0]), None)
    if other is not None:
        raise _refused(NOT_ONE_SCALE.format(tile=_tile(item), said=rule.said, first=_measure_said(measures[0]),
                                            second=_measure_said(other)))


def _check_chart(item: Mapping[str, Any], feeds: Mapping[str, Feed]) -> None:
    rule = rule_of(item.get(KIND_KEY))
    if rule is None:
        return
    if rule.name in FIRST_KINDS:
        _check_first_kind(item, rule, feeds)
        return
    shapes = _series_feeds(item, rule, feeds)
    if rule.one_scale:
        _check_one_scale(item, rule, shapes)


def _check_trend(item: Mapping[str, Any], feeds: Mapping[str, Feed]) -> None:
    bound = bound_feed(item.get(TREND_KEY))
    if bound is None:
        return
    path, key, name = bound
    if name != TREND_PATH or key not in feeds:
        raise _refused(TREND_NOT_TREND.format(tile=_tile(item), path=shown(path)))
    own = own_feed(item)
    if own is None:
        raise _refused(TREND_NO_FEED.format(tile=_tile(item), key=key))
    if own != key:
        raise _refused(TREND_NOT_OWN.format(tile=_tile(item), key=key, own=own))
    shape = feeds[key].shape
    if shape.get(SHAPE_KIND) not in NUMBER_KINDS or TREND_KEY not in shape:
        raise _refused(TREND_NO_TREND.format(tile=_tile(item), key=key))


def check_chart_fits(components: Sequence[Any], feeds: Sequence[Feed]) -> None:
    """Every chart of a new kind and every figure's trend fits the feeds it reads (module docstring);
    ``PageProblem`` (422) with the sentence of the first that does not."""
    by_key: Dict[str, Feed] = {feed.key: feed for feed in feeds}
    for item in components:
        if not isinstance(item, Mapping):
            continue
        if item.get(COMPONENT_KEY) == CHART:
            _check_chart(item, by_key)
        elif item.get(COMPONENT_KEY) == STAT:
            _check_trend(item, by_key)


__all__ = [
    "LOG_QUERY_NOT_SERIES", "NOT_ONE_SCALE", "NOT_POINTS", "NOT_TELEMETRY_POINTS", "TREND_NOT_OWN", "TREND_NOT_TREND", "TREND_NO_FEED", "TREND_NO_TREND",
    "WRONG_SHAPE", "check_chart_fits",
]
