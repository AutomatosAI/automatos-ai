"""PRD-300 more chart kinds (14 Dec 2026): the guide's ``charts`` part, what Auto reads before it chooses a chart.

One line for each of the fifteen kinds (when it fits, how many series it takes, which shape feeds it), then the
rules every chart keeps: colours in order and never repeated, one scale and so one axis, the ``pairs`` and ``grid``
shapes with one feed each, a figure's ``trend`` and a target's ``ring``, and what the tile tool and the change tool
do with them. Every name, number and series range is read from ``chart_kinds.CHART_KIND_RULES``, the shape checker
and the shapes' constants, never typed here; only the words of when a kind fits are this module's
(``KIND_FITS``, one for every kind: a test holds them to the kinds).

A chart binds ``/feeds/<key>/data/points`` of a series, pairs or grid shape; a telemetry feed keeps its series
elsewhere (15 Dec 2026), so while live telemetry is on the part ends with where a telemetry feed's data is, how a
Chart binds each of its series and which kinds fit (``dashboard_guide_telemetry.chart_lines``). With it off the part
says nothing of telemetry.

It must reach the model whole, as every part, with telemetry on and off
(``tests/test_prd300_auto_reads_the_whole_guide.py`` measures it).
"""
from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any, List, Mapping

from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.chart_kinds import (
    CHART_KIND_RULES, GRID_COLUMNS_MAX, GRID_DATA, GRID_GROUPS_MAX, PAIRS_DATA, PAIRS_MAX, TREND_POINTS,
    ChartKindRule, series_words,
)
from modules.tools.discovery import dashboard_guide_telemetry as telemetry
from services.dashboards.shapes.buckets import CYCLIC_BUCKETS, HOUR_OF_DAY, WEEKDAY

# When each kind fits, in a few words; its series and its shape are read from its rule.
KIND_FITS: Mapping[str, str] = MappingProxyType({
    "bar": "amounts compared across categories or over time.",
    "line": "a course over time; several measures of one unit.",
    "area": "one total over time, its size at a glance.",
    "parts": "the parts of a whole as one divided bar with each share; past five the smallest fold into Other.",
    "bar-horizontal": "many categories, or long names, ranked largest first.",
    "bar-stacked": "the parts of each total, compared across categories or time.",
    "bar-line": "one measure as bars and its target or average as the line, one unit; the line is the last series.",
    "area-stacked": "how the parts of a total change over time.",
    "pie": "one whole split into up to five parts, read at a glance; past five the smallest fold into Other.",
    "donut": "as a pie, drawn as a ring.",
    "treemap": "many parts of one whole by size, up to twelve, then Other.",
    "funnel": "the stages a count passes through, largest first, each with its share of the first.",
    "radar": "a few measures of one unit across 3 to 12 categories.",
    "scatter": "how two numbers of each row relate, such as orders against spend.",
    "heatmap": "one number across two dimensions, such as the day of the week by the hour of the day.",
})
CHARTS_SAY = (f"Chart kinds. A Chart's kind is one word, below with when it fits, its series and its shape. A "
              f"chart binds each series' points to /{FEEDS_ROOT}/<key>/data/points of a series, pairs or grid shape. "
              "Choose by the question the person asks, never for variety.")
KIND_LINE = "{name}: {fits} {takes}, {source}."
SOURCES: Mapping[str, str] = MappingProxyType({
    "points": "each from a series shape",
    PAIRS_DATA: "each from a pairs shape",
    GRID_DATA: "from a grid shape",
})
OR_GRID_SOURCE = "each from a series shape; one series from a grid shape"
# The kinds of the parts of one whole, read from a series keyed by a field.
KEYED_KINDS = ("parts", "pie", "donut", "treemap", "funnel", "radar")
KEYED_SOURCE = "from a series shape keyed by a field (no bucket)"
COLOUR_RULE = "Colours follow the series or the parts in order, five at most, never repeated; more fold into Other."
ONE_AXIS_RULE = ("A chart has one scale. Never put two measures of different units or size on one chart: give each its "
                 "own tile, side by side, a half each. bar-line, the stacked kinds and radar take one measure (all "
                 "counts, or all of one field); a save refuses others.")
PAIRS_EXAMPLE: Mapping[str, Any] = MappingProxyType({
    "kind": "pairs", "rows": "/customers", "x": {"field": "/orders_count"}, "y": {"field": "/total_spent"},
    "label": "/name"})
GRID_EXAMPLE: Mapping[str, Any] = MappingProxyType({
    "kind": "grid", "rows": "/orders", "x": {"field": "/created_at", "bucket": HOUR_OF_DAY},
    "group": {"field": "/created_at", "bucket": WEEKDAY}, "y": {"agg": "count"}})
PAIRS_RULE = ("pairs {{rows, x: {{field}}, y: {{field}}, label?: a pointer, where?}} gives {{points: [{{x, y, "
              "label?}}], total}}: each row whose x and y are numbers is a point, the first {most} kept; total counts "
              "them all. Example: {example}")
GRID_RULE = ("grid {{rows, x: {{field, bucket?}}, group: {{field, bucket?}}, y: {{agg, field?}}, where?}} gives "
             "{{points: [{{x, group, y}}], total}}: one number for each column (x) and row (group), the newest "
             "{columns} columns and the {groups} largest rows kept. Its bucket may also be {cyclic} (UTC); "
             "{hour} on x only. Example: {example}")
TREND_RULE = ("A count, sum, avg, min or max shape may take trend {{field, bucket}}: its data then also holds trend, "
              "the last {points} buckets ending now. A Stat shows it with trend bound to .../data/trend of the "
              "Stat's own feed.")
RING_RULE = "A Progress takes ring: true to draw its share of the target as a ring instead of a bar."
TOOLS_RULE = ("platform_show_dashboard_tile draws a series shape as kind (bar when left out; a kind of one series), a "
              "pairs shape as a scatter, a grid shape as a heatmap (or bar-stacked, area-stacked), and takes ring "
              "with target. platform_change_dashboard changes a kind where the chart's feed fits it, ring on a "
              "Progress and trend on a Stat whose shape has a trend.")


def _compact(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), separators=(",", ":"))


def _source(rule: ChartKindRule) -> str:
    if rule.name in KEYED_KINDS:
        return KEYED_SOURCE
    return OR_GRID_SOURCE if rule.or_grid else SOURCES[rule.data]


def _kind_line(rule: ChartKindRule) -> str:
    return KIND_LINE.format(name=rule.name, fits=KIND_FITS[rule.name], takes=series_words(rule).capitalize(),
                            source=_source(rule))


def chart_lines() -> List[str]:
    """The ``charts`` part (module docstring). A new list on every call."""
    return [
        CHARTS_SAY,
        *(_kind_line(rule) for rule in CHART_KIND_RULES),
        COLOUR_RULE,
        ONE_AXIS_RULE,
        PAIRS_RULE.format(most=PAIRS_MAX, example=_compact(PAIRS_EXAMPLE)),
        GRID_RULE.format(columns=GRID_COLUMNS_MAX, groups=GRID_GROUPS_MAX, cyclic=" or ".join(CYCLIC_BUCKETS),
                         hour=HOUR_OF_DAY, example=_compact(GRID_EXAMPLE)),
        TREND_RULE.format(points=TREND_POINTS),
        RING_RULE,
        TOOLS_RULE,
        *(telemetry.chart_lines(KEYED_KINDS) if telemetry.telemetry_on() else []),
    ]


__all__ = ["CHARTS_SAY", "COLOUR_RULE", "GRID_EXAMPLE", "KIND_FITS", "ONE_AXIS_RULE", "PAIRS_EXAMPLE", "chart_lines"]
