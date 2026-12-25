"""PRD-300 telemetry charts (15 Dec 2026): what a telemetry feed's shaped data holds, as core writes it. Pure.

A datasource feed (PRD-308) answers data of its own form, written by ``telemetry.adapters`` from the shape's kind
alone (the runner reads no other key of the shape):

=========  ===========================================================================================
shape      shaped data
=========  ===========================================================================================
value      ``{"value"}`` (a log query's: how many lines it answered, up to the feed's limit); a query that answers
           several series also gives ``"values"``, every series' value, which an alert rule watches the worst of
series     ``{"series": [{"label", "points": [{"x": an ISO time, "y"}]}]}``: series n's points are at
           ``/feeds/<key>/data/series/<n>/points``, counted from 0, never at ``.../data/points``; a query
           that answers more series than are kept also gives ``"values"``, every series' newest value, for
           its alert rule alone. A log
           query with a series shape answers ``{"rows", "total"}``, never series, so its chart would draw
           empty: the save check and the tile tool refuse it (``is_log_series``, ``LOG_QUERY_NOT_SERIES``)
table      a log query (LogQL that starts with a stream selector, ``{``, past any leading brackets and spaces):
           ``{"rows": [{"timestamp", "level", "app", "message"}], "total"}`` (``LOG_COLUMNS``); a PromQL
           query or a LogQL metric query:
           ``{"rows": [{"metric", "label", "value"}], "total"}`` (``METRIC_COLUMNS``)
=========  ===========================================================================================

A value or series shape may also carry two marks for its alert rule, never drawn and never in an outline
(``adapters.EMPTY_KEY``: the query answered no series at all; ``adapters.INFINITE_KEY``: a sample was +Inf or
-Inf, which JSON cannot hold as a number). Every key above is core's own, never the answer's, so the outline of a telemetry feed's shaped data shows them
(``feed_data_keys``); a series' label, a metric's name and a log line are values, and an outline never shows a value.
x is always a time, so a telemetry series is drawn as one of ``TELEMETRY_CHART_KINDS``, the first when none is named.
The tests hold these keys to what the adapters write.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Optional, Tuple, Union

from services.dashboards.feeds.definition import KIND_DATASOURCE
from services.dashboards.shapes.apply import shaped_keys, written_keys

ENGINE_LOKI = "loki"
# A LogQL log query starts with its stream selector, perhaps inside brackets (``({app="shop"})``); a metric query
# starts with a function or an aggregation, inside brackets or not.
LOG_QUERY_START = "{"
LOG_QUERY_LEAD = "( \t\r\n"
VALUE, VALUES, SERIES, ROWS, TOTAL = "value", "values", "series", "rows", "total"
SERIES_LABEL, POINTS, POINT_X, POINT_Y = "label", "points", "x", "y"
LOG_TIME = "timestamp"
LOG_COLUMNS: Tuple[str, ...] = (LOG_TIME, "level", "app", "message")
METRIC_COLUMNS: Tuple[str, ...] = ("metric", "label", "value")
LOG_PRESENTATION = "log"
TELEMETRY_DATA_KEYS: FrozenSet[str] = frozenset(
    {VALUE, VALUES, SERIES, ROWS, TOTAL, SERIES_LABEL, POINTS, POINT_X, POINT_Y, *LOG_COLUMNS, *METRIC_COLUMNS})
# The kinds a telemetry series is drawn as (its x is a time), the default first.
TELEMETRY_CHART_KINDS: Tuple[str, ...] = ("line", "area", "bar")
SERIES_POINTS = "series/{n}/points"
SHAPE_KIND = "kind"
# One sentence for the save check and the tile tool: a log query answers rows (a value counts them), never series.
LOG_QUERY_NOT_SERIES = ("The feed '{key}' is a LogQL log query, which answers rows, never series: give it a table "
                        "shape, or make it a metric query such as count_over_time(...).")


def is_log_query(source: Mapping[str, Any]) -> bool:
    """Whether a datasource feed's ``source`` is a LogQL log query, whose table rows are log lines (module
    docstring): its first character past any leading brackets and spaces is ``{``, so ``( {app="shop"} |= "error" )``
    is one and ``(sum(rate({app="shop"}[5m])))`` is not. The query is stored stripped, and the tenant enforcer
    refuses a comment before it."""
    query = source.get("query")
    return source.get("engine") == ENGINE_LOKI and isinstance(query, str) and query.lstrip(LOG_QUERY_LEAD).startswith(
        LOG_QUERY_START)


def is_log_series(source_kind: Optional[str], source: Mapping[str, Any], shape: Mapping[str, Any]) -> bool:
    """Whether a feed is a telemetry log query with a series shape, which answers no series (module docstring)."""
    return source_kind == KIND_DATASOURCE and shape.get(SHAPE_KIND) == SERIES and is_log_query(source)


def table_columns(source: Mapping[str, Any]) -> Tuple[str, ...]:
    """The keys of each row of a telemetry table from ``source``: a log query's or a metric query's."""
    return LOG_COLUMNS if is_log_query(source) else METRIC_COLUMNS


def series_points(n: Union[int, str]) -> str:
    """The name after ``data/`` of a telemetry feed's series ``n`` points, ``series/<n>/points`` (``n`` a number, or
    a placeholder in a sentence)."""
    return SERIES_POINTS.format(n=n)


def feed_data_keys(source_kind: Optional[str], shape: Any) -> FrozenSet[str]:
    """The keys an outline of a feed's shaped data may show: a telemetry feed's own (``TELEMETRY_DATA_KEYS``), else
    the keys its shape writes (``shapes.apply.shaped_keys``)."""
    return TELEMETRY_DATA_KEYS if source_kind == KIND_DATASOURCE else shaped_keys(shape)


def feed_written_keys(source_kind: Optional[str], shape: Any) -> FrozenSet[str]:
    """The keys a feed's shaped data holds, for a caller told the keys alone: a telemetry feed's own, else the ones its
    shape writes (``shapes.apply.written_keys``)."""
    return TELEMETRY_DATA_KEYS if source_kind == KIND_DATASOURCE else written_keys(shape)


def source_kind_of(definition: Any) -> Optional[str]:
    """The kind of a feed definition's source as sent (before any check), or None."""
    source = definition.get("source") if isinstance(definition, Mapping) else None
    kind = source.get("kind") if isinstance(source, Mapping) else None
    return kind if isinstance(kind, str) else None


__all__ = [
    "LOG_COLUMNS", "LOG_PRESENTATION", "LOG_QUERY_NOT_SERIES", "LOG_QUERY_START", "LOG_TIME", "METRIC_COLUMNS", "POINTS",
    "POINT_X", "POINT_Y",
    "ROWS", "SERIES", "SERIES_LABEL", "TELEMETRY_CHART_KINDS", "TELEMETRY_DATA_KEYS", "TOTAL", "VALUE", "VALUES",
    "feed_data_keys", "feed_written_keys", "is_log_query", "is_log_series", "series_points", "source_kind_of", "table_columns",
]
