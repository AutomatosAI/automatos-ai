"""PRD-300 telemetry charts (15 Dec 2026): what the guide tells Auto of a telemetry feed, while it is on.

A telemetry feed (PRD-308: a ``datasource`` source, Prometheus or Loki) answers data of its own form
(``services.dashboards.telemetry.shaped``): a chart bound to ``.../data/points`` on it passes every check and draws
empty, so Auto is told where its data is. Only while ``config.DASHBOARD_TELEMETRY_ENABLED`` is on; with it off the
guide reads as it did.

* ``source_rule()``, in the ``rules`` part: the fourth form of a source (``SOURCE_FORMS``), its shape the kind alone,
  that it has ``every``, and that its bindings are in the charts part. The rules part has little room, so it is one
  sentence.
* ``chart_lines(others)``, at the end of the ``charts`` part: where each shape's data is (``TELEMETRY_BINDING``), a Chart's
  one entry per series and the kinds that fit a time on x, a table's two sets of columns and ``presentation: "log"``.
* ``TELEMETRY_BINDING`` is also what the sources tool answers beside a datasource's metric names
  (``dashboard_source_datasource``), so the two say the same.

Every name and number is read from the code that applies it: the shape kinds, the series cap, the kinds, the columns.
"""
from __future__ import annotations

from typing import List, Sequence

from config import config
from services.a2ui_pages.catalogue import SERIES_MAX
from services.dashboards.feeds.definition import DATASOURCE_SHAPE_KINDS, KIND_DATASOURCE, SOURCE_FORMS
from services.dashboards.telemetry.shaped import (
    LOG_COLUMNS, LOG_PRESENTATION, LOG_QUERY_START, LOG_TIME, METRIC_COLUMNS, POINT_X, POINT_Y, POINTS, ROWS,
    TELEMETRY_CHART_KINDS, TOTAL, VALUE, series_points,
)

VALUE_SHAPE, SERIES_SHAPE, TABLE_SHAPE = DATASOURCE_SHAPE_KINDS
SHAPE_KINDS_SAID = " | ".join(DATASOURCE_SHAPE_KINDS)
SOURCE_RULE = ("While live telemetry is on, a source may also be {form}, a telemetry datasource's query. Its shape "
               "is {{\"kind\": {kinds}}} alone; it has every; its bindings: the charts part.")
TELEMETRY_BINDING = (
    f"A telemetry feed's data, whatever else its shape says: {VALUE_SHAPE} at .../data/{VALUE}; {SERIES_SHAPE}, the "
    f"{{{POINT_X}, {POINT_Y}}} points of each series its query answers at .../data/{series_points('<n>')}, n from "
    f"0, never at .../data/{POINTS}; {TABLE_SHAPE}, its rows at .../data/{ROWS} and their count at "
    f".../data/{TOTAL}.")
CHART_RULE = ("A Chart of a telemetry series feed has one entry in series for each series to draw ({first}, "
              "{second}, at most {most}). Its x is always a time, so {fits} fit, never {others}. "
              "platform_show_dashboard_tile draws up to {most} series, as {default} when kind is left out.")
TABLE_RULE = ("A telemetry table's rows from a LogQL log query (it starts with {start}) have the columns {log}: give "
              "its Table presentation: \"{presentation}\" and {time} a datetime format. From a PromQL query or a "
              "LogQL metric query they have {metric}. A log query takes a table shape (or a value: its count of "
              "lines); a series needs a metric query, such as count_over_time(...).")


def telemetry_on() -> bool:
    """Whether live telemetry is switched on for this install (``DASHBOARD_TELEMETRY_ENABLED``)."""
    return bool(config.DASHBOARD_TELEMETRY_ENABLED)


def _joined(names: List[str], last: str) -> str:
    """``a``, ``a and b`` or ``a, b and c`` (``last`` the word before the last name)."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"


def source_rule() -> str:
    """The rules part's sentence on the fourth form of a source (module docstring)."""
    return SOURCE_RULE.format(form=SOURCE_FORMS[KIND_DATASOURCE], kinds=SHAPE_KINDS_SAID)


def chart_lines(others: Sequence[str]) -> List[str]:
    """The charts part's lines on a telemetry feed (module docstring), ``others`` the kinds that draw the parts of a
    whole, which a time on x never fits (the charts part's own list). A new list on every call."""
    return [
        TELEMETRY_BINDING,
        CHART_RULE.format(first=series_points(0), second=series_points(1), most=SERIES_MAX,
                          fits=_joined(list(TELEMETRY_CHART_KINDS), "and"), others=_joined(list(others), "or"),
                          default=TELEMETRY_CHART_KINDS[0]),
        TABLE_RULE.format(start=LOG_QUERY_START, log=_joined(list(LOG_COLUMNS), "and"), presentation=LOG_PRESENTATION,
                          time=LOG_TIME, metric=_joined(list(METRIC_COLUMNS), "and")),
    ]


__all__ = ["CHART_RULE", "SOURCE_RULE", "TABLE_RULE", "TELEMETRY_BINDING", "chart_lines", "source_rule",
           "telemetry_on"]
