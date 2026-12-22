"""PRD-300 telemetry charts (15 Dec 2026): what one tile in the chat takes from a telemetry feed. Pure.

A telemetry feed (PRD-308, a ``datasource`` source) answers data of its own form whatever else its shape says
(``telemetry.shaped``): the runner reads the shape's kind alone. So ``one_tile`` lays its tile out from that kind and
never reads columns, limit, by or y from its shape (the table in ``one_tile``'s docstring). Here, the checks and the
numbers it takes:

* ``check_telemetry_feed``: the shape's kind is value, series or table; any other (count, sum, top and the rest) is
  refused with one sentence that names the three (``NOT_A_TELEMETRY_SHAPE``). A LogQL log query with a series shape
  is refused (``telemetry.shaped.LOG_QUERY_NOT_SERIES``, the save check's sentence): it answers rows, never series;
  its value (how many lines) stays allowed. An ``alert`` is refused too, before
  the trial (``ALERT_NOT_IN_THE_CHAT``): an alert belongs to a saved dashboard. Its ``thresholds`` stay on the feed.
* ``telemetry_kind_of``: a series' x is always a time, so its chart is line, area or bar
  (``TELEMETRY_CHART_KINDS``); any other kind is refused with one sentence (``KIND_NOT_FOR_TELEMETRY``).
* ``telemetry_limit``: a table's rows shown, the source's ``limit`` (the adapters' default when it gives none), held
  to the catalogue's ``TABLE_LIMIT_MAX``.

How many series the query answers is known only after the trial: ``dashboard_tile`` refuses more than one.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from services.a2ui_pages.catalogue import TABLE_LIMIT_MAX
from services.dashboards.feeds.definition import DATASOURCE_SHAPE_KINDS, Feed
from services.dashboards.telemetry.adapters import DEFAULT_LOG_LIMIT
from services.dashboards.telemetry.shaped import LOG_QUERY_NOT_SERIES, TELEMETRY_CHART_KINDS, is_log_series
from services.module_host.errors import shown
from services.module_host.module_pages import UNFIT, PageProblem

LIMIT_KEY = "limit"
SHAPES_SAID = " or ".join(json.dumps({"kind": kind}) for kind in DATASOURCE_SHAPE_KINDS)
KINDS_SAID = ", ".join(TELEMETRY_CHART_KINDS[:-1]) + " or " + TELEMETRY_CHART_KINDS[-1]
NOT_A_TELEMETRY_SHAPE = "A telemetry feed's shape is {shapes}, and this one is {kind}: give it one of the three."
KIND_NOT_FOR_TELEMETRY = ("kind {kind} does not fit a telemetry series, whose x is always a time: use {kinds}, or "
                          "leave kind out for {default}.")
ALERT_NOT_IN_THE_CHAT = ("A tile in the chat takes no alert: an alert belongs to a saved dashboard. Leave alert out of "
                         "the feed, or draft a dashboard with platform_draft_dashboard.")


def _refused(sentence: str) -> PageProblem:
    return PageProblem(UNFIT, sentence)


def check_telemetry_feed(feed: Feed, *, allow_alert: bool = False) -> None:
    """A telemetry feed one tile can draw (module docstring); ``PageProblem`` (422) with one sentence otherwise."""
    kind = feed.shape.get("kind")
    if kind not in DATASOURCE_SHAPE_KINDS:
        raise _refused(NOT_A_TELEMETRY_SHAPE.format(shapes=SHAPES_SAID, kind=shown(kind)))
    if is_log_series(feed.kind, feed.source, feed.shape):
        raise _refused(LOG_QUERY_NOT_SERIES.format(key=feed.key))
    if not allow_alert and feed.alert is not None:
        raise _refused(ALERT_NOT_IN_THE_CHAT)


def telemetry_kind_of(kind: str) -> str:
    """``kind``, a chart's kind, when it fits a telemetry series (module docstring); ``PageProblem`` otherwise."""
    if kind not in TELEMETRY_CHART_KINDS:
        raise _refused(KIND_NOT_FOR_TELEMETRY.format(kind=kind, kinds=KINDS_SAID, default=TELEMETRY_CHART_KINDS[0]))
    return kind


def telemetry_limit(source: Mapping[str, Any]) -> int:
    """How many rows a telemetry table shows (module docstring)."""
    limit = source.get(LIMIT_KEY)
    return min(limit if isinstance(limit, int) else DEFAULT_LOG_LIMIT, TABLE_LIMIT_MAX)


__all__ = [
    "ALERT_NOT_IN_THE_CHAT", "KINDS_SAID", "KIND_NOT_FOR_TELEMETRY", "NOT_A_TELEMETRY_SHAPE", "SHAPES_SAID",
    "check_telemetry_feed", "telemetry_kind_of", "telemetry_limit",
]
