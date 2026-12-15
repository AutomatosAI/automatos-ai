"""PRD-300 more chart kinds (14 Dec 2026): the feed a tile binds to, and a figure's own feed. Pure.

One rule for the save checks (``chart_fit``) and for the edits Auto's change tool makes (``chart_edits``), so a
trend line the change tool turns on is never refused by the save that follows, nor the other way round:

* ``bound_feed``: a binding as its path, the feed's key and the name after ``data/`` (key and name empty when the
  path is not ``/feeds/<key>/data/<name>``); None for a value written in the page. A telemetry feed's query answers
  several series at once, so one series' points are the name ``series/<n>/points``, ``<n>`` written with no leading
  zero (``0`` or ``[1-9][0-9]*``): the browser reads nothing at ``series/007/points``. The frontend's
  ``lib/dashboards/chart-edit.ts`` ``FEED_PATH`` holds the same rule.
* ``path_feed``: the feed key a path names after ``/feeds/``, whatever follows it, or empty. The save check
  (``chart_fit``) reads it to find the feed of a near-miss path that ``bound_feed`` names no key for.
* ``own_feed``: a figure's own feed is its ``feed`` property, else the feed its ``value`` reads; None when it has
  neither.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Tuple

from services.a2ui_pages.catalogue import FEED_KEY_PATTERN, FEEDS_ROOT
from services.a2ui_pages.kinds import PATH_KEY, is_binding

FEED_KEY, VALUE_KEY = "feed", "value"
# FEED_KEY_PATTERN without its anchors, inside a whole binding's path.
TELEMETRY_POINTS = r"series/(?:0|[1-9][0-9]*)/points"
FEED_PATH = re.compile(rf"^/{FEEDS_ROOT}/({FEED_KEY_PATTERN.strip('^$')})/data/([^/]+|{TELEMETRY_POINTS})$")
FEED_PREFIX = re.compile(rf"^/{FEEDS_ROOT}/({FEED_KEY_PATTERN.strip('^$')})(?:/|$)")

Bound = Tuple[str, str, str]


def bound_feed(value: Any) -> Optional[Bound]:
    """``value`` as ``(its path, the feed's key, the name after data/)`` (module docstring), or None."""
    if not is_binding(value):
        return None
    path = str(value[PATH_KEY])
    found = FEED_PATH.fullmatch(path)
    return (path, found.group(1), found.group(2)) if found else (path, "", "")


def path_feed(path: str) -> str:
    """The feed key ``path`` names after ``/feeds/``, whatever follows it, or empty (module docstring)."""
    found = FEED_PREFIX.match(path)
    return found.group(1) if found else ""


def is_telemetry_points(name: str) -> bool:
    """Whether ``name``, a bound path's part after ``data/``, is one series' points of a telemetry feed."""
    return re.fullmatch(TELEMETRY_POINTS, name) is not None


def own_feed(part: Mapping[str, Any]) -> Optional[str]:
    """A figure's own feed: its ``feed`` property, else the feed its ``value`` reads; None when it has neither."""
    if isinstance(part.get(FEED_KEY), str):
        return part[FEED_KEY]
    bound = bound_feed(part.get(VALUE_KEY))
    return bound[1] if bound is not None and bound[1] else None


__all__ = ["FEED_PATH", "bound_feed", "is_telemetry_points", "own_feed", "path_feed"]
