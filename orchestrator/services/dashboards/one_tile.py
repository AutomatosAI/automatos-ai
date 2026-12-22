"""PRD-300 (13 Dec 2026): one dashboard tile, laid out by the server from one feed and a few flat values. Pure.

The owner's decision: Auto answers with ONE dashboard tile drawn in the chat with real figures, which the person can
add to a dashboard. A small model must not write the whole document (the 13 Dec failure: a whole document to change
one word was not valid JSON), so Auto's ``platform_show_dashboard_tile`` takes the one object it already writes for a
trial, the feed, and flat values (a label, a chart's kind, a target, a currency, the person's sentence), and this
module lays the tile out.

``tile_of(params)`` reads and checks what was asked (``TileAsked``): the label (1 to ``LABEL_MAX`` characters, its
spacing collapsed), the feed (``feeds.definition.checked_feed`` under the label's key), and the flat values against
the feed's shape. Anything else is a ``PageProblem`` (422) with one sentence.

``one_tile_document(asked)`` is the dashboard document: the root ``Stack`` with that one tile, and the one feed in
``metadata.extensions.app_automatos_feeds``. No ``width`` (a dashboard the card joins gives it one), no data model,
core's catalogue. The tile's id and the feed's key are both the label as a key (``tile_key``). By the shape's kind:

==========================================  ==================================================================
shape                                       tile
==========================================  ==================================================================
value, count, sum, avg, min, max            ``Stat`` on ``.../data/value`` (``change`` too, with ``compare``;
                                            ``trend`` on ``.../data/trend``, with ``trend``)
the same, with a target                     ``Progress`` on ``.../data/value``, ``of`` the target (``ring: true``
                                            when asked)
series                                      ``Chart`` of ``kind`` (bar when left out) on ``.../data/points``: a
                                            kind that draws one series of points
pairs                                       ``Chart``, a scatter, on ``.../data/points``
grid                                        ``Chart`` of ``kind`` (heatmap when left out; or stacked bars or
                                            areas) on ``.../data/points``
top                                         ``Table`` of two columns, the ``by`` and the agg, on ``.../data/rows``
table keyed only title, second, status,     ``List`` on ``.../data/rows``
time (and title among them)
any other table                             ``Table`` of the shape's columns, a time column as a datetime
==========================================  ==================================================================

A kind that compares two or more series (bars and a line; stacked bars or areas from a series shape) needs more
than one feed, so one tile never takes it: each measure is its own tile. The draft's checks (``draft.check_draft``)
run on the result before anything is handed over.

A telemetry feed (PRD-308, a ``datasource`` source; 15 Dec 2026) answers data of its own form whatever else its shape
says (``telemetry.shaped``), so its tile is laid out from the shape's kind alone, never from its columns, limit, by or
y (the checks and the sentences: ``one_tile_telemetry``):

==========================================  ==================================================================
telemetry shape                             tile
==========================================  ==================================================================
value                                       ``Stat`` (or ``Progress`` with a target) on ``.../data/value``, never
                                            a change or a trend whatever the shape holds (the adapters write
                                            neither); its number format has no digits, so 0.03 a second is not 0
series                                      ``Chart`` of ``kind`` (line when left out; line, area or bar only)
                                            with one series on ``.../data/series/0/points``; refused for a
                                            LogQL log query, which answers rows
table, a log query                          ``Table`` of timestamp (a datetime), level, app and message on
                                            ``.../data/rows``, ``presentation: "log"``
table, any other query                      ``Table`` of metric, label and value on ``.../data/rows``
any other kind                              refused with one sentence that names the three
==========================================  ==================================================================

A table's ``limit`` is the source's, held to the catalogue's. The feed keeps its ``thresholds``; an ``alert`` is
refused before the trial: it belongs to a saved dashboard.
"""
from __future__ import annotations

import copy
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.catalogue import (
    A2UI_VERSION, CATALOG_ID, CHART_KINDS, COMPONENT_ID_MAX, FEEDS_EXTENSION, FEEDS_ROOT, LABEL_MAX, RING, ROOT_ID,
    SERIES_MAX, TREND,
)
from services.a2ui_pages.chart_kinds import CHART_KIND_RULES, GRID_DATA, POINTS_DATA, rule_of
from services.a2ui_pages.formats import CURRENCY_PATTERN, CURRENCY_STYLE
from services.dashboards.feeds.definition import KIND_DATASOURCE, Feed, check_new_alerts, checked_feed
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.one_tile_telemetry import check_telemetry_feed, telemetry_kind_of, telemetry_limit
from services.dashboards.shapes.check import (
    AVG, COMPARE, COUNT, GRID, MAX, MIN, PAIRS, SERIES, SUM, TABLE, TOP, VALUE,
)
from services.dashboards.telemetry.shaped import (
    LOG_PRESENTATION, LOG_TIME, TELEMETRY_CHART_KINDS, is_log_query, series_points, table_columns,
)
from services.module_host.module_pages import UNFIT, PageProblem

FIGURE_KINDS = (VALUE, COUNT, SUM, AVG, MIN, MAX)
STAT, PROGRESS, CHART, TABLE_COMPONENT, LIST_COMPONENT = "Stat", "Progress", "Chart", "Table", "List"
FALLBACK_KEY = "tile"
DIGIT_PREFIX = "t_"
NOT_KEY_CHARACTERS = re.compile(r"[^a-z0-9]+")
CURRENCY = re.compile(CURRENCY_PATTERN)
CURRENCY_DIGITS = 2
NUMBER_FORMAT: Mapping[str, Any] = {"style": "number", "digits": 0}
# A telemetry figure is often a small rate (0.03 errors a second): no digits, so the page writes up to three places.
TELEMETRY_NUMBER_FORMAT: Mapping[str, Any] = {"style": "number"}
TIME_FORMAT: Mapping[str, Any] = {"style": "datetime"}
# A table whose columns are keyed only with a List's item fields (and title among them) is drawn as a List.
LIST_KEYS = frozenset({"title", "second", "status", "time"})
LIST_TITLE = "title"
TIME_KEYS = frozenset({"time", "date"})
TIME_SUFFIX = "_at"
# A top shape's rows are {key, value}: the key column is named from the last part of ``by``, the value by its agg.
TOP_KEY, TOP_VALUE = "key", "value"
AGG_WORDS: Mapping[str, str] = {COUNT: "Count", SUM: "Total", AVG: "Average", MIN: "Lowest", MAX: "Highest"}
UNNAMED = "Item"
LABEL_KEY, FEED_KEY, KIND_KEY, TARGET_KEY, CURRENCY_KEY, SAID_KEY, RING_KEY = (
    "label", "feed", "kind", "target", "currency", "described_as", "ring")
PRESENTATION_KEY = "presentation"
TRUE_WORDS, FALSE_WORDS = ("true", "yes"), ("false", "no")
# The kinds one tile draws from each shape that is drawn as a chart, the first its default (more chart kinds): a
# series shape gives one series of points, so a kind that takes one; a pairs shape a scatter; a grid shape a heatmap
# or one-series stacked bars or areas.
KINDS_FOR_SHAPE: Mapping[str, Tuple[str, ...]] = {
    SERIES: tuple(rule.name for rule in CHART_KIND_RULES if rule.data == POINTS_DATA and rule.least == 1),
    PAIRS: ("scatter",),
    GRID: tuple(rule.name for rule in CHART_KIND_RULES if rule.data == GRID_DATA)
    + tuple(rule.name for rule in CHART_KIND_RULES if rule.or_grid),
}

BAD_LABEL = f"Give the tile a label: text of 1 to {LABEL_MAX} characters, as the person would read it."
BAD_KIND = "kind is a chart's kind: one of " + ", ".join(CHART_KINDS) + "."
KIND_NOT_A_SERIES = ("kind is a chart's, and only a series, pairs or grid shape is drawn as a chart: leave kind out, "
                     "or give the feed one of those shapes.")
KIND_NOT_FOR_SHAPE = ("kind {kind} does not fit a {shape} shape: a {shape} shape is drawn as {kinds}; leave kind out "
                      "for {default}.")
KIND_NEEDS_SERIES = ("kind {kind} compares two or more series, and one tile shows one feed: leave kind out, or show "
                     "each measure as its own tile.")
RING_NEEDS_TARGET = "ring is for a figure against a target: give target too, or leave ring out."
BAD_RING = "ring is true or false."
TARGET_NOT_A_FIGURE = ("target is for one figure (a value, count, sum, avg, min or max shape): leave it out for this "
                       "shape.")
BAD_TARGET = "target is a number above 0: the target the person named."
BAD_CURRENCY = "currency is three upper-case letters, such as EUR."
CURRENCY_NOT_TAKEN = ("currency is for a figure, a chart or a top list: a table's columns take none, so leave it "
                      "out.")


@dataclass(frozen=True)
class TileAsked:
    """What the tool was asked for, checked: the label, its key, the checked feed and the flat values."""

    label: str
    key: str
    feed: Feed = field(repr=False)
    kind: Optional[str] = None
    target: Optional[float] = None
    currency: Optional[str] = None
    described_as: Any = None
    ring: bool = False


def _refused(sentence: str) -> PageProblem:
    return PageProblem(UNFIT, sentence)


def tile_key(label: str) -> str:
    """The label as a component id and a feed key: lower-case letters, digits and underscores, at most
    ``COMPONENT_ID_MAX``, starting with a letter (``t_`` before a digit); ``tile`` when nothing is left or it
    would be the root's id."""
    plain = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii").lower()
    key = NOT_KEY_CHARACTERS.sub("_", plain).strip("_")
    if key[:1].isdigit():
        key = DIGIT_PREFIX + key
    key = key[:COMPONENT_ID_MAX].rstrip("_")
    return FALLBACK_KEY if not key or key == ROOT_ID else key


def _label_of(value: Any) -> str:
    label = " ".join(value.split()) if isinstance(value, str) else ""
    if not label or len(label) > LABEL_MAX:
        raise _refused(BAD_LABEL)
    return label


def _feed_of(key: str, value: Any) -> Feed:
    try:
        feed = checked_feed(key, value)
        check_new_alerts((feed,))
        return feed
    except FeedRefused as refused:
        raise _refused(refused.message) from None


def _kind_of(value: Any, shape_kind: str, telemetry: bool = False) -> Optional[str]:
    if value is None:
        return None
    if value not in CHART_KINDS:
        raise _refused(BAD_KIND)
    if telemetry and shape_kind == SERIES:
        return telemetry_kind_of(value)
    kinds = KINDS_FOR_SHAPE.get(shape_kind)
    if kinds is None:
        raise _refused(KIND_NOT_A_SERIES)
    if value in kinds:
        return value
    rule = rule_of(value)
    if shape_kind == SERIES and rule is not None and rule.least > 1:
        raise _refused(KIND_NEEDS_SERIES.format(kind=value))
    raise _refused(KIND_NOT_FOR_SHAPE.format(kind=value, shape=shape_kind, kinds=", ".join(kinds),
                                             default=kinds[0]))


def _ring_of(value: Any, target: Optional[float]) -> bool:
    """Whether a figure against its target is drawn as a ring: true or false, or its text."""
    said = value.strip().lower() if isinstance(value, str) else value
    if said is None or said is False or said in FALSE_WORDS:
        return False
    if said is not True and said not in TRUE_WORDS:
        raise _refused(BAD_RING)
    if target is None:
        raise _refused(RING_NEEDS_TARGET)
    return True


def _target_of(value: Any, shape_kind: str) -> Optional[float]:
    if value is None:
        return None
    if shape_kind not in FIGURE_KINDS:
        raise _refused(TARGET_NOT_A_FIGURE)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise _refused(BAD_TARGET)
    return value


def _currency_of(value: Any, shape_kind: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or CURRENCY.fullmatch(value) is None:
        raise _refused(BAD_CURRENCY)
    if shape_kind == TABLE:
        raise _refused(CURRENCY_NOT_TAKEN)
    return value


def tile_of(params: Mapping[str, Any], *, allow_alert: bool = False) -> TileAsked:
    """What ``params`` ask for, checked (module docstring); ``PageProblem`` (422) with one sentence otherwise. The
    sentence the person said is passed on as given: the caller checks it as a dashboard's."""
    label = _label_of(params.get(LABEL_KEY))
    key = tile_key(label)
    feed = _feed_of(key, params.get(FEED_KEY))
    telemetry = feed.kind == KIND_DATASOURCE
    if telemetry:
        check_telemetry_feed(feed, allow_alert=allow_alert)
    shape_kind = feed.shape["kind"]
    target = _target_of(params.get(TARGET_KEY), shape_kind)
    return TileAsked(label=label, key=key, feed=feed, kind=_kind_of(params.get(KIND_KEY), shape_kind, telemetry),
                     target=target, currency=_currency_of(params.get(CURRENCY_KEY), shape_kind),
                     described_as=params.get(SAID_KEY), ring=_ring_of(params.get(RING_KEY), target))


# ── laying the tile out ──────────────────────────────────────────────────────

def _bound(asked: TileAsked, name: str) -> Dict[str, str]:
    """A binding to ``name`` of the tile's feed's shaped data."""
    return {"@path": f"/{FEEDS_ROOT}/{asked.key}/data/{name}"}


def _money_or_number(asked: TileAsked) -> Dict[str, Any]:
    if asked.currency is not None:
        return {"style": CURRENCY_STYLE, "currency": asked.currency, "digits": CURRENCY_DIGITS}
    return dict(NUMBER_FORMAT)


def _money(asked: TileAsked) -> Dict[str, Any]:
    """A format for money when a currency was given, else nothing."""
    return {"format": _money_or_number(asked)} if asked.currency is not None else {}


def _words(name: str) -> str:
    """A key or a field's name in words: ``created_at`` is ``Created at``; ``Item`` when it holds no word."""
    words = " ".join(name.replace("_", " ").split())[:LABEL_MAX]
    return words[:1].upper() + words[1:] if words else UNNAMED


def _last_part(pointer: str) -> str:
    """The last part of a JSON Pointer, unescaped (``~1`` is ``/``, ``~0`` is ``~``)."""
    return pointer.rsplit("/", 1)[-1].replace("~1", "/").replace("~0", "~")


def _progress(asked: TileAsked, number: Mapping[str, Any]) -> Dict[str, Any]:
    """A figure against its target, in the format ``number``."""
    ring = {RING: True} if asked.ring else {}
    return {"component": PROGRESS, "label": asked.label, "value": _bound(asked, "value"), "of": asked.target,
            **ring, "format": dict(number)}


def _figure(asked: TileAsked) -> Dict[str, Any]:
    if asked.target is not None:
        return _progress(asked, _money_or_number(asked))
    change = {"change": _bound(asked, "change")} if COMPARE in asked.feed.shape else {}
    trend = {TREND: _bound(asked, TREND)} if TREND in asked.feed.shape else {}
    return {"component": STAT, "label": asked.label, "value": _bound(asked, "value"), **change, **trend,
            "format": _money_or_number(asked)}


def _chart(asked: TileAsked) -> Dict[str, Any]:
    default = KINDS_FOR_SHAPE[asked.feed.shape["kind"]][0]
    return {"component": CHART, "label": asked.label, "kind": asked.kind or default,
            "series": [{"label": asked.label, "points": _bound(asked, "points")}], **_money(asked)}


def _top(asked: TileAsked) -> Dict[str, Any]:
    shape = asked.feed.shape
    columns = [{"key": TOP_KEY, "label": _words(_last_part(shape["by"]))},
               {"key": TOP_VALUE, "label": AGG_WORDS[shape["y"]["agg"]], **_money(asked)}]
    return {"component": TABLE_COMPONENT, "label": asked.label, "columns": columns, "rows": _bound(asked, "rows"),
            "limit": shape["limit"]}


def _column(key: str) -> Dict[str, Any]:
    timed = key in TIME_KEYS or key.endswith(TIME_SUFFIX)
    return {"key": key, "label": _words(key), **({"format": dict(TIME_FORMAT)} if timed else {})}


def _table(asked: TileAsked) -> Dict[str, Any]:
    shape = asked.feed.shape
    keys: List[str] = [column["key"] for column in shape["columns"]]
    if set(keys) <= LIST_KEYS and LIST_TITLE in keys:
        return {"component": LIST_COMPONENT, "label": asked.label, "items": _bound(asked, "rows"),
                "limit": shape["limit"]}
    return {"component": TABLE_COMPONENT, "label": asked.label, "columns": [_column(key) for key in keys],
            "rows": _bound(asked, "rows"), "limit": shape["limit"]}


def _telemetry_figure(asked: TileAsked) -> Dict[str, Any]:
    """A telemetry value: a Stat or a Progress with no change or trend, its number without fixed digits (module
    docstring); money as any figure's."""
    number = _money_or_number(asked) if asked.currency is not None else TELEMETRY_NUMBER_FORMAT
    if asked.target is not None:
        return _progress(asked, number)
    return {"component": STAT, "label": asked.label, "value": _bound(asked, "value"), "format": dict(number)}


def _telemetry_chart(asked: TileAsked, series_labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """A telemetry series: 1 to ``SERIES_MAX`` series of a kind its time on x fits (PRD-311 Wave 2)."""
    labels = list(series_labels[:SERIES_MAX]) if series_labels else [asked.label]
    series = [{"label": label, "points": _bound(asked, series_points(idx))} for idx, label in enumerate(labels)]
    return {"component": CHART, "label": asked.label, "kind": asked.kind or TELEMETRY_CHART_KINDS[0],
            "series": series, **_money(asked)}


def _telemetry_column(key: str) -> Dict[str, Any]:
    timed = {"format": dict(TIME_FORMAT)} if key == LOG_TIME else {}
    return {"key": key, "label": _words(key), **timed}


def _telemetry_table(asked: TileAsked) -> Dict[str, Any]:
    """A telemetry table: the known columns of its query, a log query's drawn as log rows (module docstring)."""
    source = asked.feed.source
    log = {PRESENTATION_KEY: LOG_PRESENTATION} if is_log_query(source) else {}
    return {"component": TABLE_COMPONENT, "label": asked.label,
            "columns": [_telemetry_column(key) for key in table_columns(source)], "rows": _bound(asked, "rows"),
            "limit": telemetry_limit(source), **log}


_LAID_OUT: Mapping[str, Callable[[TileAsked], Dict[str, Any]]] = {
    **{kind: _figure for kind in FIGURE_KINDS}, SERIES: _chart, PAIRS: _chart, GRID: _chart, TOP: _top,
    TABLE: _table,
}
# A telemetry feed's tile, by its shape's kind alone (``check_telemetry_feed`` let no other kind through).
_TELEMETRY_LAID_OUT: Mapping[str, Callable[[TileAsked], Dict[str, Any]]] = {
    VALUE: _telemetry_figure, SERIES: _telemetry_chart, TABLE: _telemetry_table,
}


def one_tile(asked: TileAsked, *, series_labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The tile alone: its id, its component and properties by the shape's kind (module docstring), its feed."""
    if asked.feed.kind == KIND_DATASOURCE and asked.feed.shape["kind"] == SERIES:
        return {"id": asked.key, **_telemetry_chart(asked, series_labels=series_labels), "feed": asked.key}
    laid_out = _TELEMETRY_LAID_OUT if asked.feed.kind == KIND_DATASOURCE else _LAID_OUT
    return {"id": asked.key, **laid_out[asked.feed.shape["kind"]](asked), "feed": asked.key}


def feed_definition(feed: Feed, *, include_alert: bool = False) -> Dict[str, Any]:
    """The checked feed as it stands in a document: ``{source, shape, every?, thresholds?, alert?}``, a new dict. A
    telemetry feed keeps its thresholds (and its alert when composing a full dashboard)."""
    every = {"every": feed.every} if feed.every is not None else {}
    thresholds = {"thresholds": dict(feed.thresholds)} if feed.thresholds is not None else {}
    alert = {"alert": copy.deepcopy(dict(feed.alert))} if include_alert and feed.alert is not None else {}
    return {"source": copy.deepcopy(dict(feed.source)), "shape": copy.deepcopy(dict(feed.shape)), **every,
            **thresholds, **alert}


def one_tile_document(asked: TileAsked, *, series_labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The dashboard document of the one tile (module docstring): a new dict on every call."""
    return {"version": A2UI_VERSION, "createSurface": {
        "catalogId": CATALOG_ID,
        "components": [
            {"id": ROOT_ID, "component": "Stack", "children": [asked.key]},
            one_tile(asked, series_labels=series_labels),
        ],
        "metadata": {"extensions": {FEEDS_EXTENSION: {asked.key: feed_definition(asked.feed)}}},
    }}


__all__ = [
    "BAD_CURRENCY", "BAD_KIND", "BAD_LABEL", "BAD_RING", "BAD_TARGET", "CURRENCY_NOT_TAKEN", "FIGURE_KINDS",
    "KINDS_FOR_SHAPE", "KIND_NEEDS_SERIES", "KIND_NOT_A_SERIES", "KIND_NOT_FOR_SHAPE", "RING_NEEDS_TARGET",
    "TARGET_NOT_A_FIGURE", "TileAsked", "feed_definition", "one_tile", "one_tile_document", "tile_key", "tile_of",
]
