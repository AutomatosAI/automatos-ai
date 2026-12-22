"""PRD-300 §5.13 (US-201): what a feed asks for and what it shows, in sentences. Pure: no database, no clock.

``describe(feed)`` answers ``{"asks": [<sentence>, ...], "shows": <sentence>}`` from a checked ``Feed``:

* ``asks``: one sentence for each parameter the definition gives, in its order. A tool feed's ``params``, a
  named read's ``params`` and a module feed's ``where`` filters. A time word is said in words ("the start of this
  week (Monday, 00:00 UTC)", "7 days before the start of this month (the 1st, 00:00 UTC)", "written as a date");
  a named read's period is said as days. A feed that gives no parameter asks for nothing: an empty list. A moment
  says it is UTC (G12) because ``shapes/times.py`` works every time word out in UTC, a week from Monday and a
  month from its first day, whatever the reader's own time zone.
* ``shows``: one sentence for the shape (``shapes/check.py``): how many, the sum, the average, the smallest or
  the largest of a field, a value, a series by its bucket, the largest groups, or a table with its columns and
  its limit; then its ``where`` tests and its comparison with the period before. A field is shown as the
  definition writes it, without the leading "/". A pairs shape is each row as a point of two numbers, a grid one
  figure for each column and row, and a figure with a trend says its course too (more chart kinds, 14 Dec 2026).

Every screen, and later the phone, says the same thing about a tile because the server writes it once here.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Sequence

from services.dashboards.feeds.definition import KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, Feed
from services.dashboards.feeds.reads import PERIOD, RANGE
from services.a2ui_pages.chart_kinds import TREND_POINTS
from services.dashboards.shapes.buckets import HOUR_OF_DAY, WEEKDAY
from services.dashboards.shapes.check import (
    AVG, BY, COLUMNS, COMPARE, COUNT, FIELD, GRID, GROUP, KIND, LIMIT, MAX, MIN, PAIRS, ROWS, SERIES, SORT, SUM,
    TABLE, TOP, TREND, VALUE, WHERE, X, Y,
)
from services.dashboards.shapes.check_parts import AGG, BUCKET, ORDER
from services.dashboards.shapes.check_where import AFTER, BEFORE, IS
from services.dashboards.shapes.times import (
    AS_KEY, DATE, NOW, OFFSET_KEY, START_OF_DAY, START_OF_MONTH, START_OF_WEEK, TIME_KEY, UNIX, meant_as_time_word,
)

ASKS, SHOWS = "asks", "shows"
VALUE_MAX_CHARS = 80
ELLIPSIS = "..."
ALL_ROWS = "rows"
DAYS_SUFFIX = "d"

NOW_SAID = "the moment it runs"
START_OF_DAY_SAID = "the start of today (00:00 UTC)"
START_OF_WEEK_SAID = "the start of this week (Monday, 00:00 UTC)"
START_OF_MONTH_SAID = "the start of this month (the 1st, 00:00 UTC)"
TIME_WORDS_SAID = {
    NOW: NOW_SAID,
    START_OF_DAY: START_OF_DAY_SAID,
    START_OF_WEEK: START_OF_WEEK_SAID,
    START_OF_MONTH: START_OF_MONTH_SAID,
}
WRITTEN_AS = {DATE: ", written as a date", UNIX: ", written as seconds since 1970"}
OFFSET_BEFORE = "{days} {unit} before {moment}"
OFFSET_AFTER = "{days} {unit} after {moment}"
PARAMETER = "{name} is {value}."
PERIOD_SAID = "the last {days} days"
RANGE_SAID = "the next {days} days"
ONE_DAY_SAID = "today"

AGGREGATE_SAID = {
    COUNT: "how many {rows}",
    SUM: "the sum of {field}",
    AVG: "the average of {field}",
    MIN: "the smallest {field}",
    MAX: "the largest {field}",
}
VALUE_SAID = "the value of {field}"
SERIES_SAID = "{y} by {bucket} of {field}"
SERIES_BY_VALUE = "{y} for each {field}"
TOP_SAID = "the {limit} largest by {y}, one for each {by}"
TABLE_SAID = "a table of {columns} {noun}, {limit} rows at most"
SORTED = {"asc": ", smallest {by} first", "desc": ", largest {by} first"}
WHERE_IS = "{field} is {value}"
WHERE_AFTER = "{field} is on or after {moment}"
WHERE_BEFORE = "{field} is before {moment}"
WHERE_JOIN = " and "
WHERE_SAID = ", where {tests}"
COMPARE_SAID = ", this {bucket} so far against the same stretch of the {bucket} before, by {field}"
PAIRS_SAID = "each row as a point, {x} against {y}"
GRID_SAID = "{y} for each {x} and {group}"
AXIS_BY_BUCKET = "{bucket} of {field}"
BUCKET_SAID = {WEEKDAY: "day of the week", HOUR_OF_DAY: "hour of the day"}
TREND_SAID = ", with its course over the last " + str(TREND_POINTS) + " {bucket}s of {field}"
UNCHECKED_SHOWS = "Nothing: this feed's definition does not pass its check."


def field_said(pointer: str) -> str:
    """A JSON Pointer as the definition writes it, without the leading "/"; the whole answer is "rows"."""
    return pointer[1:] if pointer.startswith("/") else (pointer or ALL_ROWS)


def time_word_said(word: Mapping[str, Any]) -> str:
    """A checked time word in words: the moment, the days from it, and how it is written when not ISO text."""
    moment = TIME_WORDS_SAID[word[TIME_KEY]]
    offset = int(word.get(OFFSET_KEY, 0))
    if offset:
        unit = "day" if abs(offset) == 1 else "days"
        template = OFFSET_AFTER if offset > 0 else OFFSET_BEFORE
        moment = template.format(days=abs(offset), unit=unit, moment=moment)
    return moment + WRITTEN_AS.get(word.get(AS_KEY), "")


def _words_inside(value: Any) -> Any:
    """``value`` with each time word inside it replaced by its words, as new plain data."""
    if meant_as_time_word(value):
        return time_word_said(value)
    if isinstance(value, dict):
        return {key: _words_inside(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_words_inside(item) for item in value]
    return value


def value_said(value: Any) -> str:
    """A parameter's value as text: a time word in words, text as it is, anything else as compact JSON, cut to
    ``VALUE_MAX_CHARS``."""
    said = _words_inside(value)
    text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False, separators=(", ", ": "))
    return text if len(text) <= VALUE_MAX_CHARS else text[:VALUE_MAX_CHARS - len(ELLIPSIS)] + ELLIPSIS


def _days_said(value: Any, template: str) -> Any:
    """A named read's "Nd" period or range in words; any other value as it is."""
    if isinstance(value, str) and value.endswith(DAYS_SUFFIX) and value[:-1].isdigit():
        days = int(value[:-1])
        return ONE_DAY_SAID if days == 1 and template == PERIOD_SAID else template.format(days=days)
    return value


def _read_param_said(name: str, value: Any) -> str:
    if name == PERIOD:
        value = _days_said(value, PERIOD_SAID)
    elif name == RANGE:
        value = _days_said(value, RANGE_SAID)
    return PARAMETER.format(name=name, value=value_said(value))


def asks_of(feed: Feed) -> List[str]:
    """One sentence for each parameter the feed's definition gives, in its order (module docstring)."""
    if feed.kind == KIND_MODULE:
        given = feed.source.get(WHERE) or {}
        return [PARAMETER.format(name=name, value=value_said(value)) for name, value in given.items()]
    if feed.kind == KIND_DATASOURCE:
        engine = feed.source.get("engine") or "telemetry"
        query = feed.source.get("query") or ""
        return [PARAMETER.format(name=f"{engine} query", value=value_said(query))]
    given = feed.source.get("params") or {}
    if feed.kind == KIND_AUTOMATOS:
        return [_read_param_said(name, value) for name, value in given.items()]
    return [PARAMETER.format(name=name, value=value_said(value)) for name, value in given.items()]


def _test_said(test: Mapping[str, Any]) -> str:
    field = field_said(test[FIELD])
    if IS in test:
        return WHERE_IS.format(field=field, value=value_said(test[IS]))
    if AFTER in test:
        return WHERE_AFTER.format(field=field, moment=time_word_said(test[AFTER]))
    return WHERE_BEFORE.format(field=field, moment=time_word_said(test[BEFORE]))


def _where_said(tests: Sequence[Mapping[str, Any]]) -> str:
    return WHERE_SAID.format(tests=WHERE_JOIN.join(_test_said(test) for test in tests)) if tests else ""


def _compare_said(compare: Any) -> str:
    if not compare:
        return ""
    return COMPARE_SAID.format(bucket=compare[BUCKET], field=field_said(compare[FIELD]))


def _y_said(y: Mapping[str, Any], rows: str) -> str:
    return AGGREGATE_SAID[y[AGG]].format(rows=rows, field=field_said(y.get(FIELD, "")))


def _trend_said(trend: Any) -> str:
    if not trend:
        return ""
    return TREND_SAID.format(bucket=trend[BUCKET], field=field_said(trend[FIELD]))


def _axis_said(axis: Mapping[str, Any]) -> str:
    """A grid's column or row in words: its field, or the bucket of its field ("day of the week of created_at")."""
    field = field_said(axis[FIELD])
    bucket = axis.get(BUCKET)
    return AXIS_BY_BUCKET.format(bucket=BUCKET_SAID.get(bucket, bucket), field=field) if bucket else field


def _pairs_said(shape: Mapping[str, Any]) -> str:
    return PAIRS_SAID.format(x=field_said(shape[X][FIELD]), y=field_said(shape[Y][FIELD]))


def _grid_said(shape: Mapping[str, Any], rows: str) -> str:
    return GRID_SAID.format(y=_y_said(shape[Y], rows), x=_axis_said(shape[X]), group=_axis_said(shape[GROUP]))


def _series_said(shape: Mapping[str, Any], rows: str) -> str:
    x, y = shape[X], _y_said(shape[Y], rows)
    if x.get(BUCKET):
        return SERIES_SAID.format(y=y, bucket=x[BUCKET], field=field_said(x[FIELD]))
    return SERIES_BY_VALUE.format(y=y, field=field_said(x[FIELD]))


def _table_said(shape: Mapping[str, Any]) -> str:
    columns = len(shape[COLUMNS])
    said = TABLE_SAID.format(columns=columns, noun="column" if columns == 1 else "columns", limit=shape[LIMIT])
    sort = shape.get(SORT)
    return said + (SORTED[sort[ORDER]].format(by=sort[BY]) if sort else "")


def _kind_said(shape: Mapping[str, Any]) -> str:
    """The first part of the sentence: what the shape's kind gives."""
    kind = shape[KIND]
    if kind == VALUE:
        return VALUE_SAID.format(field=field_said(shape[FIELD])) if FIELD in shape else "a telemetry value"
    if ROWS not in shape:
        if kind == SERIES:
            return "a telemetry time series"
        if kind == TABLE:
            return "a telemetry table"
        return kind
    rows = field_said(shape[ROWS])
    if kind in (COUNT, SUM, AVG, MIN, MAX):
        return AGGREGATE_SAID[kind].format(rows=rows, field=field_said(shape.get(FIELD, "")))
    if kind == SERIES:
        return _series_said(shape, rows)
    if kind == TOP:
        return TOP_SAID.format(limit=shape[LIMIT], y=_y_said(shape[Y], rows), by=field_said(shape[BY]))
    if kind == TABLE:
        return _table_said(shape)
    if kind == PAIRS:
        return _pairs_said(shape)
    if kind == GRID:
        return _grid_said(shape, rows)
    return kind


def shows_of(feed: Feed) -> str:
    """One sentence for the feed's shape (module docstring), starting with a capital and ending with a stop."""
    shape = feed.shape
    said = (_kind_said(shape) + _where_said(shape.get(WHERE) or ()) + _compare_said(shape.get(COMPARE))
            + _trend_said(shape.get(TREND)))
    return said[:1].upper() + said[1:] + "."


def describe(feed: Feed) -> Dict[str, Any]:
    """``{"asks": [...], "shows": ...}`` for a checked feed (module docstring). A new dict."""
    return {ASKS: asks_of(feed), SHOWS: shows_of(feed)}


def unchecked_describe() -> Dict[str, Any]:
    """What a feed whose definition no longer passes its check is said to ask for and show."""
    return {ASKS: [], SHOWS: UNCHECKED_SHOWS}


__all__ = [
    "NOW_SAID", "START_OF_DAY_SAID", "START_OF_MONTH_SAID", "START_OF_WEEK_SAID", "TIME_WORDS_SAID", "asks_of",
    "describe", "field_said", "shows_of", "time_word_said", "unchecked_describe", "value_said",
]
