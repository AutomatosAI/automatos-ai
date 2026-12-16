"""PRD-300 §5.9 (US-113): what Auto is given to compose a dashboard, beside the catalogue: the rules of feeds and
shapes in sentences, and one worked example.

``WORKED_EXAMPLE`` is a complete dashboard document: a ``Stat``, a ``Chart`` and a ``Table``, fed by one tool feed
(a shop's orders, run on a timer) and one automatos feed (core's board, read when the page is opened). The ``Stat``
and the ``Table`` read the same tool feed: a ``table`` shape gives the rows and how many there are in all. It is laid
out by width (D23, editing in place, 11 Dec 2026): the figure a third and the chart two-thirds side by side, the
paragraph and the table full; no ``Heading`` repeats the dashboard's title and no ``Columns``; the table's time
column is a ``datetime``.
``tests/test_prd300_w1_auto_dashboard_tools.py`` holds it to ``checked_page(kind=DASHBOARD)`` and
``checked_feeds``, so the example Auto learns from can never go stale. Its app and action are generic names, as
the sources list gives a connected app's: an example, never a real connection.

``feed_rules()`` reads ``config.DASHBOARD_FEED_MIN_SECONDS`` and ``reads.NAMED_READS`` when it is called, so a
changed setting, or a read added to the list, is what Auto reads. While ``config.DASHBOARD_TELEMETRY_ENABLED`` is on
it also names the fourth form of a source, a telemetry datasource's query, in one sentence whose bindings are the
charts part's (``dashboard_guide_telemetry.source_rule``, 15 Dec 2026), and says a tool or datasource feed has
``every`` (``EVERY_TOOL_OR_DATASOURCE``); with it off the rules read as before. With it on the part measured 1,868 of
the 1,900 tokens one answer keeps: add nothing more to it. Every word list in it comes from the code that
applies it. It tells Auto that time words are UTC with a week from Monday (G12), and which of core's reads show
their figures only to a workspace owner or admin, to say so when a draft holds one (G13).

``layout_rules()`` say how to lay a dashboard out (D23, D26): by width, with ``Columns`` only on a module's page; never
the dashboard's title as a ``Heading``; a ``date`` or ``datetime`` format on a column of times.

``choice_rules()`` are the rules of choice for the three components of Wave 2b (G14), one sentence each: a ``List``
or a ``Table``, a ``Progress`` only with a target the person or a feed gives, a ``Section`` in place of a ``Heading``
above a group; and which of a ``List``'s status words to give a tone (D22, the owner's decision of 11 Dec 2026). What
each component takes is the catalogue's own words, from its table.

When a tile cannot be made, the rules say to draft the tiles that work and say which was left out and why, never to
stop and ask, and that an app's actions are known only from the sources list (14 Dec 2026, ``DRAFT_WHAT_WORKS``,
``ACTIONS_FROM_THE_LIST``, said in the draft tool's description too).

The rules also say when no document is written (13 Dec 2026, ``CHANGE_RULE``): a change to tiles already on a
dashboard goes through ``platform_change_dashboard``; a whole document is written only to add a tile or make a new
dashboard. One figure, chart or table asked for in the chat is one tile under the reply (``TILE_RULE``, the owner's
decision of 13 Dec 2026): ``platform_show_dashboard_tile`` with the feed, and no document.
"""
from __future__ import annotations

import copy
from types import MappingProxyType
from typing import Any, Dict, List, Mapping

from config import config
from modules.tools.discovery import dashboard_guide_telemetry as telemetry
from modules.tools.discovery.actions_dashboards import ACTIONS_FROM_THE_LIST, DRAFT_WHAT_WORKS
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION, FEEDS_MAX, FEEDS_ROOT
from services.dashboards.feeds import reads
from services.dashboards.feeds.definition import EVERY_DEFAULT_SECONDS, EVERY_MAX_SECONDS
from services.dashboards.feeds.read_rule import CHANGE_VERBS, MARK_READ_WORDS, READ_FORMS, READ_WORDS
from services.dashboards.shapes.buckets import BUCKETS
from services.dashboards.shapes.check import SHAPE_KINDS
from services.dashboards.shapes.check_parts import AGGREGATES, LIMIT_MAX, LIMIT_MIN
from services.dashboards.shapes.check_where import WHERE_MAX
from services.dashboards.shapes.times import TIME_FORMATS, TIME_WORDS

# When no document is written (13 Dec 2026): the change tool makes a change to tiles already there.
CHANGE_RULE = ("To change tiles already on a dashboard (a chart's kind, a width, a label, colours, a place, a removal), "
               "call platform_change_dashboard with the tile and the change, never a document. Write a whole document "
               "only to add a tile or make a new dashboard.")
# One tile in the chat (13 Dec 2026): the server lays it out from the feed; kept short, as the rules part must fit.
TILE_RULE = ("To answer in the chat with one figure, chart or table, call platform_show_dashboard_tile with a label and "
             "the feed, never a document: it tries the feed itself and draws a series as a chart.")
# Which feeds have every: a telemetry datasource's too, said only while live telemetry is on (15 Dec 2026).
EVERY_TOOL_ONLY = "Only a tool feed has every."
EVERY_TOOL_OR_DATASOURCE = "Only a tool or datasource feed has every."
EXAMPLE_APP = "SHOP"
EXAMPLE_ACTION = "SHOP_LIST_ORDERS"
TIME_WORDS_RULE = ("It is worked out at each run, in UTC, and a week starts on Monday at 00:00 UTC, so a label says "
                   "\"since Monday\" or \"this week\" and never promises the reader's own time zone.")
MANAGERS_ONLY_RULE = ("Some of core's reads show their figures only to a workspace owner or admin: {reads}. Anyone "
                      "else who opens the dashboard is told the figure is not theirs to see. When a draft you hand "
                      "over holds a tile on one of them, say so in one sentence of your closing words, and still "
                      "draft the tile: the manager decides.")

LIST_RULE = ("Use a List when the person asks for a queue or a list to scan, where each row has one thing to read, a "
             "status in words and a time; use a Table when they compare several values across rows.")
PROGRESS_RULE = ("Use a Progress only when the person names a target or a feed gives one, and never with a target "
                 "you made up.")
SECTION_RULE = ("When a dashboard has two or more groups, keep each group's title and its tiles together in a "
                "Section, in place of a Heading above them.")
WIDTH_RULE = ("Lay a dashboard out by width: list its parts in reading order under the root Stack or a Section and "
              "give each a width, quarter, third, half, two-thirds or full (full when left out), so four figures side "
              "by side are a quarter each and a figure beside a chart is a third and two-thirds. Use Columns only on "
              "a module's page, never on a dashboard.")
TITLE_RULE = ("Never repeat the dashboard's title as a Heading: the page draws the title above the dashboard, so start "
              "with the tiles or with a Section.")
DATES_RULE = ("Give a Table column that holds a time a format, {\"style\": \"date\"} for the day or {\"style\": "
              "\"datetime\"} for the day and the time of day, so the person reads it in their own time zone and "
              "never as ISO text.")
TONES_RULE = ("Give a List's tones only for a status word whose meaning for the person is plain (done or paid is "
              "good; overdue or failed is bad; waiting too long is warn), leave a word out when it is neutral or when "
              "you are unsure, and never mark every word.")

_ORDERS_FEED: Mapping[str, Any] = MappingProxyType({
    "source": {"kind": "tool", "app": EXAMPLE_APP, "action": EXAMPLE_ACTION,
               "params": {"created_at_min": {"time": "start_of_week"}}},
    "every": EVERY_DEFAULT_SECONDS,
    "shape": {"kind": "table", "rows": "/orders",
              "columns": [{"key": "number", "field": "/number"}, {"key": "total", "field": "/total_price"},
                          {"key": "placed", "field": "/created_at"}],
              "sort": {"by": "placed", "order": "desc"}, "limit": 10},
})
_TASKS_FEED: Mapping[str, Any] = MappingProxyType({
    "source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
    "shape": {"kind": "series", "rows": "/columns", "x": {"field": "/status"}, "y": {"agg": "sum", "field": "/count"}},
})
_COMPONENTS = (
    {"id": "root", "component": "Stack", "children": ["intro", "orders_count", "tasks_chart", "latest"]},
    {"id": "intro", "component": "Text",
     "text": "Orders come from the shop's connected app every hour. Tasks are read from the board when the page "
             "is opened."},
    {"id": "orders_count", "component": "Stat", "label": "Orders since Monday",
     "value": {"@path": "/feeds/orders/data/total"}, "format": {"style": "number", "digits": 0}, "feed": "orders",
     "width": "third"},
    {"id": "tasks_chart", "component": "Chart", "label": "Tasks by status", "kind": "bar",
     "series": [{"label": "Tasks", "points": {"@path": "/feeds/tasks/data/points"}}], "feed": "tasks",
     "width": "two-thirds"},
    {"id": "latest", "component": "Table", "label": "Latest orders",
     "columns": [{"key": "number", "label": "Order"},
                 {"key": "total", "label": "Total", "format": {"style": "currency", "currency": "EUR", "digits": 2}},
                 {"key": "placed", "label": "Placed", "format": {"style": "datetime"}}],
     "rows": {"@path": "/feeds/orders/data/rows"}, "limit": 10, "feed": "orders"},
)


def worked_example() -> Dict[str, Any]:
    """The worked example (module docstring): one A2UI createSurface message with its feeds. A new dict on every
    call, so nothing a caller does to it changes the next one."""
    return {"version": A2UI_VERSION, "createSurface": {
        "catalogId": CATALOG_ID,
        "components": copy.deepcopy(list(_COMPONENTS)),
        "metadata": {"extensions": {FEEDS_EXTENSION: {"orders": copy.deepcopy(dict(_ORDERS_FEED)),
                                                      "tasks": copy.deepcopy(dict(_TASKS_FEED))}}},
    }}


def _words(values: Any) -> str:
    """The values of a word list, in order for a set, as one comma-separated text."""
    return ", ".join(sorted(values) if isinstance(values, (set, frozenset)) else values)


def _joined(names: List[str]) -> str:
    """``a``, ``a and b``, or ``a, b and c``."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def managers_only_rule() -> str:
    """The sentences on the reads only a workspace owner or admin may use, their names read from
    ``reads.NAMED_READS`` when called, never typed here."""
    names = [read.name for read in reads.NAMED_READS.values() if read.managers_only]
    return MANAGERS_ONLY_RULE.format(reads=_joined(names))


def _source_rules() -> List[str]:
    """The sentences on feeds and their sources."""
    return [
        f"Feeds fill the tiles. A dashboard declares its feeds in metadata.extensions.{FEEDS_EXTENSION}: at most "
        f"{FEEDS_MAX}, each {{source, shape, every?}} under a key (a lower-case letter, then up to 31 lower-case "
        "letters, digits or underscores).",
        "A source is one of three kinds. {\"kind\": \"automatos\", \"read\", \"params\"?}: one of core's named reads, "
        "its params text values from the read's own list. {\"kind\": \"module\", \"module\", \"type\", \"where\"?}: "
        "the records of a module's record type. {\"kind\": \"tool\", \"app\", \"action\", \"params\"?}: a read "
        "action of a connected app. Name only what platform_list_dashboard_sources lists. " + ACTIONS_FROM_THE_LIST,
        *([telemetry.source_rule()] if telemetry.telemetry_on() else []),
        "Core's reads and a module's records are read when the page is opened, as the person who opens it. A tool "
        f"feed runs on a timer: every is its interval in seconds, {int(config.DASHBOARD_FEED_MIN_SECONDS)} to "
        f"{EVERY_MAX_SECONDS}, {EVERY_DEFAULT_SECONDS} when left out. "
        + (EVERY_TOOL_OR_DATASOURCE if telemetry.telemetry_on() else EVERY_TOOL_ONLY),
        "A tool feed's action only reads: after its app's name, its name begins with a read word "
        f"({_words(READ_WORDS | READ_FORMS)}), or the app marks it read-only and its name ends with one or "
        f"{_words(MARK_READ_WORDS)} (a report may be run); it never holds a word that changes, sends or does something "
        f"({_words(CHANGE_VERBS)} and more), and the app never marks it as one that creates, changes or deletes. Its "
        "params are those the sources list gives as the action's input.",
        f"A parameter may be a time word: {{\"time\": one of {_words(TIME_WORDS)}, \"offset_days\"?: a whole "
        f"number, \"as\"?: one of {_words(TIME_FORMATS)}}}. {TIME_WORDS_RULE}",
        managers_only_rule(),
    ]


def _shape_rules() -> List[str]:
    """The sentences on shapes and on binding a tile to a feed's data."""
    return [
        f"A shape turns the answer into the small data a tile binds to. Its kind is one of {_words(SHAPE_KINDS)} "
        "(pairs, grid and a trend: the charts part). "
        "rows is a JSON Pointer to a list in the answer; field, by and x.field are JSON Pointers inside one row. For an "
        "app's action copy them from its output in the sources list: output.rows gives each list and the fields of its "
        "row, output.fields what a value shape reads.",
        "value {field} gives {value}. count {rows, where?, compare?} gives {value}. sum, avg, min and max {rows, "
        "field, where?, compare?} give {value}. With compare {field, bucket}, they give {value, previous, change}: "
        "this bucket against the one before.",
        f"series {{rows, x: {{field, bucket?}}, y: {{agg, field?}}, where?}} gives {{points: [{{x, y}}]}}. top "
        f"{{rows, by, y: {{agg, field?}}, limit, where?}} gives {{rows: [{{key, value}}]}}, largest first. table "
        f"{{rows, columns: [{{key, field}}], sort?: {{by: a column's key, order: asc or desc}}, limit, where?}} "
        f"gives {{rows, total}}. A bucket is one of {_words(BUCKETS)}; an agg one of {_words(AGGREGATES)} (every agg "
        f"but count needs a field); a limit is {LIMIT_MIN} to {LIMIT_MAX}.",
        f"where is a list of at most {WHERE_MAX} tests, each {{field, and one of: is a value, after a time word, "
        "before a time word}}.",
        f"A tile binds to its feed's shaped data under /{FEEDS_ROOT}/<key>/data/: a Stat's value to .../data/value "
        "(or .../data/total of a table), its change to .../data/change, a Chart series' points to .../data/points, "
        "a Table's rows to .../data/rows. A List's items bind to .../data/rows of a table shape whose columns are "
        "keyed title, second, status and time, and its tones are never bound: they are written on the List as "
        "tones: [{status, tone}], tone good, warn or bad, and an item takes the tone of its status word; a "
        "Progress's value to .../data/value, and its of to a number or to another feed's .../data/value. Set the "
        "tile's feed to the same key.",
        "Try each feed with platform_try_dashboard_feed before saving: it answers the outline of what came back and "
        "of the shaped data, never a value. Change the shape until the shaped data has what the tile binds to.",
        "When the feeds fit, hand the whole document to the person with platform_draft_dashboard: their screen "
        "draws it with real figures and saves nothing. Save with platform_save_dashboard only when the person says "
        "to save it, or where their screen cannot show a draft (a call or a channel).",
        DRAFT_WHAT_WORKS,
        CHANGE_RULE,
        TILE_RULE,
        "An outline shows only the keys core knows from outside the answer (a tool feed: the fields its action's "
        "output lists; a module: the type's fields); other keys are only counted. When an output lists no field, "
        "never guess a field's name: choose an action whose output lists its fields. A field that does not exist "
        "fails the feed with the closest names; a trial's note names a field nothing was read from.",
    ]


def layout_rules() -> List[str]:
    """How to lay a dashboard out (module docstring). A new list on every call."""
    return [WIDTH_RULE, TITLE_RULE, DATES_RULE]


def choice_rules() -> List[str]:
    """The rules of choice for a List, a Progress and a Section, and for a List's tones (module docstring). A new
    list on every call."""
    return [LIST_RULE, PROGRESS_RULE, SECTION_RULE, TONES_RULE]


def feed_rules() -> List[str]:
    """The rules of feeds and shapes, then of layout, then of choice, in sentences, for Auto (module docstring). A new
    list on every call."""
    return _source_rules() + _shape_rules() + layout_rules() + choice_rules()


__all__ = [
    "CHANGE_RULE", "DATES_RULE", "EVERY_TOOL_ONLY", "EVERY_TOOL_OR_DATASOURCE", "TILE_RULE", "EXAMPLE_ACTION", "EXAMPLE_APP", "LIST_RULE", "MANAGERS_ONLY_RULE", "PROGRESS_RULE", "SECTION_RULE",
    "TIME_WORDS_RULE", "TITLE_RULE", "TONES_RULE", "WIDTH_RULE", "choice_rules", "feed_rules", "layout_rules",
    "managers_only_rule", "worked_example",
]
