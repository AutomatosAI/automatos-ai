"""PRD-300 §5.2 (D2, D13, D14): core's A2UI catalogue, ``https://automatos.app/a2ui/catalogs/pages/v1/catalog.json``.

Core owns it. Each of its sixteen components is written once here, as a ``Component``: its name, what it draws,
and its properties, each with its kind (``kinds.py``: what it takes, its caps, whether it may be a binding) and the
sentence that tells a person or Auto what it is. From this one table come:

* ``catalog_document()``: the A2UI 1.0 catalog document (JSON Schema), laid out as A2UI's basic 1.0 catalog is
  (``catalog_json.py``);
* ``describe_catalogue()``: the same catalogue in plain words, for Auto and the docs;
* core's own check of a page's components (``shape.py``).

The four layout components ``automatos-page/v1`` had and the six record components keep the names and properties it
gave them (the format a module's pages had before PRD-300 Wave 2); ``Stat``, ``Chart`` and ``Table`` came with Wave
1; ``Section`` (a titled group), ``List`` (a queue to scan) and ``Progress`` (a figure against a target) came with
Wave 2b (G14). ``Columns`` takes 2 to 4 children (D14). A Button's ``action`` is A2UI's own ``Action``
(``actions.py``). The catalogue lists no functions, so nothing in a page is ever run.

Editing in place (D23, 11 Dec 2026): every component that can sit directly under the root ``Stack`` or a ``Section``
takes an optional ``width`` (``WIDTH_PROP``), one of ``PART_WIDTHS``, the columns of a dashboard's 12 it spans. Absent
means ``full``, so a page saved before it draws as it did. A dashboard is laid out by width; ``Columns`` stays valid
(older dashboards keep drawing) and is the layout of a module's page, where width is ignored.

A colour for each bar (12 Dec 2026): a ``Chart`` takes an optional ``colourEachBar`` (``COLOUR_EACH_BAR_PROP``), true
or false, never a binding. Absent means false, so a page saved before it draws as it did. It is honoured on a
``bar`` chart with one series, each bar taking the next of the theme's chart colours as the parts of a whole do, and
ignored on every other kind, so switching the kind away and back keeps it. With more than five bars it draws one
colour: a colour is never used twice, as two bars of one colour would read as the same thing.

More chart kinds (14 Dec 2026, the owner's decision): a ``Chart`` is one of the fifteen kinds of ``chart_kinds.py``,
the four it could be before first and unchanged. A point may carry a ``group`` (a heatmap's row, a stack's segment)
and a ``label`` (a scatter point's name); every other kind ignores them, so no point saved before changes meaning. A
``Stat`` takes an optional ``trend``, its recent course drawn as a small line, and a ``Progress`` an optional
``ring``, true or false, never a binding: its share drawn as a ring instead of a bar. What each kind takes (its
series, its points) is checked by ``chart_rules.py`` and, against its feeds, by the dashboards' ``chart_fit.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from services.a2ui_pages.actions import BUTTON_ACTION, EVENT_NAMES, NAME, PAGE, RECORD_NAME_FORM, RECORD_NAME_PATTERN
from services.a2ui_pages.catalog_json import document_of
from services.a2ui_pages.chart_kinds import CHART_KINDS, POINT_GROUP, POINT_LABEL, POINT_X, POINT_Y, TREND_POINTS_MAX
from services.a2ui_pages.formats import FORMAT, FORMAT_STYLES
from services.a2ui_pages.kinds import (
    Bindable, Children, Choice, Distinct, Field, Fields, Flag, ListOf, MapOf, Number, Scalar, Text, may_bind,
)
from services.marketplace_bundles.schema import MODULE_PAGE_LABEL_MAX, SCALAR_TEXT_MAX

A2UI_VERSION = "1.0"
CATALOG_ID = "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json"
CATALOG_TITLE = "Automatos pages"
CATALOG_DESCRIPTION = ("The components an Automatos page may use: a dashboard's layout and feed components, and a "
                       "module's record components. No functions.")
# The surface's extensions (A2UI reserves createSurface.metadata.extensions for a host's own data):
# FEEDS_EXTENSION holds a dashboard's feed definitions by key; PAGE_EXTENSION a module page's {"locked": bool}.
FEEDS_EXTENSION = "app_automatos_feeds"
PAGE_EXTENSION = "app_automatos_page"
LOCKED_KEY = "locked"
FEED_KEY_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
FEED_KEY_MAX = 32
FEED_KEY_FORM = "a lower-case letter, then up to 31 lower-case letters, digits or underscores"
FEEDS_MAX = 12
FEEDS_ROOT = "feeds"  # the data model: /feeds/<feed key>/...
# A component's id: as a feed's key. A2UI does not allow a hyphen in an id.
COMPONENT_ID_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
COMPONENT_ID_MAX = 32
COMPONENT_ID_FORM = "a lower-case letter, then up to 31 lower-case letters, digits or underscores (no hyphen)"
ROOT_ID = "root"
COMPONENTS_MIN, COMPONENTS_MAX = 1, 40
DOCUMENT_MAX_BYTES = 64 * 1024

# The two kinds of page.
DASHBOARD, MODULE_PAGE = "dashboard", "module"
PAGE_KINDS: Tuple[str, ...] = (DASHBOARD, MODULE_PAGE)
SECTION = "Section"
LAYOUT_COMPONENTS: Tuple[str, ...] = ("Stack", "Columns", "Heading", "Text", SECTION)
FEED_COMPONENTS: Tuple[str, ...] = ("Stat", "Chart", "Table", "List", "Progress")
RECORD_COMPONENTS: Tuple[str, ...] = ("Tiles", "RecordList", "Record", "RecordForm", "Timeline", "Button")
ON_ANY, ON_MODULE = "any", "module"

# A component's own two keys, and a container's children.
ID_KEY, COMPONENT_KEY, CHILDREN_KEY, FEED_KEY = "id", "component", "children", "feed"

# The caps of §5.2's table and of automatos-page/v1's.
STACK_CHILDREN_MIN, STACK_CHILDREN_MAX = 1, 20
COLUMNS_CHILDREN_MIN, COLUMNS_CHILDREN_MAX = 2, 4
HEADING_TEXT_MAX = 120
TEXT_MAX = 2000
LABEL_MAX = MODULE_PAGE_LABEL_MAX
SERIES_MIN, SERIES_MAX = 1, 5
POINTS_MAX = 500
POINT_X_MAX = 64
TABLE_COLUMNS_MIN, TABLE_COLUMNS_MAX = 1, 8
TABLE_ROWS_MAX = 50
TABLE_LIMIT_MIN, TABLE_LIMIT_MAX = 1, 50
CELL_TEXT_MAX = 500
SECTION_TITLE_MAX = 60
SECTION_CHILDREN_MIN, SECTION_CHILDREN_MAX = 1, 20
LIST_ITEMS_MAX = TABLE_ROWS_MAX
LIST_LIMIT_MIN, LIST_LIMIT_MAX = TABLE_LIMIT_MIN, TABLE_LIMIT_MAX
UNIT_MAX = 16
# A List's status colours (D22, decided by the owner, 11 Dec 2026): which status words are good, a warning or bad.
STATUS_TONES: Tuple[str, ...] = ("good", "warn", "bad")
TONES_MAX = 12
STATUS_WORD_MAX = 60
BAR_KIND = CHART_KINDS[0]
COLOUR_EACH_BAR = "colourEachBar"
COLOUR_EACH_BAR_MOST = 5   # the theme's chart colours: with more bars than these, one colour
TREND, RING = "trend", "ring"
GOOD_DIRECTIONS: Tuple[str, ...] = ("up", "down", "none")
# A part's width on a dashboard (D23, decided by the owner, 11 Dec 2026): how many of the grid's 12 columns it spans.
GRID_COLUMNS = 12
WIDTH_SPANS: Mapping[str, int] = MappingProxyType(
    {"quarter": 3, "third": 4, "half": 6, "two-thirds": 8, "full": 12})
PART_WIDTHS: Tuple[str, ...] = tuple(WIDTH_SPANS)
FULL_WIDTH = "full"
TILES_MIN, TILES_MAX = 1, 8
LIST_COLUMNS_MIN, LIST_COLUMNS_MAX = 1, 8
FILTERS_MAX = 6
FIELDS_MIN, FIELDS_MAX = 1, 40
WHERE_MAX = 40
SORT_ORDERS: Tuple[str, ...] = ("asc", "desc")

COMPONENT_ID = Text(COMPONENT_ID_MAX, pattern=COMPONENT_ID_PATTERN, form=COMPONENT_ID_FORM)
FEED_NAME = Text(FEED_KEY_MAX, pattern=FEED_KEY_PATTERN, form=FEED_KEY_FORM)
LABEL = Text(LABEL_MAX, label=True)
WHERE = MapOf(RECORD_NAME_PATTERN, RECORD_NAME_FORM, Scalar(SCALAR_TEXT_MAX), WHERE_MAX)


@dataclass(frozen=True)
class Prop:
    """One property of a component: its name, its kind, whether a component must have it, and what it is, in
    words."""

    name: str
    kind: Any
    required: bool
    what: str

    @property
    def binds(self) -> bool:
        """Whether the property, or a value inside it (a Chart's points), may be a binding to the page's data."""
        return may_bind(self.kind)


@dataclass(frozen=True)
class Component:
    """One entry of the catalogue: its name, its properties, what it draws, and where it may be used."""

    name: str
    props: Tuple[Prop, ...]
    draws: str
    on: str = ON_ANY

    @property
    def keys(self) -> Tuple[str, ...]:
        """Every key a component of this kind may have: its id, its name and its properties."""
        return (ID_KEY, COMPONENT_KEY) + tuple(prop.name for prop in self.props)

    def prop(self, name: str) -> Optional[Prop]:
        """Its property named ``name``, or None."""
        return next((prop for prop in self.props if prop.name == name), None)


def _children(least: int, most: int, where: str) -> Prop:
    return Prop(CHILDREN_KEY, Children(least, most, COMPONENT_ID), True,
                f"A list of the ids of {least} to {most} other components of the page, shown {where}. Never a "
                "template.")


def _text(most: int) -> Prop:
    return Prop("text", Bindable(Text(most)), True,
                f"Plain text of 1 to {most} characters, or a binding to text in the page's data.")


def _label(required: bool, what: str) -> Prop:
    return Prop("label", LABEL, required, f"Plain text of 1 to {LABEL_MAX} characters: {what}.")


FORMAT_PROP = Prop("format", FORMAT, False,
                   f"{{style, currency?, digits?, compact?}}: style is one of {', '.join(FORMAT_STYLES)}; currency is "
                   "three upper-case letters, given exactly when the style is currency; digits is 0 to 6; compact is "
                   "true or false. date and datetime take a time written in ISO 8601 and show its day, or its day and "
                   "time of day, in the reader's own time zone; a value that is not such a time is shown as written.")
WIDTH_PROP = Prop("width", Choice(PART_WIDTHS), False,
                  "How much of a dashboard's width the part takes, never a binding: one of "
                  + ", ".join(f"{name} ({span} columns)" for name, span in WIDTH_SPANS.items())
                  + f" of {GRID_COLUMNS}; {FULL_WIDTH} when left out. The root Stack and a Section place their "
                  "children in order on the grid, each taking its width, and start a new row when one is full; a "
                  "narrow screen draws every part full width. It is ignored on a child of a Columns, whose parts stay "
                  "equal, and on a module's page.")
COLOUR_EACH_BAR_PROP = Prop(COLOUR_EACH_BAR, Flag(), False,
                            f"True or false, never a binding: on a {BAR_KIND} chart with one series and at most "
                            f"{COLOUR_EACH_BAR_MOST} bars, each bar takes the next theme chart colour; with more, "
                            "one colour. False when left out; ignored on other kinds.")
FEED_PROP = Prop(FEED_KEY, FEED_NAME, False,
                 "The key of a feed the dashboard declares: the tile's frame shows its source, when it was refreshed "
                 "and a failure in words.")
# A point: x and y; group and label only where the chart's kind reads them (chart_kinds.py), ignored elsewhere.
POINT = Fields((
    Field(POINT_X, Scalar(POINT_X_MAX, booleans=False)),
    Field(POINT_Y, Number()),
    Field(POINT_GROUP, Scalar(POINT_X_MAX, booleans=False), required=False),
    Field(POINT_LABEL, Scalar(POINT_X_MAX, booleans=False), required=False),
))
SERIES = Fields((
    Field("label", LABEL),
    Field("points", Bindable(ListOf(POINT, 0, POINTS_MAX))),
))
TABLE_COLUMN = Fields((
    Field("key", NAME),
    Field("label", LABEL),
    Field("format", FORMAT, required=False),
))
ROW = MapOf(RECORD_NAME_PATTERN, RECORD_NAME_FORM, Scalar(CELL_TEXT_MAX), TABLE_COLUMNS_MAX)
# A List's item: four scalars, each as a Table's cell; only the title is required. An item takes no tone: the List's
# own tones say what a status word means (D22).
LIST_ITEM = Fields((
    Field("title", Scalar(CELL_TEXT_MAX)),
    Field("second", Scalar(CELL_TEXT_MAX), required=False),
    Field("status", Scalar(CELL_TEXT_MAX), required=False),
    Field("time", Scalar(CELL_TEXT_MAX), required=False),
))
# A List's tones (D22): each status word once, compared trimmed and without regard to case, with its tone. Never a
# binding, neither the list nor a field of an entry: a feed supplies only the status word, never what it means.
STATUS_TONE = Fields((
    Field("status", Text(STATUS_WORD_MAX, label=True)),
    Field("tone", Choice(STATUS_TONES)),
))
TONES_PROP = Prop("tones", Distinct(ListOf(STATUS_TONE, 0, TONES_MAX), "status", "status word"), False,
                  f"Up to {TONES_MAX} entries, each {{status, tone}}, never a binding: status is a status word of 1 to "
                  f"{STATUS_WORD_MAX} characters, each listed once; tone is one of {', '.join(STATUS_TONES)}. An "
                  "item whose status is that word, trimmed and in any case, is drawn in that tone.")
# A Progress's target (D21). Its own constant: the record components' "of" (OF_PROP) is a field, not a number.
TARGET_PROP = Prop("of", Bindable(Number()), True,
                   "The target the figure is measured against: a number, or a binding to one in the page's data. A "
                   "target a manager types is kept here as the number.")
# A Stat's recent course (more chart kinds, 14 Dec 2026), drawn as a small line under the figure.
TREND_PROP = Prop(TREND, Bindable(ListOf(POINT, 0, TREND_POINTS_MAX)), False,
                  f"The figure's recent course, drawn as a small line under it: up to {TREND_POINTS_MAX} {{x, y}}, "
                  "or a binding to .../data/trend of the tile's own feed, a count, sum, avg, min or max shape with a "
                  "trend.")
# A Progress drawn as a ring (more chart kinds, 14 Dec 2026), chosen per tile, as colourEachBar is.
RING_PROP = Prop(RING, Flag(), False,
                 "True or false, never a binding: true draws the share of the target as a ring, false (or left out) as "
                 "a bar.")
TILE = Fields((Field("label", LABEL), Field("type", NAME), Field("where", WHERE, required=False)))
SORT = Fields((Field("by", NAME), Field("order", Choice(SORT_ORDERS))))


def _type(what: str) -> Prop:
    return Prop("type", NAME, True, f"The name of a record type the module declares: {what}.")


def _fields(name: str, least: int, most: int, what: str) -> Prop:
    return Prop(name, ListOf(NAME, least, most), least > 0, f"{least} to {most} names of fields of the type: {what}.")


def _field(name: str, required: bool, what: str) -> Prop:
    return Prop(name, NAME, required, f"The name of a field of the type: {what}.")


def _page(name: str, what: str) -> Prop:
    return Prop(name, PAGE, False, f"The id of a page of the same module: {what}.")


WHERE_PROP = Prop("where", WHERE, False,
                  "A field of the type mapped to the value it must equal: a choice, boolean, record or text field, "
                  "each at most once.")
OF_PROP = _field("of", False, "a record field; only the records whose field is the record the address names "
                              "(?record=<id>) are shown")

LAYOUT: Tuple[Component, ...] = (
    Component("Stack", (_children(STACK_CHILDREN_MIN, STACK_CHILDREN_MAX, "top to bottom"),),
              "Its children, top to bottom."),
    Component("Columns", (_children(COLUMNS_CHILDREN_MIN, COLUMNS_CHILDREN_MAX, "side by side"), WIDTH_PROP),
              "Its children side by side, equal widths; one under another on a narrow screen. A module's page lays "
              "out with it; a dashboard gives each part a width instead."),
    Component("Heading", (_text(HEADING_TEXT_MAX), WIDTH_PROP), "A heading."),
    Component("Text", (_text(TEXT_MAX), WIDTH_PROP), "A paragraph."),
    Component(SECTION, (
        Prop("title", Text(SECTION_TITLE_MAX, label=True), True,
             f"Plain text of 1 to {SECTION_TITLE_MAX} characters, never a binding: the group's title."),
        _children(SECTION_CHILDREN_MIN, SECTION_CHILDREN_MAX, "under its title, top to bottom"),
        WIDTH_PROP,
    ), "A titled group: its title, then its children top to bottom, kept together. A Section is never inside "
       "another Section."),
)

FEED: Tuple[Component, ...] = (
    Component("Stat", (
        _label(True, "what the figure is"),
        Prop("value", Bindable(Number()), True, "The figure: a number, or a binding to one in the page's data."),
        Prop("change", Bindable(Number()), False,
             "The change against the period before: a number, or a binding to one."),
        Prop("changeLabel", LABEL, False, f"Plain text of 1 to {LABEL_MAX} characters that says what the change is "
                                          "against, such as \"on last week\"."),
        Prop("good", Choice(GOOD_DIRECTIONS), False,
             "Which way of the change is good: " + ", ".join(GOOD_DIRECTIONS) + "."),
        TREND_PROP,
        FORMAT_PROP,
        FEED_PROP,
        WIDTH_PROP,
    ), "One figure and its label, and the change against the period before."),
    Component("Chart", (
        _label(True, "what the chart shows"),
        Prop("kind", Choice(CHART_KINDS), True,
             "The kind of chart, one of: " + ", ".join(CHART_KINDS) + ". The guide's charts part says when each "
             "fits, how many series it takes and which shape feeds it."),
        Prop("series", ListOf(SERIES, SERIES_MIN, SERIES_MAX), True,
             f"{SERIES_MIN} to {SERIES_MAX} series, each {{label, points}}: points is a list of up to {POINTS_MAX} "
             "{x, y, group?, label?}, or a binding to one. group is a heatmap's row or a stack's part, label a "
             "scatter point's name; other kinds ignore both."),
        FORMAT_PROP,
        FEED_PROP,
        COLOUR_EACH_BAR_PROP,
        WIDTH_PROP,
    ), "A chart: bars, lines, areas, the parts of a whole, a funnel, a radar, a scatter or a heatmap."),
    Component("Table", (
        _label(True, "what the table lists"),
        Prop("columns", ListOf(TABLE_COLUMN, TABLE_COLUMNS_MIN, TABLE_COLUMNS_MAX), True,
             f"{TABLE_COLUMNS_MIN} to {TABLE_COLUMNS_MAX} columns, each {{key, label, format?}}: key names the value "
             "of each row the column shows."),
        Prop("rows", Bindable(ListOf(ROW, 0, TABLE_ROWS_MAX)), True,
             f"Up to {TABLE_ROWS_MAX} rows, each an object of a column's key to its value; or a binding to them."),
        Prop("limit", Number(TABLE_LIMIT_MIN, TABLE_LIMIT_MAX, integer=True), False,
             f"How many rows to show, {TABLE_LIMIT_MIN} to {TABLE_LIMIT_MAX}."),
        FEED_PROP,
        Prop("presentation", Choice(("default", "log")), False,
             "Row layout: default table or compact monospace log rows."),
        WIDTH_PROP,
    ), "Rows and columns, with how many rows there are in all."),
    Component("List", (
        _label(True, "what the list holds"),
        Prop("items", Bindable(ListOf(LIST_ITEM, 0, LIST_ITEMS_MAX)), True,
             f"Up to {LIST_ITEMS_MAX} items, each {{title, second?, status?, time?}}: each text of up to "
             f"{CELL_TEXT_MAX} characters, a number, true or false; or a binding to them."),
        Prop("limit", Number(LIST_LIMIT_MIN, LIST_LIMIT_MAX, integer=True), False,
             f"How many items to show, {LIST_LIMIT_MIN} to {LIST_LIMIT_MAX}."),
        TONES_PROP,
        FEED_PROP,
        WIDTH_PROP,
    ), "A queue to scan: each item's title, a second line, its status in words (in the tone its tones give the "
       "word) and its time at the row's end."),
    Component("Progress", (
        _label(True, "what the figure is"),
        Prop("value", Bindable(Number()), True, "The figure: a number, or a binding to one in the page's data."),
        TARGET_PROP,
        Prop("unit", Text(UNIT_MAX), False,
             f"Plain text of 1 to {UNIT_MAX} characters written after the figure and the target, such as kg."),
        RING_PROP,
        FORMAT_PROP,
        FEED_PROP,
        WIDTH_PROP,
    ), "A figure against its target, with the share of the target reached."),
)

RECORD: Tuple[Component, ...] = (
    Component("Tiles", (Prop("tiles", ListOf(TILE, TILES_MIN, TILES_MAX), True,
                             f"{TILES_MIN} to {TILES_MAX} tiles, each {{label, type, where?}}: a label of 1 to "
                             f"{LABEL_MAX} characters, a record type and, optionally, a where as a list's."),),
              "One count for each tile: how many records of the type match.", ON_MODULE),
    Component("RecordList", (
        _type("the records listed"),
        _fields("columns", LIST_COLUMNS_MIN, LIST_COLUMNS_MAX, "the columns of the table, in order"),
        _fields("filters", 0, FILTERS_MAX, "the filters a person can set; each a choice or boolean field"),
        WHERE_PROP,
        OF_PROP,
        Prop("sort", SORT, False, "{by, order}: by a text, number, date or datetime field, or created_at; order asc "
                                  "or desc."),
        _page("open", "the page a row opens, for that row's record"),
        _page("create", "the page a button opens to make a record"),
    ), "A table of the type's records with its filters and a pager.", ON_MODULE),
    Component("Record", (_type("the record shown"), _fields("fields", FIELDS_MIN, FIELDS_MAX, "the fields shown")),
              "The fields of the record the address names (?record=<id>).", ON_MODULE),
    Component("RecordForm", (
        _type("the record made or changed"),
        _fields("fields", FIELDS_MIN, FIELDS_MAX, "the fields of the form"),
        _page("then", "the page opened after saving"),
    ), "A form. It makes a record when the address names none, and changes the one it names.", ON_MODULE),
    Component("Timeline", (
        _type("the records shown"),
        _field("at", True, "a date or datetime field, when each entry happened"),
        _field("title", True, "a text field, each entry's title"),
        _field("body", False, "a text or long_text field, each entry's body"),
        OF_PROP,
    ), "The type's records as dated entries, newest first.", ON_MODULE),
    Component("Button", (
        _label(True, "what the button does"),
        Prop("action", BUTTON_ACTION, True,
             "{\"event\": {\"name\", \"context\"}}, where the name is one of " + ", ".join(EVENT_NAMES) + ": "
             "record_action with {\"action\": <an action the module declares>}, run on the record the address names "
             "after its sentence to confirm; open_page with {\"page\": <a page of the same module>}; open_room or "
             "open_ticket with {\"field\": <a field of the record the page shows>}, the room or board ticket whose id "
             "that field holds. A viewer who may not open it does not see the button."),
    ), "A button that runs an action on the record the address names, opens a page, or opens the room or board "
       "ticket a field of that record names.", ON_MODULE),
)

COMPONENTS: Tuple[Component, ...] = LAYOUT + FEED + RECORD
COMPONENT_NAMES: Tuple[str, ...] = tuple(component.name for component in COMPONENTS)
CATALOGUE: Mapping[str, Component] = MappingProxyType({component.name: component for component in COMPONENTS})
CONTAINER_NAMES: Tuple[str, ...] = tuple(component.name for component in COMPONENTS
                                         if CHILDREN_KEY in component.keys)


def either(names: Tuple[str, ...]) -> str:
    """``a``, ``a or b``, or ``a, b or c``: how a sentence offers one of ``names``."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


# The rules every page follows, beside each component's own (§5.1 to §5.3).
RULES: Tuple[str, ...] = (
    f"A page is one A2UI {A2UI_VERSION} message: {{\"version\": \"{A2UI_VERSION}\", \"createSurface\": "
    f"{{\"surfaceId\", \"catalogId\": \"{CATALOG_ID}\", \"components\", \"metadata\"?}}}}, of at most 64 KiB. "
    "Core sets surfaceId.",
    "A stored page holds layout and feed definitions, never data: no dataModel, no theme and no sendDataModel.",
    f"\"components\" is a flat list of {COMPONENTS_MIN} to {COMPONENTS_MAX} components. Each has an \"id\" "
    f"({COMPONENT_ID_FORM}; once in the page), a \"component\" (one of the names below) and only the properties its "
    "entry lists. No @catalogId, @accessibility, @metadata or @checks.",
    f"Exactly one component has the id \"{ROOT_ID}\". Every other one is a child of exactly one "
    f"{either(CONTAINER_NAMES)}: a tree, with no loop and nothing left over. Children are a list of ids, never "
    f"a template. A {SECTION} is never inside another {SECTION}, at any depth.",
    "A property that binds (text, value, change, points, rows, a List's items, a Stat's trend and a Progress's of) "
    "takes a value or "
    "exactly {\"@path\": \"<JSON Pointer>\"}. Nothing else binds, and nothing is called: the catalogue has no "
    "functions.",
    f"A dashboard uses only {', '.join(LAYOUT_COMPONENTS + FEED_COMPONENTS)}. It declares its feeds in "
    f"metadata.extensions.{FEEDS_EXTENSION}, at most {FEEDS_MAX}, each under a key ({FEED_KEY_FORM}); every binding "
    f"is under /{FEEDS_ROOT}/<a feed it declares>/, and every feed property names a feed it declares.",
    f"A dashboard is laid out by width: its root Stack and each Section place their children in order on a "
    f"{GRID_COLUMNS}-column grid, each part taking its width ({either(PART_WIDTHS)}; {FULL_WIDTH} when left out). "
    "Columns lays out a module's page; a dashboard gives each part a width instead.",
    f"A module's page may use every component, binds nothing and declares no feed; metadata.extensions."
    f"{PAGE_EXTENSION} may say {{\"{LOCKED_KEY}\": true}} or {{\"{LOCKED_KEY}\": false}}.",
    "Text is plain text. Nothing is run: no script, expression, function, HTML or address outside the page.",
)


def component_named(name: str) -> Optional[Component]:
    """The catalogue's entry named ``name``, or None when the catalogue has none."""
    return CATALOGUE.get(name)


def describe_catalogue() -> Dict[str, Any]:
    """The catalogue in plain words, for Auto's tools and the docs: ``{id, version, rules, components: [{name, on,
    properties: [{name, required, binds, what}], draws}]}``, the components in §5.2's order. ``on`` is "any" or
    "module" (a module's page only). A new dict on every call."""
    return {
        "id": CATALOG_ID,
        "version": A2UI_VERSION,
        "rules": list(RULES),
        "components": [{
            "name": entry.name,
            "on": entry.on,
            "properties": [{"name": prop.name, "required": prop.required, "binds": prop.binds, "what": prop.what}
                           for prop in entry.props],
            "draws": entry.draws,
        } for entry in COMPONENTS],
    }


def catalog_document() -> Dict[str, Any]:
    """The A2UI 1.0 catalog document (JSON Schema, ``catalogId`` ``CATALOG_ID``, protocol version 1.0, no
    functions), built from the table. A new dict on every call. Served by GET /api/dashboards/catalogue and given
    to Auto."""
    return document_of(COMPONENTS, catalog_id=CATALOG_ID, version=A2UI_VERSION, title=CATALOG_TITLE,
                       description=CATALOG_DESCRIPTION, instructions="\n".join(RULES))


__all__ = [
    "A2UI_VERSION", "BAR_KIND", "CATALOG_ID", "CATALOGUE", "CHART_KINDS", "CHILDREN_KEY", "COLOUR_EACH_BAR",
    "COLOUR_EACH_BAR_MOST", "COMPONENTS",
    "COMPONENTS_MAX", "COMPONENTS_MIN",
    "COMPONENT_ID_PATTERN", "COMPONENT_KEY", "COMPONENT_NAMES", "CONTAINER_NAMES", "Component", "DASHBOARD",
    "DOCUMENT_MAX_BYTES", "FEED_COMPONENTS", "FEED_KEY", "FEED_KEY_PATTERN", "FEEDS_EXTENSION", "FEEDS_MAX",
    "FEEDS_ROOT", "FULL_WIDTH", "GRID_COLUMNS", "ID_KEY", "LAYOUT_COMPONENTS", "LOCKED_KEY", "MODULE_PAGE", "ON_ANY",
    "ON_MODULE", "PAGE_EXTENSION", "PAGE_KINDS", "PART_WIDTHS", "POINTS_MAX", "Prop", "RECORD_COMPONENTS", "RING",
    "ROOT_ID", "RULES", "SECTION", "STATUS_TONES", "TONES_MAX", "TREND", "WIDTH_SPANS", "catalog_document",
    "component_named", "describe_catalogue", "either",
]
