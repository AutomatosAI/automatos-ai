"""PRD-288 §11.4 (D33) — the catalogue a described page may use, ``automatos-catalogue/v1``.

Core owns it. Each of its ten components is written once here, as a ``Component``: its name, what it draws, and its
properties, each with the spec the bundle format's check walks (``marketplace_bundles.schema``'s builders,
``marketplace_bundles.validate.check_value``) and the sentence that tells a person or Auto what it takes. So the
check and the words (``describe_catalogue``) come from one table and cannot drift apart.

A component's spec names every key it allows, and the check refuses any other key at any depth: that is how a page
stays without script. There is no expression, no function, no address outside the module and no HTML; a text is
plain text, kept as the characters it was given and never read as markup.

This module checks a document's shape only. Its tree and its meaning against the module (the types, fields,
actions and pages it names) are ``document.py``'s.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from services.marketplace_bundles.schema import (
    MODULE_PAGE_LABEL_MAX, Spec, choice, either, flag, listing, named, obj, scalars, tagged, text,
)

PAGE_FORMAT = "automatos-page/v1"
CATALOGUE_ID = "automatos-catalogue/v1"

# A document's keys and a component's two own keys.
FORMAT_KEY, LOCKED_KEY, COMPONENTS_KEY = "format", "locked", "components"
ID_KEY, COMPONENT_KEY = "id", "component"
DOCUMENT_KEYS: Tuple[str, ...] = (FORMAT_KEY, LOCKED_KEY, COMPONENTS_KEY)
CHILDREN_KEY = "children"

# The one component every document has, at the top of its tree.
ROOT_ID = "root"
# A component's id, and a page's id (§10.4): a lower-case letter, then up to 31 lower-case letters, digits or hyphens.
COMPONENT_ID_MAX = 32
COMPONENT_ID_PATTERN = r"^[a-z][a-z0-9-]{0,31}$"
PAGE_ID_PATTERN = COMPONENT_ID_PATTERN
# A record type's, a field's and an action's name (§11.1): a lower-case letter, then up to 31 lower-case letters,
# digits or underscores.
RECORD_NAME_MAX = 32
RECORD_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"

# The caps of §11.4's table.
COMPONENTS_MIN, COMPONENTS_MAX = 1, 40
STACK_CHILDREN_MIN, STACK_CHILDREN_MAX = 1, 20
COLUMNS_CHILDREN_MIN, COLUMNS_CHILDREN_MAX = 2, 3
HEADING_TEXT_MAX = 120
TEXT_MAX = 2000
TILES_MIN, TILES_MAX = 1, 8
LIST_COLUMNS_MIN, LIST_COLUMNS_MAX = 1, 8
FILTERS_MAX = 6
FIELDS_MIN, FIELDS_MAX = 1, 40
# A ``where`` names each field of its type at most once, and a type has at most 40 fields (§11.1).
WHERE_MAX = 40
# A tile's and a button's label, as a page's label (§10.4).
LABEL_MAX = MODULE_PAGE_LABEL_MAX
SORT_ORDERS: Tuple[str, ...] = ("asc", "desc")

NAME = text(RECORD_NAME_MAX, min_len=1, pattern=RECORD_NAME_PATTERN)
PAGE = text(COMPONENT_ID_MAX, min_len=1, pattern=PAGE_ID_PATTERN)
COMPONENT_ID = text(COMPONENT_ID_MAX, min_len=1, pattern=COMPONENT_ID_PATTERN)
LABEL = text(LABEL_MAX, min_len=1)
WHERE = named(RECORD_NAME_PATTERN, scalars(lists=False), WHERE_MAX)
SORT = obj({"by": NAME, "order": choice(SORT_ORDERS)})
# PRD-290 §5.6: what a Button's ``open`` may name besides a page: the room, or the board ticket, whose id a field of
# the record the page shows holds. Exactly one of the two (``shape.py``); the field is the type's (``meaning.py``).
OPEN_KEY, FIELD_KEY = "open", "field"
OPEN_ROOM, OPEN_TICKET = "room", "ticket"
OPEN_TARGETS: Tuple[str, ...] = (OPEN_ROOM, OPEN_TICKET)
OPEN_TARGET = obj({target: obj({FIELD_KEY: NAME}) for target in OPEN_TARGETS}, optional=OPEN_TARGETS)
# The components that show the record the address names (?record=<id>): the record a Button's target is read from.
RECORD_VIEWS: Tuple[str, ...] = ("Record", "RecordForm")


@dataclass(frozen=True)
class Prop:
    """One property of a component: its name, its spec, whether a component must have it, and what it is, in words."""

    name: str
    spec: Spec
    required: bool
    what: str


@dataclass(frozen=True)
class Component:
    """One entry of the catalogue: its name, its properties and what it draws."""

    name: str
    props: Tuple[Prop, ...]
    draws: str

    @property
    def keys(self) -> Tuple[str, ...]:
        """Every key a component of this kind may have: its id, its name and its properties."""
        return (ID_KEY, COMPONENT_KEY) + tuple(prop.name for prop in self.props)

    def spec(self) -> Spec:
        """The object spec a component of this kind follows: only its keys; its optional properties may be left
        out."""
        fields = {ID_KEY: COMPONENT_ID, COMPONENT_KEY: choice((self.name,))}
        fields.update({prop.name: prop.spec for prop in self.props})
        return obj(fields, optional=tuple(prop.name for prop in self.props if not prop.required))


def _children(least: int, most: int, where: str) -> Prop:
    return Prop(CHILDREN_KEY, listing(COMPONENT_ID, most, min_items=least), True,
                f"The ids of {least} to {most} other components of the page, shown {where}.")


def _type(what: str) -> Prop:
    return Prop("type", NAME, True, f"The name of a record type the module declares: {what}.")


def _fields(name: str, least: int, most: int, what: str) -> Prop:
    return Prop(name, listing(NAME, most, min_items=least), least > 0,
                f"{least} to {most} names of fields of the type: {what}.")


def _field(name: str, required: bool, what: str) -> Prop:
    return Prop(name, NAME, required, f"The name of a field of the type: {what}.")


def _page(name: str, what: str) -> Prop:
    return Prop(name, PAGE, False, f"The id of a page of the same module: {what}.")


WHERE_PROP = Prop("where", WHERE, False,
                  "A field of the type mapped to the value it must equal: a choice, boolean, record or text field, "
                  "each at most once.")
OF_PROP = _field("of", False, "a record field; only the records whose field is the record the address names "
                              "(?record=<id>) are shown")
TILE = obj({"label": LABEL, "type": NAME, "where": WHERE}, optional=("where",))

COMPONENTS: Tuple[Component, ...] = (
    Component("Stack", (_children(STACK_CHILDREN_MIN, STACK_CHILDREN_MAX, "top to bottom"),),
              "Its children, top to bottom."),
    Component("Columns", (_children(COLUMNS_CHILDREN_MIN, COLUMNS_CHILDREN_MAX, "side by side"),),
              "Its children side by side; one under another on a narrow screen."),
    Component("Heading", (Prop("text", text(HEADING_TEXT_MAX, min_len=1), True,
                               f"Plain text of 1 to {HEADING_TEXT_MAX} characters."),),
              "A heading."),
    Component("Text", (Prop("text", text(TEXT_MAX, min_len=1), True, f"Plain text of 1 to {TEXT_MAX} characters."),),
              "A paragraph."),
    Component("Tiles", (Prop("tiles", listing(TILE, TILES_MAX, min_items=TILES_MIN), True,
                             f"{TILES_MIN} to {TILES_MAX} tiles, each {{label, type, where?}}: a label of 1 to "
                             f"{LABEL_MAX} characters, a record type and, optionally, a where as a list's."),),
              "One count for each tile: how many records of the type match."),
    Component("RecordList", (
        _type("the records listed"),
        _fields("columns", LIST_COLUMNS_MIN, LIST_COLUMNS_MAX, "the columns of the table, in order"),
        _fields("filters", 0, FILTERS_MAX, "the filters a person can set; each a choice or boolean field"),
        WHERE_PROP,
        OF_PROP,
        Prop("sort", SORT, False, "{by, order}: by a text, number, date or datetime field, or created_at; "
                                  "order asc or desc."),
        _page("open", "the page a row opens, for that row's record"),
        _page("create", "the page a button opens to make a record"),
    ), "A table of the type's records with its filters and a pager."),
    Component("Record", (_type("the record shown"), _fields("fields", FIELDS_MIN, FIELDS_MAX, "the fields shown")),
              "The fields of the record the address names (?record=<id>)."),
    Component("RecordForm", (
        _type("the record made or changed"),
        _fields("fields", FIELDS_MIN, FIELDS_MAX, "the fields of the form"),
        _page("then", "the page opened after saving"),
    ), "A form. It makes a record when the address names none, and changes the one it names."),
    Component("Timeline", (
        _type("the records shown"),
        _field("at", True, "a date or datetime field, when each entry happened"),
        _field("title", True, "a text field, each entry's title"),
        _field("body", False, "a text or long_text field, each entry's body"),
        OF_PROP,
    ), "The type's records as dated entries, newest first."),
    Component("Button", (
        Prop("label", LABEL, True, f"Plain text of 1 to {LABEL_MAX} characters."),
        Prop("action", NAME, False, "The name of an action the module declares, run on the record the address "
                                    "names after its sentence to confirm. Give either action or open."),
        Prop(OPEN_KEY, either(PAGE, OPEN_TARGET), False,
             "The id of a page of the same module the button opens; or {\"room\": {\"field\": <name>}} or "
             "{\"ticket\": {\"field\": <name>}}: the room or the board ticket whose id that field of the record the "
             "page shows (a Record or RecordForm) holds. A viewer who may not open it does not see the button. Give "
             "either action or open."),
    ), "A button that runs an action on the record the address names, opens a page, or opens the room or board "
       "ticket a field of that record names."),
)

COMPONENT_NAMES: Tuple[str, ...] = tuple(component.name for component in COMPONENTS)
CATALOGUE: Mapping[str, Component] = MappingProxyType({component.name: component for component in COMPONENTS})
CONTAINER_NAMES: Tuple[str, ...] = tuple(component.name for component in COMPONENTS
                                         if CHILDREN_KEY in component.keys)

DOCUMENT_SPEC: Spec = obj({
    FORMAT_KEY: choice((PAGE_FORMAT,)),
    LOCKED_KEY: flag(),
    COMPONENTS_KEY: listing(tagged(COMPONENT_KEY, {component.name: component.spec() for component in COMPONENTS}),
                            COMPONENTS_MAX, min_items=COMPONENTS_MIN),
}, optional=(LOCKED_KEY,))

# The rules every document follows, beside each component's own (§11.4, §11.6).
RULES: Tuple[str, ...] = (
    f"A page is one JSON object: \"format\" is \"{PAGE_FORMAT}\", \"components\" is a flat list of "
    f"{COMPONENTS_MIN} to {COMPONENTS_MAX} components, and \"locked\" (true or false) may be given. Nothing else.",
    "Each component has an \"id\" (a lower-case letter, then up to 31 lower-case letters, digits or hyphens; once in "
    "the page), a \"component\" (one of the names below) and only the properties its entry lists.",
    f"Exactly one component has the id \"{ROOT_ID}\". Every other one is a child of exactly one "
    f"{' or '.join(CONTAINER_NAMES)}: a tree, with no loop and nothing left over.",
    "Every type, field, action and page a component names is one the module has.",
    "A page may show a sensitive field, but a filter, a where, a sort, an of and a timeline's at never name one: "
    "the records are never chosen or ordered by a value some viewers may not see.",
    "Text is plain text. Nothing is run: no script, expression, function, HTML or address outside the module.",
    "A page that shows a record type marked evidence is locked unless it says \"locked\": false; a locked page "
    "keeps the module's own version.",
)


def component_named(name: str) -> Optional[Component]:
    """The catalogue's entry named ``name``, or None when the catalogue has none."""
    return CATALOGUE.get(name)


def describe_catalogue() -> Dict[str, Any]:
    """The catalogue in plain words, for Auto's read tool and the docs: ``{id, format, rules, components: [{name,
    properties: [{name, required, what}], draws}]}``, the components in §11.4's order. A new dict on every call."""
    return {
        "id": CATALOGUE_ID,
        "format": PAGE_FORMAT,
        "rules": list(RULES),
        "components": [{
            "name": entry.name,
            "properties": [{"name": prop.name, "required": prop.required, "what": prop.what} for prop in entry.props],
            "draws": entry.draws,
        } for entry in COMPONENTS],
    }


__all__ = [
    "CATALOGUE", "CATALOGUE_ID", "CHILDREN_KEY", "COMPONENTS", "COMPONENTS_KEY", "COMPONENTS_MAX", "COMPONENTS_MIN",
    "COMPONENT_ID_PATTERN", "COMPONENT_KEY", "COMPONENT_NAMES", "CONTAINER_NAMES", "Component", "DOCUMENT_KEYS",
    "DOCUMENT_SPEC", "FIELD_KEY", "FORMAT_KEY", "ID_KEY", "LOCKED_KEY", "OPEN_KEY", "OPEN_ROOM", "OPEN_TARGETS",
    "OPEN_TICKET", "PAGE_FORMAT", "Prop", "RECORD_VIEWS", "ROOT_ID", "RULES", "component_named",
    "describe_catalogue",
]
