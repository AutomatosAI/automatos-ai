"""PRD-300 (13 Dec 2026): the page's edits to a dashboard's tiles, on the server, as pure functions of a document.

On a small model the owner said "change the chart to a line chart"; Auto had to write the whole document again to
change one word, and the text it wrote was not valid JSON, so nothing reached the page. Auto's change tool
(``platform_change_dashboard``) now names the change, and these functions make it: the ports of the edits a manager
makes by hand on the page (``frontend/lib/dashboards/edit.ts``: ``setChartKind``, ``setLabel``, ``setColourEachBar``,
``removePart``; ``frontend/lib/dashboards/width-edit.ts``: ``setWidth``, ``moveTo``), giving the same document for
the same input, with the page's own sentences.

Each answers an ``Edited``: a NEW document, or the one given and the sentence that says why it stays. Nothing given
is ever changed. A document that is not a page reads as one with no parts, so every edit of it is refused with
``NOT_ON_DASHBOARD``. The full checks (``services.dashboards.draft.check_draft``) run on the result afterwards; these
keep only what the page's edits keep: a row holds two parts, a section and the dashboard one; removing the last part
that reads a feed drops the feed's definition, so it no longer runs.

``move_within`` is ``moveTo`` with the place the part already sits in: it moves a part among the parts of the
dashboard itself or of its section, at a position counted from 0 (at the end when past it); a part in a row is
refused, as the page refuses a move into a row.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.catalogue import (
    CHART_KINDS, CHILDREN_KEY, COLOUR_EACH_BAR, COLUMNS_CHILDREN_MAX, COLUMNS_CHILDREN_MIN, COMPONENT_KEY,
    FEED_COMPONENTS, FEED_KEY, FEEDS_EXTENSION, FEEDS_ROOT, FULL_WIDTH, ID_KEY, LABEL_MAX, PART_WIDTHS, ROOT_ID,
    SECTION, SECTION_CHILDREN_MAX, SECTION_CHILDREN_MIN, STACK_CHILDREN_MAX, STACK_CHILDREN_MIN, WIDTH_PROP,
    component_named,
)
from services.a2ui_pages.document import components_of, feeds_of
from services.a2ui_pages.envelope import COMPONENTS_KEY, CREATE_KEY, EXTENSIONS_KEY, METADATA_KEY

CHART, COLUMNS, LABEL_KEY, KIND_KEY = "Chart", "Columns", "label", "kind"
WIDTH_KEY = WIDTH_PROP.name

# The page's sentences (frontend/lib/dashboards/labels.ts and labels-in-place.ts), word for word.
NOT_ON_DASHBOARD = "That part is not on this dashboard."
CANNOT_MOVE_ROOT = "The dashboard itself cannot be moved."
CANNOT_REMOVE_ROOT = "The dashboard itself cannot be removed."
ROW_NEEDS_TWO = "A row holds two to four tiles, so this one stays. Remove the row instead."
NOT_A_TILE = "Only a figure, a chart, a table or a list has this setting."
NOT_A_CHART = "Only a chart has a kind."
NOT_A_CHART_COLOURS = "Only a chart has bars to colour."
LABEL_LENGTH = f"A label has 1 to {LABEL_MAX} characters."
LAST_PART = "A dashboard keeps at least one part."
SECTION_KEEPS_ONE = "A section keeps at least one part, so this one stays. Remove the section instead."
NO_WIDTH = "The dashboard itself is always as wide as the page."
NOT_A_WIDTH = "A part is a quarter, a third, a half, two-thirds or the full width of the dashboard."
NOT_A_PLACE = "A part goes on the dashboard itself or in a section."
NOT_INTO_A_ROW = "A part goes on the dashboard itself or in a section, never into a row."
NOT_A_POSITION = "A part goes at a place counted from 0."


@dataclass(frozen=True)
class Edited:
    """An edit's outcome: the new document, or the one given and the sentence that says why it stays."""

    document: Dict[str, Any] = field(repr=False)
    refused: Optional[str] = None


def _done(document: Dict[str, Any]) -> Edited:
    return Edited(document=document)


def _refuse(document: Mapping[str, Any], sentence: str) -> Edited:
    return Edited(document=dict(document), refused=sentence)


def parts_of(document: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The document's components that are objects, as new plain data, in order."""
    return [component for component in components_of(document) if isinstance(component, dict)]


def part_of(document: Mapping[str, Any], part_id: str) -> Optional[Dict[str, Any]]:
    """The part with ``part_id``, or None."""
    return next((part for part in parts_of(document) if part.get(ID_KEY) == part_id), None)


def children_of(part: Mapping[str, Any]) -> List[str]:
    """A container's children, in order; none for any other part."""
    children = part.get(CHILDREN_KEY)
    return [child for child in children if isinstance(child, str)] if isinstance(children, list) else []


def parent_of(document: Mapping[str, Any], part_id: str) -> Optional[Dict[str, Any]]:
    """The container that holds ``part_id``, or None for the root and for a part that is not on the page."""
    return next((part for part in parts_of(document) if part_id in children_of(part)), None)


def is_tile(part: Mapping[str, Any]) -> bool:
    """A Stat, a Chart, a Table, a List or a Progress: a part with a source and a label."""
    return part.get(COMPONENT_KEY) in FEED_COMPONENTS


def _create_of(document: Mapping[str, Any]) -> Dict[str, Any]:
    create = document.get(CREATE_KEY)
    return dict(create) if isinstance(create, Mapping) else {}


def _with_parts(document: Mapping[str, Any], parts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """``document`` with ``parts`` in place of its components. A new dict."""
    return {**document, CREATE_KEY: {**_create_of(document), COMPONENTS_KEY: [dict(part) for part in parts]}}


def _replaced(document: Mapping[str, Any], changed: Mapping[str, Any]) -> Dict[str, Any]:
    """``document`` with ``changed`` in place of the part of the same id."""
    parts = [changed if part.get(ID_KEY) == changed.get(ID_KEY) else part for part in parts_of(document)]
    return _with_parts(document, parts)


def _with_children(part: Mapping[str, Any], children: Sequence[str]) -> Dict[str, Any]:
    return {**part, CHILDREN_KEY: list(children)}


def _without(part: Mapping[str, Any], key: str) -> Dict[str, Any]:
    return {name: value for name, value in part.items() if name != key}


def _change_part(document: Mapping[str, Any], part_id: str, check: Callable[[Mapping[str, Any]], Optional[str]],
                 edit: Callable[[Mapping[str, Any]], Dict[str, Any]]) -> Edited:
    """Change one part: ``check`` answers the sentence that refuses it, or None; ``edit`` the changed part."""
    part = part_of(document, part_id)
    if part is None:
        return _refuse(document, NOT_ON_DASHBOARD)
    refused = check(part)
    return _done(_replaced(document, edit(part))) if refused is None else _refuse(document, refused)


def set_chart_kind(document: Mapping[str, Any], part_id: str, kind: str) -> Edited:
    """A chart's kind (``setChartKind``)."""
    return _change_part(
        document, part_id,
        lambda part: None if part.get(COMPONENT_KEY) == CHART and kind in CHART_KINDS else NOT_A_CHART,
        lambda part: {**part, KIND_KEY: kind})


def _label_refusal(part: Mapping[str, Any], label: str) -> Optional[str]:
    if not is_tile(part):
        return NOT_A_TILE
    return LABEL_LENGTH if len(label) < 1 or len(label) > LABEL_MAX else None


def set_label(document: Mapping[str, Any], part_id: str, label: str) -> Edited:
    """A tile's label: 1 to ``LABEL_MAX`` characters (``setLabel``)."""
    return _change_part(document, part_id, lambda part: _label_refusal(part, label),
                        lambda part: {**part, LABEL_KEY: label})


def set_colour_each_bar(document: Mapping[str, Any], part_id: str, on: bool) -> Edited:
    """Whether a chart colours each bar (``setColourEachBar``): on is written ``colourEachBar: true``, off by leaving
    it out. The kind is not checked: on another kind it is kept and ignored."""
    def edit(part: Mapping[str, Any]) -> Dict[str, Any]:
        rest = _without(part, COLOUR_EACH_BAR)
        return {**rest, COLOUR_EACH_BAR: True} if on else rest

    return _change_part(document, part_id,
                        lambda part: None if part.get(COMPONENT_KEY) == CHART else NOT_A_CHART_COLOURS, edit)


def takes_a_width(part: Mapping[str, Any]) -> bool:
    """Whether the catalogue gives the part's component a width: every one a dashboard holds but a Stack."""
    component = component_named(str(part.get(COMPONENT_KEY)))
    return component is not None and WIDTH_KEY in component.keys


def set_width(document: Mapping[str, Any], part_id: str, width: str) -> Edited:
    """A part's width (``setWidth``): ``full`` is written by leaving the width out, as a part without one is full."""
    if width not in PART_WIDTHS:
        return _refuse(document, NOT_A_WIDTH)

    def edit(part: Mapping[str, Any]) -> Dict[str, Any]:
        rest = _without(part, WIDTH_KEY)
        return rest if width == FULL_WIDTH else {**rest, WIDTH_KEY: width}

    return _change_part(document, part_id, lambda part: None if takes_a_width(part) else NO_WIDTH, edit)


def child_range(container: Mapping[str, Any]) -> Tuple[int, int]:
    """How many children a container holds: a row two to four, a section or a stack one to twenty."""
    if container.get(COMPONENT_KEY) == COLUMNS:
        return COLUMNS_CHILDREN_MIN, COLUMNS_CHILDREN_MAX
    if container.get(COMPONENT_KEY) == SECTION:
        return SECTION_CHILDREN_MIN, SECTION_CHILDREN_MAX
    return STACK_CHILDREN_MIN, STACK_CHILDREN_MAX


def _keeps_words(container: Mapping[str, Any]) -> str:
    """The sentence that keeps the last parts of ``container`` when one would leave it."""
    if container.get(COMPONENT_KEY) == COLUMNS:
        return ROW_NEEDS_TWO
    return SECTION_KEEPS_ONE if container.get(COMPONENT_KEY) == SECTION else LAST_PART


def _strings_in(value: Any) -> List[str]:
    """Every text in ``value``, keys and values, at any depth."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [text for key, item in value.items() for text in (*_strings_in(key), *_strings_in(item))]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings_in(item)]
    return []


def uses_feed(part: Mapping[str, Any], key: str) -> bool:
    """True when ``part`` names the feed ``key`` or binds to a path under it (``usesFeed``)."""
    if part.get(FEED_KEY) == key:
        return True
    under = f"/{FEEDS_ROOT}/{key}/"
    return any(text.startswith(under) for text in _strings_in(part))


def _with_feeds(document: Mapping[str, Any], feeds: Mapping[str, Any]) -> Dict[str, Any]:
    create = _create_of(document)
    metadata = create.get(METADATA_KEY) if isinstance(create.get(METADATA_KEY), Mapping) else {}
    extensions = metadata.get(EXTENSIONS_KEY) if isinstance(metadata.get(EXTENSIONS_KEY), Mapping) else {}
    new_metadata = {**metadata, EXTENSIONS_KEY: {**extensions, FEEDS_EXTENSION: dict(feeds)}}
    return {**document, CREATE_KEY: {**create, METADATA_KEY: new_metadata}}


def _without_unused_feeds(document: Dict[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    """``document`` without the feeds of ``keys`` that no part still reads."""
    parts = parts_of(document)
    unused = [key for key in keys if not any(uses_feed(part, key) for part in parts)]
    if not unused:
        return document
    return _with_feeds(document, {key: feed for key, feed in feeds_of(document).items() if key not in unused})


def parts_under(document: Mapping[str, Any], part_id: str) -> List[str]:
    """The ids of ``part_id`` and every part under it."""
    part = part_of(document, part_id)
    if part is None:
        return []
    return [part_id, *(below for child in children_of(part) for below in parts_under(document, child))]


def remove_part(document: Mapping[str, Any], part_id: str) -> Edited:
    """Removes a part and every part under it (``removePart``); a row keeps two parts, a section and the dashboard
    one. A feed only the removed parts read goes with them."""
    if part_id == ROOT_ID:
        return _refuse(document, CANNOT_REMOVE_ROOT)
    parent = parent_of(document, part_id)
    if parent is None:
        return _refuse(document, NOT_ON_DASHBOARD)
    children = [child for child in children_of(parent) if child != part_id]
    if len(children) < child_range(parent)[0]:
        return _refuse(document, _keeps_words(parent))
    gone = set(parts_under(document, part_id))
    kept = [_with_children(part, children) if part.get(ID_KEY) == parent.get(ID_KEY) else part
            for part in parts_of(document) if part.get(ID_KEY) not in gone]
    removed = [part for part in parts_of(document) if part.get(ID_KEY) in gone]
    keys = [key for key in feeds_of(document) if any(uses_feed(part, key) for part in removed)]
    return _done(_without_unused_feeds(_with_parts(document, kept), keys))


def _place_refusal(place: Mapping[str, Any], index: Any) -> Optional[str]:
    """The sentence that refuses moving a part within ``place`` to ``index``, or None (``moveTo``'s checks for a
    move that stays in its place)."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        return NOT_A_POSITION
    if place.get(COMPONENT_KEY) == COLUMNS:
        return NOT_INTO_A_ROW
    if place.get(ID_KEY) != ROOT_ID and place.get(COMPONENT_KEY) != SECTION:
        return NOT_A_PLACE
    return None


def move_within(document: Mapping[str, Any], part_id: str, index: int) -> Edited:
    """Moves a part to ``index`` (from 0) among the parts of the place it sits in: the dashboard itself or its
    section (module docstring). Past the end it goes last."""
    if part_id == ROOT_ID:
        return _refuse(document, CANNOT_MOVE_ROOT)
    place = parent_of(document, part_id)
    if place is None:
        return _refuse(document, NOT_ON_DASHBOARD)
    refused = _place_refusal(place, index)
    if refused is not None:
        return _refuse(document, refused)
    among = [child for child in children_of(place) if child != part_id]
    at = min(index, len(among))
    return _done(_replaced(document, _with_children(place, [*among[:at], part_id, *among[at:]])))


__all__ = [
    "CANNOT_MOVE_ROOT", "CANNOT_REMOVE_ROOT", "Edited", "KIND_KEY", "LABEL_LENGTH", "LAST_PART", "NOT_A_CHART",
    "NOT_A_CHART_COLOURS", "NOT_A_PLACE", "NOT_A_POSITION", "NOT_A_TILE", "NOT_A_WIDTH", "NOT_INTO_A_ROW",
    "NOT_ON_DASHBOARD", "NO_WIDTH", "ROW_NEEDS_TWO", "SECTION_KEEPS_ONE", "child_range", "children_of", "is_tile",
    "move_within", "parent_of", "part_of", "parts_of", "parts_under", "remove_part", "set_chart_kind",
    "set_colour_each_bar", "set_label", "set_width", "takes_a_width", "uses_feed",
]
