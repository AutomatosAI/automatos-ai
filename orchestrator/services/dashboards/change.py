"""PRD-300 (13 Dec 2026): a short change to one tile of a dashboard, read from flat parameters and made on the server.

Auto's ``platform_change_dashboard`` names a tile and what to change; nothing it sends is an object or a list, so a
small model never writes JSON for it. This module reads those parameters (``change_of``), finds the tile
(``find_tile``) and makes the change with the page's own edits (``services.dashboards.edits``), answering the new
document and what changed, in words (``apply_change``). Every refusal is a ``PageProblem`` (422) with one sentence
that says what to send instead, and nothing is changed.

* **The tile** is named by its component id as the document gives it, or by its label (trimmed, compared without
  case). An id wins over a label. No match, or a label two tiles share, is refused naming the tiles there are, id
  and label, so the next call can name one.
* **The changes**, at least one: ``kind`` (a chart's kind, where the chart's feed fits it: ``chart_edits.py``),
  ``width``, ``label``, ``colour_each_bar`` (true writes ``colourEachBar: true``, false removes it, as the page
  does), ``ring`` (a Progress drawn as a ring or a bar), ``trend`` (a Stat's trend line shown or hidden, where its
  own feed's shape has a trend), ``move_to`` (its place among the parts it sits
  with, counted from 1), or ``remove`` (true), which is the only change of its call. Several are made in that
  order, each on the result of the one before; one that does not apply to the tile refuses the whole call.
  A true or false may come as the text ``"true"`` or ``"false"``, and a place as the text of a whole number.

Pure: nothing is read from or written to a database here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from services.a2ui_pages.catalogue import CHART_KINDS, COMPONENT_KEY, ID_KEY, ROOT_ID, SECTION, either
from services.a2ui_pages.document import feeds_of
from services.dashboards.chart_edits import set_chart_kind, set_progress_ring, set_stat_trend
from services.dashboards.edits import (
    KIND_KEY, Edited, children_of, move_within, parent_of, part_of, parts_of, remove_part, set_colour_each_bar,
    set_label, set_width,
)
from services.module_host.errors import shown
from services.module_host.module_pages import UNFIT, PageProblem

TILE, KIND, WIDTH, LABEL, COLOUR_EACH_BAR, RING, TREND, REMOVE, MOVE_TO = (
    "tile", "kind", "width", "label", "colour_each_bar", "ring", "trend", "remove", "move_to")
CHANGES: Tuple[str, ...] = (KIND, WIDTH, LABEL, COLOUR_EACH_BAR, RING, TREND, REMOVE, MOVE_TO)
TRUE_WORDS, FALSE_WORDS = ("true", "yes"), ("false", "no")
LABEL_KEY, TITLE_KEY = "label", "title"
FIRST_PLACE = 1

NO_TILE_NAMED = "Name the tile to change in tile: its id as the dashboard's document gives it, or its label."
NO_CHANGE = "Say what to change: one or more of " + ", ".join(CHANGES) + "."
REMOVE_ALONE = "A removal is the only change of its call: remove the tile in one call, or change it, not both."
NOT_TRUE_OR_FALSE = "{name} is true or false."
NOT_TEXT = "{name} is text."
NOT_A_KIND = "A chart's kind is one of " + either(CHART_KINDS) + "."
NOT_A_PLACE_NUMBER = ("move_to is a whole number from 1: the tile's place among the parts it sits with, on the "
                      "dashboard itself or in its section.")
NO_SUCH_TILE = "The dashboard has no tile {named}. Its tiles are: {tiles}. Name one by its id or its label."
NO_TILES = "The dashboard has no tile {named}, and no labelled tiles: name a part by its id."
TWO_TILES = "More than one tile is labelled {named}: {tiles}. Name the one you mean by its id."
NOT_FOR_THIS_TILE = "{tile} is a {component}, so nothing was changed: {sentence}"
RING_SAID, BAR_SAID = "it is now drawn as a ring", "it is now drawn as a bar"
TREND_SHOWN, TREND_HIDDEN = "its trend line is now shown", "its trend line is now hidden"
ON_THE_DASHBOARD = "the dashboard"
IN_THE_SECTION = "the section {title}"


@dataclass(frozen=True)
class Change:
    """The changes one call asks for; None (or False for ``remove``) where it asks for none."""

    kind: Optional[str] = None
    width: Optional[str] = None
    label: Optional[str] = None
    colour_each_bar: Optional[bool] = None
    ring: Optional[bool] = None
    trend: Optional[bool] = None
    remove: bool = False
    move_to: Optional[int] = None


@dataclass(frozen=True)
class Applied:
    """The changed document, the tile as named in words, and what changed, one phrase a change."""

    document: Dict[str, Any] = field(repr=False)
    tile: str
    said: Tuple[str, ...]


def _refused(sentence: str) -> PageProblem:
    return PageProblem(UNFIT, sentence)


def _flag(params: Mapping[str, Any], name: str) -> Optional[bool]:
    """A true or false parameter: a bool, or its text; None when it is not given."""
    value = params.get(name)
    if value is None or isinstance(value, bool):
        return value
    said = value.strip().lower() if isinstance(value, str) else None
    if said in TRUE_WORDS or said in FALSE_WORDS:
        return said in TRUE_WORDS
    raise _refused(NOT_TRUE_OR_FALSE.format(name=name))


def _text(params: Mapping[str, Any], name: str) -> Optional[str]:
    """A text parameter, trimmed; None when it is not given or blank."""
    value = params.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _refused(NOT_TEXT.format(name=name))
    return value.strip() or None


def _place(params: Mapping[str, Any]) -> Optional[int]:
    """``move_to``: a whole number from 1, or its text; None when it is not given."""
    value = params.get(MOVE_TO)
    if value is None:
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, float) and value.is_integer():   # JSON's 2.0, as a small model may send it
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < FIRST_PLACE:
        raise _refused(NOT_A_PLACE_NUMBER)
    return value


def change_of(params: Mapping[str, Any]) -> Change:
    """The changes ``params`` ask for (module docstring); ``PageProblem`` (422) for none, a removal beside another
    change, or a value of the wrong form."""
    kind = _text(params, KIND)
    if kind is not None and kind.lower() not in CHART_KINDS:
        raise _refused(NOT_A_KIND)
    width = _text(params, WIDTH)
    change = Change(kind=kind.lower() if kind else None, width=width.lower() if width else None,
                    label=_text(params, LABEL), colour_each_bar=_flag(params, COLOUR_EACH_BAR),
                    ring=_flag(params, RING), trend=_flag(params, TREND),
                    remove=_flag(params, REMOVE) is True, move_to=_place(params))
    others = (change.kind, change.width, change.label, change.colour_each_bar, change.ring, change.trend,
              change.move_to)
    given = [value for value in others if value is not None]
    if change.remove and given:
        raise _refused(REMOVE_ALONE)
    if not change.remove and not given:
        raise _refused(NO_CHANGE)
    return change


def tile_words(part: Mapping[str, Any]) -> str:
    """A tile named for a sentence: its label and id, or its id."""
    label = part.get(LABEL_KEY)
    return f"{shown(label)} ({part.get(ID_KEY)})" if isinstance(label, str) else shown(part.get(ID_KEY))


def _listed(parts: List[Dict[str, Any]]) -> str:
    return "; ".join(f"{part.get(ID_KEY)} ({shown(part.get(LABEL_KEY))})" for part in parts)


def find_tile(document: Mapping[str, Any], named: Any) -> str:
    """The id of the part ``named`` names: by its id, else by its label (module docstring); ``PageProblem`` (422)
    naming the tiles when none or two match."""
    if not isinstance(named, str) or not named.strip():
        raise _refused(NO_TILE_NAMED)
    wanted = named.strip().casefold()
    parts = [part for part in parts_of(document) if part.get(ID_KEY) != ROOT_ID]
    by_id = [part for part in parts if str(part.get(ID_KEY)).casefold() == wanted]
    if by_id:
        return str(by_id[0][ID_KEY])
    labelled = [part for part in parts if isinstance(part.get(LABEL_KEY), str)]
    by_label = [part for part in labelled if part[LABEL_KEY].strip().casefold() == wanted]
    if len(by_label) == 1:
        return str(by_label[0][ID_KEY])
    if by_label:
        raise _refused(TWO_TILES.format(named=shown(named.strip()), tiles=_listed(by_label)))
    if not labelled:
        raise _refused(NO_TILES.format(named=shown(named.strip())))
    raise _refused(NO_SUCH_TILE.format(named=shown(named.strip()), tiles=_listed(labelled)))


def _kept(edited: Edited, part: Mapping[str, Any]) -> Dict[str, Any]:
    """The edited document, or the refusal that names the tile and says why."""
    if edited.refused is not None:
        raise _refused(NOT_FOR_THIS_TILE.format(tile=tile_words(part), component=part.get(COMPONENT_KEY),
                                                sentence=edited.refused))
    return edited.document


def _place_words(document: Mapping[str, Any], part_id: str) -> str:
    """Where the part now sits, and at which place of how many."""
    place = parent_of(document, part_id) or {}
    children = children_of(place)
    title = place.get(TITLE_KEY)
    where = IN_THE_SECTION.format(title=shown(title)) if place.get(COMPONENT_KEY) == SECTION else ON_THE_DASHBOARD
    return f"it is now at place {children.index(part_id) + 1} of {len(children)} on {where}"


def _removed(document: Mapping[str, Any], part: Dict[str, Any]) -> Applied:
    """The tile removed, saying which feeds went with it."""
    changed = _kept(remove_part(document, str(part[ID_KEY])), part)
    dropped = sorted(set(feeds_of(document)) - set(feeds_of(changed)))
    said = "removed it" + (f", and the feed {', '.join(dropped)} only it read" if dropped else "")
    return Applied(document=changed, tile=tile_words(part), said=(said,))


def _changed(document: Mapping[str, Any], part: Dict[str, Any], change: Change) -> Applied:
    """Each asked change made in turn (module docstring), each on the result of the one before."""
    part_id, said, changed = str(part[ID_KEY]), [], dict(document)
    if change.kind is not None:
        changed = _kept(set_chart_kind(changed, part_id, change.kind), part)
        said.append(f"its kind is now {change.kind} (it was {part.get(KIND_KEY)})")
    if change.colour_each_bar is not None:
        changed = _kept(set_colour_each_bar(changed, part_id, change.colour_each_bar), part)
        said.append("each bar now has its own colour" if change.colour_each_bar else "its bars now share one colour")
    if change.ring is not None:
        changed = _kept(set_progress_ring(changed, part_id, change.ring), part)
        said.append(RING_SAID if change.ring else BAR_SAID)
    if change.trend is not None:
        changed = _kept(set_stat_trend(changed, part_id, change.trend), part)
        said.append(TREND_SHOWN if change.trend else TREND_HIDDEN)
    if change.label is not None:
        changed = _kept(set_label(changed, part_id, change.label), part)
        said.append(f"its label is now {shown(change.label)}")
    if change.width is not None:
        changed = _kept(set_width(changed, part_id, change.width), part)
        said.append(f"its width is now {change.width}")
    if change.move_to is not None:
        changed = _kept(move_within(changed, part_id, change.move_to - FIRST_PLACE), part)
        said.append(_place_words(changed, part_id))
    return Applied(document=changed, tile=tile_words(part), said=tuple(said))


def apply_change(document: Mapping[str, Any], part_id: str, change: Change) -> Applied:
    """``change`` made to the part ``part_id`` of ``document``: a new document and what changed. ``document`` is
    never changed; ``PageProblem`` (422) when a change does not apply to the part."""
    part = part_of(document, part_id)
    if part is None:
        raise _refused(NO_TILE_NAMED)
    return _removed(document, part) if change.remove else _changed(document, part, change)


__all__ = [
    "Applied", "BAR_SAID", "CHANGES", "COLOUR_EACH_BAR", "Change", "KIND", "LABEL", "MOVE_TO", "NOT_A_KIND", "RING",
    "RING_SAID", "TREND", "TREND_HIDDEN", "TREND_SHOWN",
    "NOT_A_PLACE_NUMBER", "NOT_FOR_THIS_TILE", "NO_CHANGE", "NO_SUCH_TILE", "NO_TILES", "NO_TILE_NAMED",
    "REMOVE", "REMOVE_ALONE", "TILE", "TWO_TILES", "WIDTH", "apply_change", "change_of", "find_tile", "tile_words",
]
