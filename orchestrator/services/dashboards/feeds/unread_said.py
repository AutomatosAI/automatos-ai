"""PRD-300 §5.6 (16 Dec 2026): what is said about a field a shape asks for and an answer does not give. Pure.

``shapes.unread`` finds the fields. Here the action's stored output schema is asked as well, and the two together
decide:

* **no row has the field and the schema says there is no such field**: the feed cannot show what it was meant to, so
  the run is refused with a sentence that gives the closest names (``refused``). This holds for a trial and for every
  run: a sum of a field that does not exist would otherwise show 0;
* **anything else** is said to whoever tries the feed and never fails a run (``note``): a provider leaves out a field
  it has no value for, and some schemas do not name their fields.

A server key and an agent may learn nothing of an answer's size, and whether a field was there can tell it (a pointer
such as ``/rows/40/id``). So for them ``declared_note`` speaks from the schema alone, whatever came back.

A sentence names the caller's own pointers and the schema's field names, and never a value of the answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any, Mapping, Optional, Sequence, Tuple

from services.dashboards.feeds.action_fields import list_paths, row_paths
from services.dashboards.feeds.schema_walk import answer_node, declares, items_of, node_at, variants
from services.dashboards.shapes.check import KIND, ROWS, VALUE
from services.dashboards.shapes.errors import shown
from services.dashboards.shapes.unread import CELL, DATE, NOT_THERE, NUMBER, Unread, asked_fields, unread_fields

CLOSE_MAX = 3
CLOSE_CUTOFF = 0.5
NAMED_MAX = 6

NO_SUCH_FIELD = ("{place} has {pointer}, which the shape's {part} reads, and the action's own fields do not name it."
                 "{close}")
NOT_THERE_NOW = ("{place} has {pointer}, which the shape's {part} reads, so it shows nothing: check it against the "
                 "fields the sources list gives.{close}")
EMPTY_HERE = ("{place} has {pointer}, which the shape's {part} reads. The action does name that field, so the app may "
              "have no value for it yet.")
WRONG_KIND = {
    NUMBER: "The shape's {part} reads {pointer}, and nothing there is a number, so it adds up nothing.",
    DATE: "The shape's {part} reads {pointer}, and nothing there is a date, so nothing is grouped by it.",
    CELL: ("The shape's {part} reads {pointer}, which holds an object or a list, so it shows nothing: point it at one "
           "field inside."),
}
NOT_DECLARED = ("The shape's {part} reads {pointer}, and the source does not list that field.{close}")
NOT_TOLD = ("The shape's {part} reads {pointer}, and the source does not say whether it has that field: check it "
            "against the outline a trial gives.")
CLOSE_TO_IT = " Close to it: {names}."
ITS_LISTS = " The action's lists: {names}."
NO_ROW, NOT_IN_ANSWER = "No row of the answer", "Nothing in the answer"


@dataclass(frozen=True)
class Said:
    """What a run says of its shape's fields: a sentence that refuses it, or one for whoever tries the feed."""

    refused: Optional[str] = None
    note: Optional[str] = None


def _named(names: Sequence[str]) -> str:
    return ", ".join(shown(name) for name in names)


def close_to(pointer: str, names: Sequence[str]) -> str:
    """`` Close to it: "/a", "/b".`` for the names like ``pointer``, or nothing."""
    close = get_close_matches(pointer, names, n=CLOSE_MAX, cutoff=CLOSE_CUTOFF)
    return CLOSE_TO_IT.format(names=_named(close)) if close else ""


def lists_said(schema: Any, asked: Any = None) -> str:
    """`` The action's lists: "/orders".``: where a shape's ``rows`` may point, or nothing when the schema does not
    say, or names the list ``asked`` for (the app left it out this time)."""
    lists = list_paths(schema)
    if asked in lists:
        return ""
    lists = lists[:NAMED_MAX]
    return ITS_LISTS.format(names=_named([pointer or "the answer itself" for pointer in lists])) if lists else ""


def _by_schema(schema: Any, rows: Optional[str], pointer: str) -> Optional[bool]:
    """Whether the schema names ``pointer`` in a row of ``rows`` (None: in the answer), or None when it does not
    say."""
    root, node = answer_node(schema)
    known, at = node_at(root, node, rows or "")
    if not known:
        return None
    start = items_of(variants(root, at)) if rows is not None else at
    return None if start is None else declares(root, start, pointer)


def _sentence(found: Unread, place: str, names: Tuple[str, ...], refused: bool) -> str:
    asked = found.asked
    if found.problem != NOT_THERE:
        return WRONG_KIND[found.problem].format(part=asked.part, pointer=shown(asked.pointer))
    if asked.pointer in names:
        return EMPTY_HERE.format(place=place, part=asked.part, pointer=shown(asked.pointer))
    template = NO_SUCH_FIELD if refused else NOT_THERE_NOW
    return template.format(place=place, part=asked.part, pointer=shown(asked.pointer),
                           close=close_to(asked.pointer, names))


def fields_said(shape: Mapping[str, Any], answer: Any, schema: Any = None) -> Said:
    """What to say of the fields ``shape`` asks for and ``answer`` does not give (module docstring). ``schema`` is
    the action's stored output schema, or None for a source without one."""
    unread = unread_fields(shape, answer)
    if not unread:
        return Said()
    rows = None if shape[KIND] == VALUE else shape[ROWS]
    place = NOT_IN_ANSWER if rows is None else NO_ROW
    names = row_paths(schema, rows)
    wrong = [found for found in unread
             if found.problem == NOT_THERE and _by_schema(schema, rows, found.asked.pointer) is False]
    if wrong:
        return Said(refused=" ".join(_sentence(found, place, names, True) for found in wrong))
    return Said(note=" ".join(_sentence(found, place, names, False) for found in unread))


def declared_note(shape: Mapping[str, Any], schema: Any) -> Optional[str]:
    """What the schema alone says of the fields ``shape`` asks for that it does not name, or nothing. No answer is
    read (module docstring)."""
    rows = None if shape[KIND] == VALUE else shape[ROWS]
    judged = [(asked, _by_schema(schema, rows, asked.pointer)) for asked in asked_fields(shape)]
    unsure = [(asked, known) for asked, known in judged if not known]
    names = row_paths(schema, rows) if unsure else ()
    return " ".join(dict.fromkeys(
        (NOT_TOLD if known is None else NOT_DECLARED).format(part=asked.part, pointer=shown(asked.pointer),
                                                             close=close_to(asked.pointer, names))
        for asked, known in unsure)) or None


__all__ = ["Said", "close_to", "declared_note", "fields_said", "lists_said"]
