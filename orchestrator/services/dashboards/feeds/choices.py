"""PRD-300 §5.9 (22 Dec 2026, the maintainer's decision): the workspace's own things a parameter can name. Pure.

A feed's parameter may name one of the workspace's own things in an app: a Google Analytics report needs the GA4
property, as ``properties/123456789``. Nobody should have to type that in, and the app lists them itself. So for such
a parameter the sources answer gives its **choices**: each thing's id with its name, read from the app's own listing
action. Ids and names only, never a figure; Auto, a server key and an agent fill the parameter in from them.

Which listing action answers which parameter is declared here (``CHOICE_SOURCES``): a parameter's name never says
it (GA's ``property`` is listed under ``propertySummaries``). A source names the app, the parameter, the listing
action, the pointer to its list (``rows``), the pointer to a list inside each item when the things are nested
(``each``: GA lists accounts, each with its properties), the pointers to a thing's id and name, and the form its id
must have (``id_form``). A thing whose id is not text of that form is skipped; one with no name is named by its id; an
id seen twice is listed once. Names are the app's text, so each is one line: control characters and line breaks
become spaces, runs of spaces one. At most ``CHOICES_MAX`` are listed, each name cut to ``NAME_MAX`` characters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from services.dashboards.shapes.pointers import read_pointer

CHOICES_MAX = 25
NAME_MAX = 80
CHOICES_KEY = "choices"
LISTING_PROBE = "count"     # the shape a listing action is admitted with: it holds no field and no figure is kept
_NOT_PLAIN = re.compile(r"[\x00-\x1f\x7f\u2028\u2029\s]+")


@dataclass(frozen=True)
class ChoiceSource:
    """Where one app's parameter finds its choices (module docstring)."""

    app: str
    param: str
    action: str
    rows: str
    each: Optional[str]
    id: str
    name: str
    id_form: str


CHOICE_SOURCES: Tuple[ChoiceSource, ...] = (
    ChoiceSource(app="GOOGLE_ANALYTICS", param="property", action="GOOGLE_ANALYTICS_LIST_ACCOUNT_SUMMARIES",
                 rows="/accountSummaries", each="/propertySummaries", id="/property", name="/displayName",
                 id_form=r"properties/[0-9]+"),
)


def sources_for(app: str, params: Iterable[str]) -> Tuple[ChoiceSource, ...]:
    """The sources of ``app`` for the parameters an action takes (``params``), in the order ``CHOICE_SOURCES``
    declares them (read at each call)."""
    taken = frozenset(params)
    return tuple(source for source in CHOICE_SOURCES if source.app == app and source.param in taken)


def listing_definition(source: ChoiceSource) -> Dict[str, Any]:
    """The listing action as a feed definition, so it is admitted as any trial is (read rule, connection, deny
    list, the hourly limit, the audit row)."""
    return {"source": {"kind": "tool", "app": source.app, "action": source.action},
            "shape": {"kind": LISTING_PROBE, "rows": source.rows}}


def _items(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _things(answer: Any, source: ChoiceSource) -> Iterator[Any]:
    """Every thing the listing answers, the nested ones under ``each`` included, in the answer's order."""
    for item in _items(read_pointer(answer, source.rows)):
        yield from (_items(read_pointer(item, source.each)) if source.each is not None else [item])


def _text(value: Any) -> Optional[str]:
    """``value`` as one line of plain text (module docstring), or None when it holds none."""
    plain = _NOT_PLAIN.sub(" ", value).strip() if isinstance(value, str) else ""
    return plain or None


def _id_of(thing: Any, source: ChoiceSource) -> Optional[str]:
    """The thing's id when it is text of the source's form, else None."""
    value = read_pointer(thing, source.id)
    return value if isinstance(value, str) and re.fullmatch(source.id_form, value) else None


def choices_in(answer: Any, source: ChoiceSource) -> List[Dict[str, str]]:
    """The choices of ``source`` in a listing's answer: ``[{"id", "name"}]``, at most ``CHOICES_MAX``."""
    found: Dict[str, str] = {}
    for thing in _things(answer, source):
        thing_id = _id_of(thing, source)
        if thing_id is None or thing_id in found:
            continue
        found[thing_id] = (_text(read_pointer(thing, source.name)) or thing_id)[:NAME_MAX]
        if len(found) == CHOICES_MAX:
            break
    return [{"id": thing_id, "name": name} for thing_id, name in found.items()]


__all__ = ["CHOICES_KEY", "CHOICES_MAX", "CHOICE_SOURCES", "ChoiceSource", "NAME_MAX", "choices_in",
           "listing_definition", "sources_for"]
