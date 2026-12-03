"""PRD-288 §11.6 — what changed between two versions of a page, component by component.

``changes_between(left, right)`` compares two page documents by component id:

* ``added``: a component only ``right`` has; ``removed``: one only ``left`` has; ``props`` is empty for both;
* ``changed``: a component both have, different; ``props`` lists, sorted, the names of the properties whose values
  differ (a property one has and the other lacks is one of them). A container whose children were put in another
  order changed its ``children``;
* a component both have unchanged is not listed.

When the two say different things of ``locked`` (true, false, or nothing), the first entry is the page's own:
component ``"(page)"``, ``changed``, props ``["locked"]``. The components follow in the order of their ids, so the
same two documents always give the same list. Neither document is changed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from services.described_pages.catalogue import COMPONENTS_KEY, ID_KEY, LOCKED_KEY

PAGE_ENTRY = "(page)"
ADDED, REMOVED, CHANGED = "added", "removed", "changed"


def changes_between(left: Mapping[str, Any], right: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """``[{"component": id, "change": "added" | "removed" | "changed", "props": [names]}]``: what changed from
    ``left`` to ``right`` (module docstring), the page's own entry first, then by component id."""
    page = [] if left.get(LOCKED_KEY) == right.get(LOCKED_KEY) else [_entry(PAGE_ENTRY, CHANGED, [LOCKED_KEY])]
    before, after = _by_id(left), _by_id(right)
    entries = [_change(component_id, before.get(component_id), after.get(component_id))
               for component_id in sorted(set(before) | set(after))]
    return page + [entry for entry in entries if entry is not None]


def _by_id(document: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    """The document's components by id."""
    return {item[ID_KEY]: item for item in document.get(COMPONENTS_KEY) or ()}


def _change(component_id: str, before: Optional[Mapping[str, Any]],
            after: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The entry for one component id, or None when it did not change."""
    if before is None:
        return _entry(component_id, ADDED, [])
    if after is None:
        return _entry(component_id, REMOVED, [])
    props = sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))
    return _entry(component_id, CHANGED, props) if props else None


def _entry(component_id: str, change: str, props: List[str]) -> Dict[str, Any]:
    return {"component": component_id, "change": change, "props": props}


__all__ = ["ADDED", "CHANGED", "PAGE_ENTRY", "REMOVED", "changes_between"]
