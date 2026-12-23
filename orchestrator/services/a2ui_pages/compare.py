"""PRD-300 §5.4 (US-108): what changed between two versions of a page in A2UI 1.0, component by component.

As ``automatos-page/v1``'s compare was, on two A2UI page documents: a dashboard's versions and a module's page's.
By component id:

* ``added``: a component only ``right`` has; ``removed``: one only ``left`` has; ``props`` is empty for both;
* ``changed``: a component both have, different; ``props`` lists, sorted, the names of the properties whose values
  differ (a property one has and the other lacks is one of them). A container whose children were put in another
  order changed its ``children``. A ``width`` changed is one of them (D23), but ``"full"`` and no width are the same
  (absent means full), so neither is a change from the other;
* on a dashboard only (a module page's history has no word for it), a component that moved (D23, US-232's moves and the drag of editing in place) also lists ``"place"``: it is in
  another container than before, or it is one of the fewest parts of a container that must be taken out of the
  order the others kept (the parts outside a longest common run of the two orders), so dragging one part names
  that part, not each one it passed;
* a component both have unchanged, and not moved, is not listed.

The page's own entry comes first, component ``"(page)"``, ``changed``, when its feeds (the definitions in
``FEEDS_EXTENSION``) or its ``locked`` (``PAGE_EXTENSION``: true, false, or nothing) differ; its props name
``"feeds"`` and/or ``"locked"``. The components follow in the order of their ids, so the same two documents always
give the same list. Neither document is changed.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from services.a2ui_pages.catalogue import CHILDREN_KEY, DASHBOARD, FULL_WIDTH, ID_KEY, LOCKED_KEY, MODULE_PAGE
from services.a2ui_pages.document import components_of, feeds_of, locked_of

PAGE_ENTRY = "(page)"
FEEDS_PROP = "feeds"
PLACE_PROP = "place"
WIDTH_KEY = "width"
ADDED, REMOVED, CHANGED = "added", "removed", "changed"


def changes_between(left: Mapping[str, Any], right: Mapping[str, Any], page_kind: str = MODULE_PAGE) -> List[Dict[str, Any]]:
    """``[{"component": id, "change": "added" | "removed" | "changed", "props": [names]}]``: what changed from
    ``left`` to ``right`` (module docstring), the page's own entry first, then by component id. ``page_kind`` is one
    of the catalogue's ``PAGE_KINDS`` (a module page unless said): only a dashboard's comparison says ``place`` and reads ``"full"`` as no width."""
    page_props = sorted(
        ([FEEDS_PROP] if feeds_of(left) != feeds_of(right) else [])
        + ([LOCKED_KEY] if locked_of(left) != locked_of(right) else [])
    )
    page = [_entry(PAGE_ENTRY, CHANGED, page_props)] if page_props else []
    before, after = _by_id(left), _by_id(right)
    moved = moved_parts(left, right) if page_kind == DASHBOARD else frozenset()
    entries = [_change(component_id, before.get(component_id), after.get(component_id), component_id in moved,
                       page_kind == DASHBOARD)
               for component_id in sorted(set(before) | set(after))]
    return page + [entry for entry in entries if entry is not None]


def _by_id(document: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    """The document's components by id."""
    return {item[ID_KEY]: item for item in components_of(document)}


def _change(component_id: str, before: Optional[Mapping[str, Any]],
            after: Optional[Mapping[str, Any]], moved: bool, full_is_absent: bool) -> Optional[Dict[str, Any]]:
    """The entry for one component id, or None when it did not change and did not move."""
    if before is None:
        return _entry(component_id, ADDED, [])
    if after is None:
        return _entry(component_id, REMOVED, [])
    if full_is_absent:
        before, after = _without_full_width(before), _without_full_width(after)
    differ = [key for key in set(before) | set(after) if before.get(key) != after.get(key)]
    props = sorted(differ + ([PLACE_PROP] if moved else []))
    return _entry(component_id, CHANGED, props) if props else None


def _without_full_width(component: Mapping[str, Any]) -> Mapping[str, Any]:
    """``component`` with a ``width`` of ``"full"`` left out, as a part with no width is full."""
    if component.get(WIDTH_KEY) != FULL_WIDTH:
        return component
    return {key: value for key, value in component.items() if key != WIDTH_KEY}


def _children_by_id(document: Mapping[str, Any]) -> Dict[str, Tuple[str, ...]]:
    """Each container's id to the ids of its children, in order."""
    return {item[ID_KEY]: tuple(child for child in item[CHILDREN_KEY] if isinstance(child, str))
            for item in components_of(document) if isinstance(item.get(CHILDREN_KEY), list)}


def _parent_of(children: Mapping[str, Tuple[str, ...]]) -> Dict[str, str]:
    """Each child's id to its container's id."""
    return {child: parent for parent, kids in children.items() for child in kids}


def _kept_in_order(before: Sequence[str], after: Sequence[str]) -> FrozenSet[str]:
    """The parts of one longest common run of the two orders (a longest common subsequence): the parts that kept
    their order. Where two runs are as long, the one that skips the earlier part of ``before`` is kept, so the same
    two orders always give the same answer."""
    longest = [[0] * (len(after) + 1) for _ in range(len(before) + 1)]
    for i in range(len(before) - 1, -1, -1):
        for j in range(len(after) - 1, -1, -1):
            same = before[i] == after[j]
            longest[i][j] = longest[i + 1][j + 1] + 1 if same else max(longest[i + 1][j], longest[i][j + 1])
    kept: List[str] = []
    i = j = 0
    while i < len(before) and j < len(after):
        if before[i] == after[j]:
            kept, i, j = kept + [before[i]], i + 1, j + 1
        elif longest[i + 1][j] >= longest[i][j + 1]:
            i += 1
        else:
            j += 1
    return frozenset(kept)


def moved_parts(left: Mapping[str, Any], right: Mapping[str, Any]) -> FrozenSet[str]:
    """The ids of the parts both documents have that moved from ``left`` to ``right`` (module docstring): into
    another container, or out of the order the parts that stayed beside them kept."""
    before_children, after_children = _children_by_id(left), _children_by_id(right)
    before_parent, after_parent = _parent_of(before_children), _parent_of(after_children)
    crossed = {part for part, parent in after_parent.items()
               if part in before_parent and before_parent[part] != parent}
    reordered = {
        part
        for container, kids in after_children.items()
        for part in _out_of_order(
            [kid for kid in before_children.get(container, ()) if after_parent.get(kid) == container],
            [kid for kid in kids if before_parent.get(kid) == container])
    }
    return frozenset(crossed | reordered)


def _out_of_order(before: Sequence[str], after: Sequence[str]) -> FrozenSet[str]:
    """The parts a container kept that left the order the others kept."""
    return frozenset(after) - _kept_in_order(before, after)


def _entry(component_id: str, change: str, props: List[str]) -> Dict[str, Any]:
    return {"component": component_id, "change": change, "props": props}


__all__ = ["ADDED", "CHANGED", "FEEDS_PROP", "PAGE_ENTRY", "PLACE_PROP", "REMOVED", "changes_between", "moved_parts"]
