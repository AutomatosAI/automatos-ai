"""PRD-300 §5.3 step 2, second half: a page's components form one tree from ``root``.

The rules ``automatos-page/v1`` had, unchanged, and one rule of Wave 2b's (7). Run on components whose shape passed
(``shape.check_components``): every component is an object with an id once in the page, and a container's
``children`` is a list of ids. ``check_tree`` refuses the first problem with ``PageRefused('tree', sentence)``, in
this order:

1. one component has the id ``root``;
2. each child a container names is a component of the page;
3. ``root`` is no one's child: it is the top of the page;
4. no component is the child of two containers, nor named twice by one;
5. every other component is the child of a container: nothing is left over;
6. every component is reached from ``root``. With one parent each and none for ``root``, a component that is not
   reached is in a loop of containers;
7. no ``Section`` is inside another ``Section``, at any depth (PRD-300 Wave 2b, US-232): directly, or through a
   ``Stack`` or ``Columns``. It is checked last, on a tree that already holds.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Set, Tuple

from services.a2ui_pages.catalogue import (
    CHILDREN_KEY, COMPONENT_KEY, CONTAINER_NAMES, ID_KEY, ROOT_ID, SECTION, either,
)
from services.a2ui_pages.errors import TREE, PageRefused
from services.module_host.errors import shown

CONTAINERS = either(CONTAINER_NAMES)
NO_ROOT = ("{where}: no component has the id \"root\": a page's components form one tree, and the one at its top "
           "has the id root.")
NO_SUCH_CHILD = ("{where}: the component {parent} names {child} as a child, and the page has no component with that "
                 "id.")
ROOT_AS_CHILD = ("{where}: the component {parent} names \"root\" as a child: root is the top of the page, no one's "
                 "child.")
CHILD_TWICE = ("{where}: the component {parent} names {child} as a child, and {first} already does: each component is "
               "the child of exactly one container.")
LEFT_OVER = ("{where}: the component {child} is the child of no container: every component but root is the child of "
             "a " + CONTAINERS + ", so the page shows it.")
IN_A_LOOP = ("{where}: the component {child} is in a loop of containers that never reaches root: the components form "
             "one tree from root.")
SECTION_IN_SECTION = ("{where}: the component {inner} is a " + SECTION + " inside the " + SECTION + " {outer}: a "
                      + SECTION + " never holds another " + SECTION + ", at any depth.")


def check_tree(components: Sequence[Mapping[str, Any]], where: str) -> None:
    """``components`` form one tree from ``root`` (module docstring); ``PageRefused('tree')`` naming ``where``, the
    component and the child otherwise."""
    ids: Tuple[str, ...] = tuple(item[ID_KEY] for item in components)
    if ROOT_ID not in ids:
        raise PageRefused(TREE, NO_ROOT.format(where=where))
    parent_of = _parents(components, frozenset(ids), where)
    left_over = next((child for child in ids if child != ROOT_ID and child not in parent_of), None)
    if left_over is not None:
        raise PageRefused(TREE, LEFT_OVER.format(where=where, child=shown(left_over)))
    children_of = _children_of(components)
    reached = {ROOT_ID, *_below(ROOT_ID, children_of)}
    unreached = next((child for child in ids if child not in reached), None)
    if unreached is not None:
        raise PageRefused(TREE, IN_A_LOOP.format(where=where, child=shown(unreached)))
    _check_sections(components, children_of, where)


def _parents(components: Sequence[Mapping[str, Any]], ids: FrozenSet[str], where: str) -> Dict[str, str]:
    """Each child's one container, by id: every child named is a component of the page, never root, never twice."""
    parent_of: Dict[str, str] = {}
    for item in components:
        parent = item[ID_KEY]
        for child in item.get(CHILDREN_KEY, ()):
            _check_child(parent, child, ids, parent_of, where)
            parent_of[child] = parent
    return parent_of


def _check_child(parent: str, child: str, ids: FrozenSet[str], parent_of: Mapping[str, str], where: str) -> None:
    """``child``, named by ``parent``, is a component of the page, is not root, and has no container yet."""
    if child not in ids:
        raise PageRefused(TREE, NO_SUCH_CHILD.format(where=where, parent=shown(parent), child=shown(child)))
    if child == ROOT_ID:
        raise PageRefused(TREE, ROOT_AS_CHILD.format(where=where, parent=shown(parent)))
    if child in parent_of:
        raise PageRefused(TREE, CHILD_TWICE.format(
            where=where, parent=shown(parent), child=shown(child), first=shown(parent_of[child])))


def _children_of(components: Sequence[Mapping[str, Any]]) -> Dict[str, Tuple[str, ...]]:
    """Each component's children by its id (none for a component that is not a container)."""
    return {item[ID_KEY]: tuple(item.get(CHILDREN_KEY, ())) for item in components}


def _below(top: str, children_of: Mapping[str, Tuple[str, ...]]) -> List[str]:
    """The ids reached from ``top`` through ``children``, ``top`` itself left out: its children first, each followed
    by what is below it, in the order the containers name them. Each id once, so a loop ends."""
    seen: Set[str] = {top}
    below: List[str] = []
    waiting: List[str] = list(reversed(children_of.get(top, ())))
    while waiting:
        current = waiting.pop()
        if current not in seen:
            seen.add(current)
            below.append(current)
            waiting.extend(reversed(children_of.get(current, ())))
    return below


def _check_sections(components: Sequence[Mapping[str, Any]], children_of: Mapping[str, Tuple[str, ...]],
                    where: str) -> None:
    """No Section is below another Section; the first found names the outer one first in the page's order and the
    inner one nearest the top of it."""
    sections = frozenset(item[ID_KEY] for item in components if item[COMPONENT_KEY] == SECTION)
    for item in components:
        if item[ID_KEY] not in sections:
            continue
        inner = next((child for child in _below(item[ID_KEY], children_of) if child in sections), None)
        if inner is not None:
            raise PageRefused(TREE, SECTION_IN_SECTION.format(
                where=where, inner=shown(inner), outer=shown(item[ID_KEY])))


__all__ = ["check_tree"]
