"""PRD-300 §5.3 step 2, first half: a page's components, from the catalogue's table, refused with
``PageRefused('shape')``.

Run on a ``createSurface`` whose envelope passed (``envelope.py``). In this order:

1. ``components`` is a list of ``COMPONENTS_MIN`` to ``COMPONENTS_MAX`` components;
2. each is an object that names a component of the catalogue and has only that component's keys (the key that
   breaks it is named, so a person or Auto sees what to take out: ``@catalogId``, ``@accessibility``, ``onClick``);
3. its id is on ``COMPONENT_ID_PATTERN`` (no hyphen);
4. every property it must have is there, and each is of its kind and within its caps (``kinds.py``): a function
   call or a template child list is refused here, wherever it is written, and a label shows something;
5. every id is once in the page.

A Chart then fits its kind (``chart_rules.check_chart``, more chart kinds, 14 Dec 2026): its number of series and
the points it writes.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence, Set

from services.a2ui_pages.catalogue import (
    CATALOGUE, COMPONENT_ID, COMPONENT_KEY, COMPONENT_NAMES, COMPONENTS_MAX, COMPONENTS_MIN, ID_KEY, Component,
)
from services.a2ui_pages.chart_rules import check_chart
from services.a2ui_pages.errors import SHAPE, PageRefused, component_label
from services.a2ui_pages.kinds import ValueOff
from services.module_host.errors import shown

CHART = "Chart"

NO_COMPONENTS = "{where}: createSurface has no components: a page is a list of 1 to 40 components."
NOT_A_LIST = "{where}: components is not a list: a page is a flat list of 1 to 40 components."
TOO_FEW = "{where}: components needs at least " + str(COMPONENTS_MIN) + " component."
TOO_MANY = "{where}: components has more than " + str(COMPONENTS_MAX) + " components: a page holds at most 40."
NOT_AN_OBJECT = "{where}: the component {label} is not a JSON object with an id and a component."
NO_NAME = "{where}: the component {label} names no component: give \"component\", one of {names}."
NOT_IN_CATALOGUE = "{where}: the component {label} is a {name}, which is not in the catalogue: a page uses only {names}."
KEY_NOT_TAKEN = "{where}: the component {label} has the key {key}, which a {name} does not take: it takes {keys}."
NO_ID = "{where}: the component {label} has no id: every component has one, once in the page."
VALUE_OFF = "{where}: {subject} of the component {label} {problem}."
ID_OFF = "{where}: the id of the component {label} {problem}."
ID_TWICE = "{where}: the id {value} is on two components: each component's id appears once in the page."


def check_components(components: Any, where: str) -> None:
    """``components`` follow the catalogue (module docstring); ``PageRefused('shape')`` naming ``where`` and the
    component otherwise."""
    if components is None:
        raise PageRefused(SHAPE, NO_COMPONENTS.format(where=where))
    if not isinstance(components, list):
        raise PageRefused(SHAPE, NOT_A_LIST.format(where=where))
    if len(components) < COMPONENTS_MIN:
        raise PageRefused(SHAPE, TOO_FEW.format(where=where))
    if len(components) > COMPONENTS_MAX:
        raise PageRefused(SHAPE, TOO_MANY.format(where=where))
    for index, item in enumerate(components):
        _check_component(item, index, where)
        if item[COMPONENT_KEY] == CHART:
            check_chart(item, component_label(item, index), where)
    _check_ids_once(components, where)


def _entry(item: Any, index: int, where: str) -> Component:
    """The catalogue's entry the component names."""
    label = component_label(item, index)
    if not isinstance(item, dict):
        raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where, label=label))
    name = item.get(COMPONENT_KEY)
    if not isinstance(name, str):
        raise PageRefused(SHAPE, NO_NAME.format(where=where, label=label, names=", ".join(COMPONENT_NAMES)))
    entry = CATALOGUE.get(name)
    if entry is None:
        raise PageRefused(SHAPE, NOT_IN_CATALOGUE.format(
            where=where, label=label, name=shown(name), names=", ".join(COMPONENT_NAMES)))
    return entry


def _check_component(item: Any, index: int, where: str) -> None:
    """One component: of the catalogue, only its own keys, its id on the pattern, each property of its kind."""
    entry = _entry(item, index, where)
    label = component_label(item, index)
    extra = next((key for key in item if key not in entry.keys), None)
    if extra is not None:
        raise PageRefused(SHAPE, KEY_NOT_TAKEN.format(
            where=where, label=label, key=shown(extra), name=entry.name, keys=", ".join(entry.keys)))
    if ID_KEY not in item:
        raise PageRefused(SHAPE, NO_ID.format(where=where, label=label))
    try:
        COMPONENT_ID.check(item[ID_KEY], "")
    except ValueOff as off:
        raise PageRefused(SHAPE, ID_OFF.format(where=where, label=label, problem=off.problem)) from None
    for prop in entry.props:
        try:
            if prop.name in item:
                prop.kind.check(item[prop.name], prop.name)
            elif prop.required:
                raise ValueOff(prop.name, "is missing")
        except ValueOff as off:
            raise PageRefused(SHAPE, VALUE_OFF.format(
                where=where, subject=off.path, label=label, problem=off.problem)) from None


def _check_ids_once(components: Sequence[Mapping[str, Any]], where: str) -> None:
    """No two components share an id."""
    seen: Set[str] = set()
    for item in components:
        if item[ID_KEY] in seen:
            raise PageRefused(SHAPE, ID_TWICE.format(where=where, value=shown(item[ID_KEY])))
        seen.add(item[ID_KEY])


__all__ = ["check_components"]
