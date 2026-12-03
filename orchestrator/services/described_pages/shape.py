"""PRD-288 §11.4 — a page document's shape: the format's keys, the catalogue's components, each id once.

``check_shape`` refuses the first problem with ``PageRefused('shape', sentence)``, in this order:

1. the document is a JSON object whose keys are ``format``, ``components`` and, optionally, ``locked``;
2. each component names a component of the catalogue and has only that component's keys (the key that breaks it is
   named, so a person or Auto sees what to take out: ``script``, ``onClick``, ``href``, ...);
3. the bundle format's walk (``marketplace_bundles.validate.check_value``) against ``catalogue.DOCUMENT_SPEC``: every
   type, cap and form at any depth, and no key a spec does not list at any depth (a tile's or a sort's). Its
   message names the place by the format's path; here the component is named by its id instead of its place;
4. every component's id once in the document;
5. a ``Button`` gives exactly one of ``action`` and ``open``, and an ``open`` that is a target (PRD-290 §5.6) names
   exactly one of ``room`` and ``ticket``;
6. a ``Button``'s label and each tile's label show something and hold no control character (``labels.py``, the rule
   a page's label in a manifest follows).
"""
from __future__ import annotations

import re
from typing import Any, List, Mapping, Optional, Sequence, Set

from services.described_pages.catalogue import (
    CATALOGUE, COMPONENT_KEY, COMPONENT_NAMES, COMPONENTS_KEY, COMPONENTS_MAX, DOCUMENT_KEYS, DOCUMENT_SPEC, ID_KEY,
    OPEN_KEY, Component,
)
from services.described_pages.errors import PageRefused, component_label
from services.described_pages.labels import HOLDS_CONTROL, label_problem
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.validate import check_value
from services.module_host.errors import shown

SHAPE = "shape"
# The name the bundle format's walk gives the document, and the words its messages use for the format.
WALK_ROOT = "document"
BUNDLE_WORDS, PAGE_WORDS = "the bundle format", "the page format"
_COMPONENT_PATH = re.compile(rf"{WALK_ROOT}\.{COMPONENTS_KEY}\[(\d+)\]\.?(.*)")
BUTTON = "Button"
BUTTON_CHOICES = ("action", "open")
LABEL_KEY, TILES_KEY = "label", "tiles"

NOT_AN_OBJECT = "{where}: a page document is a JSON object, with \"format\" and \"components\"."
DOCUMENT_KEY = ("{where}: the document has the key {key}, which a page document does not have: it has \"format\", "
                "\"components\" and, optionally, \"locked\".")
NOT_IN_CATALOGUE = ("{where}: the component {label} is a {name}, which is not in the catalogue: a page uses only "
                    "{names}.")
COMPONENT_KEY_NOT_TAKEN = ("{where}: the component {label} has the key {key}, which a {name} does not take: it takes "
                           "{keys}.")
WALK_REFUSED = "{where}: {subject} {problem}"
ID_TWICE = "{where}: the id {value} is on two components: each component's id appears once in the page."
BUTTON_BOTH = ("{where}: the component {label} gives both action and open: a Button either runs an action or opens "
               "a page, so it gives exactly one of them.")
BUTTON_NEITHER = ("{where}: the component {label} gives neither action nor open: a Button either runs an action or "
                  "opens a page, so it gives exactly one of them.")
BUTTON_TARGETS = ("{where}: the open of the component {label} names {count} targets: a Button opens one room or one "
                  "ticket, so its open gives exactly one of room and ticket.")
LABEL_SHOWS_NOTHING = ("{where}: {subject} is empty or shows nothing: a label is plain text with at least one letter, "
                       "digit, punctuation mark or symbol.")
LABEL_HOLDS_CONTROL = "{where}: {subject} holds a control character: a label is plain text a person can read."
BUTTON_LABEL = "the label of the component {label}"
TILE_LABEL = "the label of tile {place} of the component {label}"


def check_shape(value: Any, where: str) -> None:
    """``value`` has the shape §11.4 allows (module docstring); ``PageRefused('shape')`` naming ``where`` otherwise."""
    if not isinstance(value, dict):
        raise PageRefused(SHAPE, NOT_AN_OBJECT.format(where=where))
    extra = next((key for key in value if key not in DOCUMENT_KEYS), None)
    if extra is not None:
        raise PageRefused(SHAPE, DOCUMENT_KEY.format(where=where, key=shown(extra)))
    components = value.get(COMPONENTS_KEY)
    if isinstance(components, list):
        for index, item in enumerate(components[:COMPONENTS_MAX]):
            _check_component_keys(item, index, where)
    try:
        check_value(value, DOCUMENT_SPEC, WALK_ROOT)
    except BundleError as error:
        raise PageRefused(SHAPE, _walk_sentence(error.message, components, where)) from error
    _check_ids_once(components, where)
    for index, item in enumerate(components):
        _check_button(item, index, where)
        _check_labels(item, index, where)


def _check_component_keys(item: Any, index: int, where: str) -> None:
    """A component names one of the catalogue's and has only that one's keys. A component that is not an object,
    or names no component, is left to the walk, which says so."""
    if not isinstance(item, dict) or not isinstance(item.get(COMPONENT_KEY), str):
        return
    entry: Optional[Component] = CATALOGUE.get(item[COMPONENT_KEY])
    label = component_label(item, index)
    if entry is None:
        raise PageRefused(SHAPE, NOT_IN_CATALOGUE.format(
            where=where, label=label, name=shown(item[COMPONENT_KEY]), names=", ".join(COMPONENT_NAMES)))
    extra = next((key for key in item if key not in entry.keys), None)
    if extra is not None:
        raise PageRefused(SHAPE, COMPONENT_KEY_NOT_TAKEN.format(
            where=where, label=label, key=shown(extra), name=entry.name, keys=", ".join(entry.keys)))


def _walk_sentence(message: str, components: Any, where: str) -> str:
    """The bundle format's ``message`` (``<path> <problem>``) as a sentence about the page: the component named by
    its id, and the format called the page format."""
    path, _, problem = message.partition(" ")
    problem = problem.replace(BUNDLE_WORDS, PAGE_WORDS)
    match = _COMPONENT_PATH.fullmatch(path)
    if match is not None and isinstance(components, list):
        index, inner = int(match.group(1)), match.group(2)
        label = component_label(components[index], index)
        subject = f"{inner} of the component {label}" if inner else f"the component {label}"
    elif path == WALK_ROOT:
        subject = "the document"
    else:
        subject = path[len(WALK_ROOT) + 1:]
    return WALK_REFUSED.format(where=where, subject=subject, problem=problem)


def _check_ids_once(components: Sequence[Mapping[str, Any]], where: str) -> None:
    """No two components share an id."""
    seen: Set[str] = set()
    for item in components:
        if item[ID_KEY] in seen:
            raise PageRefused(SHAPE, ID_TWICE.format(where=where, value=shown(item[ID_KEY])))
        seen.add(item[ID_KEY])


def _check_button(item: Mapping[str, Any], index: int, where: str) -> None:
    """A Button gives exactly one of action and open; an open that is a target names exactly one."""
    if item[COMPONENT_KEY] != BUTTON:
        return
    given: List[str] = [key for key in BUTTON_CHOICES if key in item]
    if len(given) == len(BUTTON_CHOICES):
        raise PageRefused(SHAPE, BUTTON_BOTH.format(where=where, label=component_label(item, index)))
    if not given:
        raise PageRefused(SHAPE, BUTTON_NEITHER.format(where=where, label=component_label(item, index)))
    target = item.get(OPEN_KEY)
    if isinstance(target, dict) and len(target) != 1:
        raise PageRefused(SHAPE, BUTTON_TARGETS.format(where=where, label=component_label(item, index),
                                                       count=len(target)))


def _check_labels(item: Mapping[str, Any], index: int, where: str) -> None:
    """A Button's label and each tile's label show something and hold no control character."""
    label = component_label(item, index)
    if item[COMPONENT_KEY] == BUTTON:
        _check_label(item[LABEL_KEY], BUTTON_LABEL.format(label=label), where)
    for place, tile in enumerate(item.get(TILES_KEY) or (), start=1):
        _check_label(tile[LABEL_KEY], TILE_LABEL.format(place=place, label=label), where)


def _check_label(text: str, subject: str, where: str) -> None:
    """``text`` follows the one label rule (``labels.label_problem``); ``PageRefused('shape')`` naming ``subject``."""
    problem = label_problem(text)
    if problem is None:
        return
    sentence = LABEL_HOLDS_CONTROL if problem == HOLDS_CONTROL else LABEL_SHOWS_NOTHING
    raise PageRefused(SHAPE, sentence.format(where=where, subject=subject))


__all__ = ["check_shape"]
