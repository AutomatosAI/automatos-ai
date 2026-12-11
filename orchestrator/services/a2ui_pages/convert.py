"""PRD-300 §5.12 (US-103): a page in ``automatos-page/v1`` as the A2UI 1.0 message of §5.1.

``from_page_v1(document, surface_id=...)`` writes a page in ``automatos-page/v1`` (the format a module's pages were
written in before PRD-300 Wave 2) in the new form:

* the message is one ``createSurface`` on core's catalogue, with the surface id given;
* every component id, and every reference to one (a container's ``children``), has its hyphens as underscores: A2UI
  does not allow a hyphen in an id. v1 ids allow no underscore, so two ids never become one. A page's id named by
  ``open``, ``create`` or ``then`` names a page of the module, not a component, and stays as it is;
* ``locked``, when the v1 page says it, moves to ``metadata.extensions.app_automatos_page``;
* a ``Button``'s ``action`` or ``open`` becomes A2UI's ``Action`` (``actions.py``): ``record_action``,
  ``open_page``, ``open_room`` or ``open_ticket``, its context the names the v1 form carried;
* every other property keeps its name and its value.

Pure: the result is new data, and nothing given is changed. A v1 page that passed v1's own check converts to a
document ``checked_page(kind=MODULE_PAGE)`` accepts. A value that is not of v1's form (components that are not a
list, a component that is not an object) is carried over as it is, so the check names what is wrong, and the
converter never fails on what it reads. It is used where a module's page is read (``module_host.page_format``);
the migration that converts the stored versions (``prd300_w2_module_pages_a2ui_20261211``) carries a copy of it,
held equal to it by ``tests/test_prd300_w2_module_pages_migration.py``.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from services.a2ui_pages.actions import (
    ACTION_KEY, FIELD_KEY, OPEN_PAGE, OPEN_ROOM, OPEN_TICKET, PAGE_KEY, RECORD_ACTION, event,
)
from services.a2ui_pages.catalogue import (
    A2UI_VERSION, CATALOG_ID, CHILDREN_KEY, COMPONENT_KEY, ID_KEY, LOCKED_KEY, PAGE_EXTENSION,
)
from services.a2ui_pages.envelope import COMPONENTS_KEY, CREATE_KEY, SURFACE_KEY, VERSION_KEY

V1_COMPONENTS_KEY, V1_LOCKED_KEY = "components", "locked"
V1_ACTION_KEY, V1_OPEN_KEY = "action", "open"
V1_ROOM, V1_TICKET = "room", "ticket"
BUTTON = "Button"
HYPHEN, UNDERSCORE = "-", "_"
# The v1 open targets and the event each becomes.
OPEN_EVENTS = {V1_ROOM: OPEN_ROOM, V1_TICKET: OPEN_TICKET}


def from_page_v1(document: Mapping[str, Any], *, surface_id: str) -> Dict[str, Any]:
    """The v1 page ``document`` as one A2UI 1.0 ``createSurface`` message (module docstring): a new dict."""
    components = document.get(V1_COMPONENTS_KEY) or []
    create: Dict[str, Any] = {
        SURFACE_KEY: surface_id,
        "catalogId": CATALOG_ID,
        COMPONENTS_KEY: [_component(item) for item in components] if isinstance(components, list)
        else _copied(components),
    }
    if V1_LOCKED_KEY in document:
        create["metadata"] = {"extensions": {PAGE_EXTENSION: {LOCKED_KEY: _copied(document[V1_LOCKED_KEY])}}}
    return {VERSION_KEY: A2UI_VERSION, CREATE_KEY: create}


def _id(value: Any) -> Any:
    """A component id with its hyphens as underscores; anything that is not text is left as it is."""
    return value.replace(HYPHEN, UNDERSCORE) if isinstance(value, str) else value


def _component(item: Any) -> Any:
    """One v1 component in the new form: a new dict (anything that is not an object, copied as it is)."""
    if not isinstance(item, Mapping):
        return _copied(item)
    converted: Dict[str, Any] = {}
    for key, value in item.items():
        if key == ID_KEY:
            converted[key] = _id(value)
        elif key == CHILDREN_KEY and isinstance(value, list):
            converted[key] = [_id(child) for child in value]
        elif item.get(COMPONENT_KEY) == BUTTON and key in (V1_ACTION_KEY, V1_OPEN_KEY):
            converted[ACTION_KEY] = _button_action(key, value)
        else:
            converted[key] = _copied(value)
    return converted


def _button_action(key: str, value: Any) -> Dict[str, Any]:
    """A v1 Button's ``action`` or ``open`` as the A2UI Action event of the same form."""
    if key == V1_ACTION_KEY:
        return event(RECORD_ACTION, {ACTION_KEY: _copied(value)})
    if isinstance(value, Mapping) and len(value) == 1:
        (target, named), = value.items()
        if target in OPEN_EVENTS and isinstance(named, Mapping):
            return event(OPEN_EVENTS[target], {FIELD_KEY: named.get(FIELD_KEY)})
    return event(OPEN_PAGE, {PAGE_KEY: _copied(value)})


def _copied(value: Any) -> Any:
    """``value`` as new plain data."""
    if isinstance(value, Mapping):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copied(item) for item in value]
    return value


__all__ = ["from_page_v1"]
