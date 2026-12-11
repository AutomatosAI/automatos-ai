"""PRD-300 §5.2 and §5.12: a ``Button``'s ``action``, A2UI's own ``Action`` in its event form only.

``{"event": {"name": <one of BUTTON_EVENTS>, "context": {...}}}``. The four names are the four forms the
``automatos-page/v1`` Button had (the format before PRD-300 Wave 2), and each context carries exactly the names that
form carried, as literals:

* ``record_action`` ``{"action": <an action of the module>}``: v1 ``"action": <name>``, run on the record the
  address names after its sentence to confirm;
* ``open_page`` ``{"page": <a page of the module>}``: v1 ``"open": <page id>``;
* ``open_room`` ``{"field": <a field of the record>}``: v1 ``"open": {"room": {"field": <name>}}``;
* ``open_ticket`` ``{"field": <a field of the record>}``: v1 ``"open": {"ticket": {"field": <name>}}``.

A2UI's other form, ``functionCall``, runs a function on the renderer; core's catalogue has none, so it is refused.
A ``userMessage`` is not taken: the host writes what a person sees.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Tuple

from services.a2ui_pages.kinds import Field, Fields, Text, ValueOff
from services.module_host.errors import shown

# A record type's, a field's and an action's name (PRD-288 §11.1): a lower-case letter, then up to 31 lower-case
# letters, digits or underscores.
RECORD_NAME_MAX = 32
RECORD_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
RECORD_NAME_FORM = "a lower-case letter, then up to 31 lower-case letters, digits or underscores"
# A module page's id (PRD-288 §10.4), as the module's manifest names it: a lower-case letter, then up to 31
# lower-case letters, digits or hyphens. A page's id is not a component's id, so it keeps its hyphens.
PAGE_ID_MAX = 32
PAGE_ID_PATTERN = r"^[a-z][a-z0-9-]{0,31}$"
PAGE_ID_FORM = "a lower-case letter, then up to 31 lower-case letters, digits or hyphens"

NAME = Text(RECORD_NAME_MAX, pattern=RECORD_NAME_PATTERN, form=RECORD_NAME_FORM)
PAGE = Text(PAGE_ID_MAX, pattern=PAGE_ID_PATTERN, form=PAGE_ID_FORM)

EVENT_KEY, NAME_KEY, CONTEXT_KEY = "event", "name", "context"
RECORD_ACTION, OPEN_PAGE, OPEN_ROOM, OPEN_TICKET = "record_action", "open_page", "open_room", "open_ticket"
ACTION_KEY, PAGE_KEY, FIELD_KEY = "action", "page", "field"

# Each event's name and its context.
BUTTON_EVENTS: Mapping[str, Fields] = MappingProxyType({
    RECORD_ACTION: Fields((Field(ACTION_KEY, NAME),)),
    OPEN_PAGE: Fields((Field(PAGE_KEY, PAGE),)),
    OPEN_ROOM: Fields((Field(FIELD_KEY, NAME),)),
    OPEN_TICKET: Fields((Field(FIELD_KEY, NAME),)),
})
EVENT_NAMES: Tuple[str, ...] = tuple(BUTTON_EVENTS)

NOT_AN_EVENT = ("is not an action event: a Button's action is {\"event\": {\"name\": ..., \"context\": {...}}}, with "
                "a name of " + ", ".join(EVENT_NAMES))
FUNCTION_ACTION = ("is a function call, which a page never makes: a Button's action is an event, with a name of "
                   + ", ".join(EVENT_NAMES))
EVENT_KEYS = Fields((Field(NAME_KEY, Text(RECORD_NAME_MAX)), Field(CONTEXT_KEY, Fields(()))))
UNKNOWN_EVENT = "names the event {name}, which a Button does not send: it sends " + ", ".join(EVENT_NAMES)


@dataclass(frozen=True)
class ButtonAction:
    """The kind of a ``Button``'s ``action``."""

    def check(self, value: Any, path: str) -> None:
        if isinstance(value, dict) and "functionCall" in value:
            raise ValueOff(path, FUNCTION_ACTION)
        if not isinstance(value, dict) or set(value) != {EVENT_KEY}:
            raise ValueOff(path, NOT_AN_EVENT)
        event, where = value[EVENT_KEY], f"{path}.{EVENT_KEY}"
        if not isinstance(event, dict) or set(event) != {NAME_KEY, CONTEXT_KEY}:
            EVENT_KEYS.check(event, where)
        name = event[NAME_KEY]
        context = BUTTON_EVENTS.get(name) if isinstance(name, str) else None
        if context is None:
            raise ValueOff(f"{where}.{NAME_KEY}", UNKNOWN_EVENT.format(name=shown(name)))
        context.check(event[CONTEXT_KEY], f"{where}.{CONTEXT_KEY}")

    def schema(self) -> Dict[str, Any]:
        return {"oneOf": [_event_schema(name, context) for name, context in BUTTON_EVENTS.items()]}


def _event_schema(name: str, context: Fields) -> Dict[str, Any]:
    """One event form, as JSON Schema: its name a constant, its context closed."""
    return {
        "type": "object",
        "properties": {EVENT_KEY: {
            "type": "object",
            "properties": {NAME_KEY: {"const": name}, CONTEXT_KEY: context.schema()},
            "required": [NAME_KEY, CONTEXT_KEY],
            "additionalProperties": False,
        }},
        "required": [EVENT_KEY],
        "additionalProperties": False,
    }


def event(name: str, context: Mapping[str, Any]) -> Dict[str, Any]:
    """A Button's action for the event ``name`` with ``context``: a new dict."""
    return {EVENT_KEY: {NAME_KEY: name, CONTEXT_KEY: dict(context)}}


BUTTON_ACTION = ButtonAction()

__all__ = [
    "ACTION_KEY", "BUTTON_ACTION", "BUTTON_EVENTS", "ButtonAction", "EVENT_NAMES", "FIELD_KEY", "NAME", "OPEN_PAGE",
    "OPEN_ROOM", "OPEN_TICKET", "PAGE", "PAGE_ID_PATTERN", "PAGE_KEY", "RECORD_ACTION", "RECORD_NAME_PATTERN",
    "event",
]
