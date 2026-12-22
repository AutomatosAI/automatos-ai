"""PRD-312 US-312-02: ``platform_create_room``, a room made from a person's own chat (handler: ``handlers_rooms``).

The same room the Rooms page makes (``services.rooms.kind_rooms.make_room``), as the person who asked and with their
own right to make one (``rooms:create``). ``link_task_id`` opens it from a board ticket, linked both ways, as the
ticket's **Open a room** does (``services.rooms.ticket_rooms``).

Offered only while rooms are on for the install (``available``). Only a person's call makes one: a server key never
does (``server_key_excluded``), nor an agent's own run, nor a turn inside a room (``room_reads``).
"""
from __future__ import annotations

from config import config

from .action_registry import ActionDefinition, ActionRegistry

CATEGORY = "rooms"


def rooms_on() -> bool:
    """Whether rooms are switched on for this install (``ROOMS_ENABLED``)."""
    return bool(config.ROOMS_ENABLED)


_CREATE = {
    "type": "object",
    "properties": {
        "title": {"type": "string",
                  "description": "The room's name, as people will read it. Leave it out only with link_task_id."},
        "room_kind": {"type": "string",
                      "description": ("channel (the default), standup, or a kind a module that is on brings, as "
                                      "<module id>/<name>. A module's kind adds its own agents.")},
        "link_task_id": {"type": "string",
                         "description": ("Optional: the ticket to open the room from, by its number as the board "
                                         "shows it (#0042). The ticket and the room are linked both ways.")},
    },
    "required": [],
}


def register_room_actions(registry: ActionRegistry) -> None:
    """Register ``platform_create_room``."""
    registry.register(ActionDefinition(
        name="platform_create_room",
        description=(
            "Make a room, a conversation people and agents share, for the person who asked in their own chat. For a "
            "module's work (an incident, a case) use the module's room kind: its agents join. The answer has the "
            "room's id and its url: give the person the url as a link, and pass room_id to the module's own tool or "
            "platform_create_module_record so its record is kept with the room. Never call it to answer how a room "
            "is made."
        ),
        category=CATEGORY,
        parameters=_CREATE,
        permission_level="write",
        requires_confirmation=False,
        promoted=True,
        tags=["rooms", "room", "incident", "create"],
        examples=["open an incident room for the checkout outage", "create a room for the launch team",
                  "open a room from ticket #0042"],
        available=rooms_on,
    ))


__all__ = ["CATEGORY", "register_room_actions", "rooms_on"]
