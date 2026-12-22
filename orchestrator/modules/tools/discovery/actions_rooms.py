"""PRD-312 US-312-02 — room creation action: ``platform_create_room``.

Opens a new Room (core ``channel``/``standup`` or an active module room kind such as
``automatos.war-room/incident``) for the driving human from ``/chat``, optionally linking it
bidirectionally to an existing Board Task (reusing ``services.rooms.ticket_rooms``).

Offered only while ``ROOMS_ENABLED`` is true and refused to headless/unattended callers,
server keys, widget turns, or inside an existing room turn (``room_reads.STARTS_WORK_ELSEWHERE``).
"""
from __future__ import annotations

from config import config

from .action_registry import ActionDefinition, ActionRegistry

TITLE_MAX = 255


def rooms_action_available() -> bool:
    """Offered only when Rooms are switched on for this install."""
    return bool(getattr(config, "ROOMS_ENABLED", False))


_CREATE_ROOM_PARAMETERS = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": f"Short descriptive room title (at most {TITLE_MAX} characters).",
        },
        "room_kind": {
            "type": "string",
            "description": (
                "Room kind: 'channel' (default), 'standup', or an active module room kind "
                "such as 'automatos.war-room/incident'."
            ),
        },
        "link_task_id": {
            "type": "string",
            "description": (
                "Optional board task id or ticket number (e.g. '#0042' or '42') in this workspace "
                "to link bidirectionally with the room."
            ),
        },
        "agent_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": (
                "Optional list of workspace agent IDs to add to the room instead of the room kind's default crew."
            ),
        },
        "include_auto": {
            "type": "boolean",
            "description": "Optional override for whether Auto joins the room.",
        },
    },
    "required": ["title"],
}


def register_room_actions(registry: ActionRegistry) -> None:
    """Register ``platform_create_room`` (PRD-312 US-312-02)."""
    registry.register(ActionDefinition(
        name="platform_create_room",
        description=(
            "Open a new Room in this workspace as the person you are talking to, using a core kind "
            "('channel', 'standup') or an active module room kind (e.g. 'automatos.war-room/incident'). "
            "Optionally pass link_task_id to bidirectionally link an existing board ticket. "
            "Returns room_id, url ('/rooms?room=<id>'), members, and left_out. "
            "Use from /chat when starting collaborative work or an incident room."
        ),
        category="chat",
        parameters=_CREATE_ROOM_PARAMETERS,
        permission_level="write",
        requires_confirmation=False,
        promoted=True,
        available=rooms_action_available,
        tags=["rooms", "chat", "incident", "create", "collaborate"],
        examples=[
            "open an incident room for payments-worker",
            "create a room for the Q4 launch",
            "spin up a war room and link it to ticket #0042",
        ],
    ))


__all__ = ["register_room_actions", "rooms_action_available"]
