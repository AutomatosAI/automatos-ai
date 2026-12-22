"""PRD-312 US-312-02 — server-verified room_id resolution for module records created from /chat or a Room.

Core's ``written.py`` intentionally forbids callers from putting a ``FIELD_ROOM`` column inside ``data``
(Core fills ``FIELD_ROOM`` solely from ``Writer.room_id``). When an agent creates a module record from
``/chat`` (outside any active room turn) and supplies an optional top-level ``room_id``, this helper verifies
server-side that:

1. If running inside an active room turn of ``workspace_id``, the active room turn ALWAYS wins and any
   mismatched ``room_id`` is refused.
2. Otherwise, when ``room_id`` is supplied:
   - ``config.ROOMS_ENABLED`` is true;
   - ``room_id`` parses as a valid UUID;
   - the room exists in ``workspace_id`` with ``kind == 'room'`` and ``room_kind != 'product'``;
   - the driving human is an active member of that room (returning 404 ``ROOM_NOT_FOUND`` to avoid
     an intra-workspace room-existence oracle, matching PRD-289's 404-never-403 rule);
   - if the module's manifest declares a ``rooms`` socket, the room's ``room_kind`` matches one of its
     active stored room kinds (fail-closed if the rooms part was left out or unreadable).
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy.orm import Session

from config import config
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT
from services.module_host.records.access import FORBIDDEN, NOT_FOUND
from services.module_host.records.reach import RecordsProblem, Target
from services.module_host.room_kinds import rooms_parts, stored_room_kinds
from services.rooms.members import person_membership

UNPROCESSABLE = 422
ROOMS_OFF = "Rooms are not enabled on this install."
ROOM_TURN_MISMATCH = (
    "A record created inside a room belongs to that room; you cannot attach it to a different room."
)
BAD_ROOM_ID = "room_id must be a valid room UUID."
ROOM_NOT_FOUND = "Room not found in this workspace."
WRONG_ROOM_KIND = "That room's kind ({actual}) does not match {module}'s declared room kinds."
NO_ASKER = "No driving person is present to verify room membership."


def _parse_room_uuid(value: Any) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str) or not value.strip():
        raise RecordsProblem(UNPROCESSABLE, BAD_ROOM_ID)
    try:
        return uuid.UUID(value.strip())
    except ValueError as exc:
        raise RecordsProblem(UNPROCESSABLE, BAD_ROOM_ID) from exc


def _workspace_uuid(value: Any) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _same_room_id(requested_uuid: uuid.UUID, current_turn_room_id: str) -> bool:
    try:
        return str(requested_uuid) == str(uuid.UUID(str(current_turn_room_id).strip()))
    except ValueError:
        return str(requested_uuid) == str(current_turn_room_id).strip()


def _has_declared_rooms_socket(target: Target) -> bool:
    manifest = getattr(getattr(target, "state", None), "manifest", None)
    if manifest is None or not hasattr(manifest, "parts"):
        return False
    return bool(rooms_parts(manifest))


def verify_record_room_id(
    db: Session,
    workspace_id: Any,
    target: Target,
    *,
    user_id: Optional[int],
    requested_room_id: Any,
    current_turn_room_id: Optional[str],
) -> Optional[str]:
    """Return the server-verified room UUID string for ``Writer.room_id``, or None."""
    cleaned = requested_room_id.strip() if isinstance(requested_room_id, str) else requested_room_id
    has_request = cleaned not in (None, "")

    if current_turn_room_id is not None:
        if has_request:
            requested_uuid = _parse_room_uuid(cleaned)
            if not _same_room_id(requested_uuid, current_turn_room_id):
                raise RecordsProblem(FORBIDDEN, ROOM_TURN_MISMATCH)
        return str(current_turn_room_id)

    if not has_request:
        return None

    if not bool(getattr(config, "ROOMS_ENABLED", False)):
        raise RecordsProblem(FORBIDDEN, ROOMS_OFF)

    room_uuid = _parse_room_uuid(cleaned)
    if user_id is None or isinstance(user_id, bool):
        raise RecordsProblem(FORBIDDEN, NO_ASKER)

    ws_uuid = _workspace_uuid(workspace_id)
    room = (
        db.query(Chat)
        .filter(
            Chat.id == room_uuid,
            Chat.workspace_id == ws_uuid,
            Chat.kind == CHAT_KIND_ROOM,
            Chat.room_kind != ROOM_KIND_PRODUCT,
        )
        .first()
    )
    if room is None or person_membership(db, room.id, int(user_id)) is None:
        raise RecordsProblem(NOT_FOUND, ROOM_NOT_FOUND)

    left_out = tuple(part for part, _ in getattr(target.state, "left_out", ()))
    declared_kinds = stored_room_kinds(db, target.state.package, target.state.manifest, left_out=left_out)
    if declared_kinds or _has_declared_rooms_socket(target):
        allowed = {rk.kind for rk in declared_kinds}
        if room.room_kind not in allowed:
            raise RecordsProblem(
                UNPROCESSABLE,
                WRONG_ROOM_KIND.format(actual=room.room_kind, module=target.module_id),
            )

    return str(room.id)


__all__ = [
    "BAD_ROOM_ID",
    "ROOMS_OFF",
    "ROOM_NOT_FOUND",
    "ROOM_TURN_MISMATCH",
    "WRONG_ROOM_KIND",
    "verify_record_room_id",
]
