"""A room's changes in the workspace's audit log (PRD-289 Wave 1, US-110).

Making a room, adding a member, removing one, a member leaving, renaming and deleting each write one
``audit_logs`` row through ``AuditService`` (``core.workspaces.audit``): the person who acted, the action,
the room as the resource (``room``, its id and title), and in ``details`` who or which agent joined or
went. Never the text of a message.

``AuditService.log`` commits, so ``commit_audited`` is the change's own commit: the change and its row
are saved together or neither is. When the log could not be written it has rolled the change back, and
``RoomNotSaved`` says so.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from core.workspaces.audit import AuditService

ROOM_CREATED = "room:created"
ROOM_MEMBER_ADDED = "room:member_added"
ROOM_MEMBER_REMOVED = "room:member_removed"
ROOM_MEMBER_LEFT = "room:member_left"
ROOM_RENAMED = "room:renamed"
ROOM_DELETED = "room:deleted"
# Work set from a room that runs later (services.rooms.schedules): never its prompt's text.
ROOM_SCHEDULE_SET = "room:schedule_set"
ROOM_SCHEDULE_CANCELLED = "room:schedule_cancelled"
ROOM_SCHEDULE_PAUSED = "room:schedule_paused"
ROOM_SCHEDULE_RESUMED = "room:schedule_resumed"
ROOM_WATCH_SET = "room:watch_set"
ROOM_WATCH_CANCELLED = "room:watch_cancelled"
ROOM_RESOURCE = "room"
NOT_SAVED = "That change to the room could not be saved. Try again."


class RoomNotSaved(RuntimeError):
    """A room change rolled back because its audit row could not be written."""


def member_detail(kind: str, member_id: int, role: Optional[str] = None) -> Dict[str, Any]:
    """Who joined or went: ``{type, id}``, with the room role they joined in."""
    detail: Dict[str, Any] = {"type": kind, "id": member_id}
    return {**detail, "role": role} if role is not None else detail


def commit_audited(db: Any, room: Any, *, actor_user_id: Optional[int], action: str,
                   details: Mapping[str, Any]) -> None:
    """Write the room change's audit row and commit it with the change; ``RoomNotSaved`` when it failed
    (the change is rolled back with it)."""
    entry = AuditService(db).log(
        workspace_id=str(room.workspace_id), user_id=actor_user_id, action=action,
        resource_type=ROOM_RESOURCE, resource_id=str(room.id), resource_name=room.title, details=dict(details),
    )
    if entry is None:
        raise RoomNotSaved(NOT_SAVED)


__all__ = [
    "NOT_SAVED",
    "ROOM_CREATED",
    "ROOM_DELETED",
    "ROOM_MEMBER_ADDED",
    "ROOM_MEMBER_LEFT",
    "ROOM_MEMBER_REMOVED",
    "ROOM_RENAMED",
    "ROOM_RESOURCE",
    "ROOM_SCHEDULE_CANCELLED",
    "ROOM_SCHEDULE_PAUSED",
    "ROOM_SCHEDULE_RESUMED",
    "ROOM_SCHEDULE_SET",
    "ROOM_WATCH_CANCELLED",
    "ROOM_WATCH_SET",
    "RoomNotSaved",
    "commit_audited",
    "member_detail",
]
