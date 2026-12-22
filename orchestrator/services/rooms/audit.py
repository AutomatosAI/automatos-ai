"""A room's changes in the workspace's audit log (PRD-289 Wave 1, US-110).

Making a room, adding a member, removing one, a member leaving, renaming and deleting each write one
``audit_logs`` row through ``AuditService`` (``core.workspaces.audit``): the person who acted, the action,
the room as the resource (``room``, its id and title), and in ``details`` who or which agent joined or
went. Never the text of a message.

``AuditService.save`` commits, so ``commit_audited`` is the change's own commit: the change and its row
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
ROOM_CREW_SET = "room:crew_set"
ROOM_CREW_RESET = "room:crew_reset"
ROOM_CREW_RESOURCE = "room_kind_crew"
# Work set from a room that runs later (services.rooms.schedules): never its prompt's text.
ROOM_SCHEDULE_SET = "room:schedule_set"
ROOM_SCHEDULE_CANCELLED = "room:schedule_cancelled"
ROOM_SCHEDULE_PAUSED = "room:schedule_paused"
ROOM_SCHEDULE_RESUMED = "room:schedule_resumed"
ROOM_WATCH_SET = "room:watch_set"
ROOM_WATCH_CANCELLED = "room:watch_cancelled"
# Agents ask agents (PRD-289 Wave 2, services.rooms.ask_store): ids only, never an ask's or a reply's text. The
# actor is the agent that asked or replied, or the server (``system``) for a refusal at delivery and a time-out.
ROOM_AGENT_ASKED = "room:agent_asked"
ROOM_AGENT_REPLIED = "room:agent_replied"
ROOM_ASK_REFUSED = "room:ask_refused"
ROOM_ASK_TIMED_OUT = "room:ask_timed_out"
ACTOR_AGENT = "agent"
ACTOR_SYSTEM = "system"
# PRD-303: a product's server key changes its rooms; the row names the key, never a person
# (``modules.tools.discovery.team_key_writes``' shape: ``actor_type`` api_key, ``asked_by`` sdk:<key id>).
ACTOR_KEY = "api_key"
KEY_PRINCIPAL = "sdk:{key_id}"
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
    entry = AuditService(db).save(
        workspace_id=str(room.workspace_id), user_id=actor_user_id, action=action,
        resource_type=ROOM_RESOURCE, resource_id=str(room.id), resource_name=room.title, details=dict(details),
    )
    if entry is None:
        raise RoomNotSaved(NOT_SAVED)


def commit_key_audited(db: Any, room: Any, *, api_key_id: Any, action: str, details: Mapping[str, Any]) -> None:
    """Write a product room change's audit row, made by a server key (PRD-303), and commit it with the change;
    ``RoomNotSaved`` when it failed (the change is rolled back with it). ``details`` hold ids only, never a
    display name or a message's text."""
    entry = AuditService(db).save(
        workspace_id=str(room.workspace_id), user_id=None, action=action, resource_type=ROOM_RESOURCE,
        resource_id=str(room.id), resource_name=room.title,
        details={**dict(details), "asked_by": KEY_PRINCIPAL.format(key_id=api_key_id)}, actor_type=ACTOR_KEY,
    )
    if entry is None:
        raise RoomNotSaved(NOT_SAVED)


def audited_unsaved(db: Any, room: Any, *, actor_type: str, action: str, details: Mapping[str, Any]) -> None:
    """Write an audit row with no person as its actor (an agent's, or the server's: ``actor_type``) in the
    caller's transaction, uncommitted (``services.rooms.one_transaction.HeldOpen``); ``RoomNotSaved`` when it
    could not be written (the caller's transaction is rolled back with it). ``details`` hold ids only."""
    from services.rooms.one_transaction import HeldOpen

    entry = AuditService(HeldOpen(db)).save(
        workspace_id=str(room.workspace_id), user_id=None, action=action, resource_type=ROOM_RESOURCE,
        resource_id=str(room.id), resource_name=room.title, details=dict(details), actor_type=actor_type,
    )
    if entry is None:
        raise RoomNotSaved(NOT_SAVED)


def commit_crew_audited(
    db: Any,
    *,
    workspace_id: Any,
    room_kind: str,
    label: str,
    actor_user_id: Optional[int],
    action: str,
    details: Mapping[str, Any],
) -> None:
    """Write a room-kind crew change's audit row and commit atomically; ``RoomNotSaved`` on failure."""
    entry = AuditService(db).save(
        workspace_id=str(workspace_id),
        user_id=actor_user_id,
        action=action,
        resource_type=ROOM_CREW_RESOURCE,
        resource_id=room_kind,
        resource_name=label,
        details=dict(details),
    )
    if entry is None:
        raise RoomNotSaved(NOT_SAVED)


__all__ = [
    "ACTOR_AGENT",
    "ACTOR_KEY",
    "ACTOR_SYSTEM",
    "NOT_SAVED",
    "ROOM_AGENT_ASKED",
    "ROOM_AGENT_REPLIED",
    "ROOM_ASK_REFUSED",
    "ROOM_ASK_TIMED_OUT",
    "ROOM_CREW_RESET",
    "ROOM_CREW_RESOURCE",
    "ROOM_CREW_SET",
    "audited_unsaved",
    "commit_crew_audited",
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
    "commit_key_audited",
    "member_detail",
]
