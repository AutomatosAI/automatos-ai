"""One place decides who may open a chat (PRD-289 Wave 1, §5.2, US-102).

Two route families, two rules, and no route compares ``chats.user_id`` itself:

* **The personal family** (``/api/chat``). A personal chat (``user``, ``auto``) is its owner's, as
  it always was: a chat that does not exist is a 404 "Chat not found" where the route answers one, and
  someone else's is a 403 "Access denied". **A room is, on every ``/api/chat`` route, an id that does
  not exist**, for everyone, its creator and its members included: a 404 where an unknown id is one,
  and a new personal chat where an unknown id opens one (``POST /api/chat``). So no turn ever runs in
  a room through ``/api/chat``, and the answer tells a non-member nothing. ``chats.user_id`` holds a
  room's creator, and is never read as access to it.
* **The room family** (``/api/rooms``). A room is open to a person with an ACTIVE ``chat_members`` row
  in it who is still an active member of the room's workspace. Anyone else is told it does not exist
  (404 "Room not found", never 403), so a room's existence never leaks: a chat that is not in the
  caller's workspace or is not a room, a member who left, a person no longer active in the workspace,
  a server key and a widget key. **Managing a room** (rename, delete, its members:
  ``room_for_manager``) is for its room owner, or for a holder of ``rooms:manage``, who may manage any
  room of the workspace without being a member; a member who is neither gets 403.

"Active in the workspace" is the permission gate's own read (``core.auth.workspace_permission``): the
gate granting ``members:read``, which every workspace role holds. So every lane answers as the gate
does: Clerk, a paired device and a signed-in session by the person's member row, else the workspace's
legacy owner; the local edition's operator (anonymous, owner of their workspace) with no member row;
the platform super admin, as the gate's one bypass; an SDK key never.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import HTTPException, status

from core.auth.principal import resolve_user_pk
from core.auth.server_key_gate import is_server_key
from core.auth.workspace_permission import workspace_permission_granted
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ChatMember
from core.security.surface import widget_turn
from services.rooms.members import person_membership

CHAT_NOT_FOUND = "Chat not found"
ACCESS_DENIED = "Access denied"
ROOM_NOT_FOUND = "Room not found"
# Every workspace role holds it (modules.policy.roles.ROLE_PERMISSIONS), so the gate granting it means
# the caller is an active member of the workspace, through whichever lane signed them in.
ACTIVE_IN_WORKSPACE = "members:read"
# The override: rename, delete and change the members of any room in the workspace (modules.policy.roles).
MANAGE_ROOMS = "rooms:manage"
OWNER_ONLY = "Only this room's owner, or someone who manages rooms, can do that."


def is_room(chat: Any) -> bool:
    """Whether ``chat`` is a room."""
    return getattr(chat, "kind", None) == CHAT_KIND_ROOM


# --------------------------------------------------------------------------- /api/chat


def personal_chat_or_none(chat: Optional[Any], user_id: int) -> Optional[Any]:
    """The caller's own personal chat; None for a chat that does not exist or is a room (a room is no
    chat on ``/api/chat``, for anyone); 403 "Access denied" for someone else's personal chat."""
    if chat is None or is_room(chat):
        return None
    if chat.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ACCESS_DENIED)
    return chat


def personal_chat(chat: Optional[Any], user_id: int) -> Any:
    """The caller's own personal chat: 404 "Chat not found" for one that does not exist or is a room,
    403 "Access denied" for someone else's."""
    found = personal_chat_or_none(chat, user_id)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=CHAT_NOT_FOUND)
    return found


# --------------------------------------------------------------------------- /api/rooms


@dataclass(frozen=True)
class RoomAccess:
    """A room the caller may open, and the caller's active membership of it (its ``role``)."""

    room: Chat
    member: ChatMember


def room_open_to(db: Any, ctx: Any, chat_id: Any) -> Optional[RoomAccess]:
    """The room ``chat_id`` names and the caller's active membership, when the caller may open it: the room is in
    the caller's workspace, the caller is a person with an active membership of it, and that person is still an
    active member of the workspace. None otherwise (a described page's room button asks it, PRD-290 §5.6)."""
    user_id = _persons_id(db, ctx)
    room = _room_in_workspace(db, getattr(ctx, "workspace_id", None), chat_id) if user_id is not None else None
    member = person_membership(db, room.id, user_id) if room is not None else None
    if member is None or not workspace_permission_granted(db, ctx, ACTIVE_IN_WORKSPACE):
        return None
    return RoomAccess(room=room, member=member)


def room_for_member(db: Any, ctx: Any, chat_id: Any) -> RoomAccess:
    """The room ``chat_id`` names and the caller's active membership (``room_open_to``); 404 "Room not found"
    when the caller may not open it."""
    opened = room_open_to(db, ctx, chat_id)
    if opened is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    return opened


@dataclass(frozen=True)
class ManagerAccess:
    """A room the caller may manage, and the caller's active membership of it (None for a holder of
    ``rooms:manage`` who is not a member)."""

    room: Chat
    member: Optional[ChatMember]


def caller_person_id(db: Any, ctx: Any) -> Optional[int]:
    """The caller's ``users.id`` when the caller is a person; None for a server key, a widget key or a
    widget turn, or a caller with no principal. The routes that open no room by id (make a room, list
    the caller's rooms, search them) refuse a caller this answers None for."""
    return _persons_id(db, ctx)


def room_for_manager(db: Any, ctx: Any, chat_id: Any) -> ManagerAccess:
    """The room ``chat_id`` names, for a caller who may rename it, delete it or change its members: its
    room owner, or a holder of ``MANAGE_ROOMS`` (any room in the workspace, member or not).

    404 "Room not found" for anyone who may not open it (as ``room_for_member``, except that a holder of
    ``MANAGE_ROOMS`` need not be a member); 403 ``OWNER_ONLY`` for a member who is neither."""
    user_id = _persons_id(db, ctx)
    room = _room_in_workspace(db, getattr(ctx, "workspace_id", None), chat_id) if user_id is not None else None
    if room is None or not workspace_permission_granted(db, ctx, ACTIVE_IN_WORKSPACE):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    member = person_membership(db, room.id, user_id)
    if member is not None and member.role == MEMBER_ROLE_OWNER:
        return ManagerAccess(room=room, member=member)
    if workspace_permission_granted(db, ctx, MANAGE_ROOMS):
        return ManagerAccess(room=room, member=member)
    if member is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=OWNER_ONLY)


def _persons_id(db: Any, ctx: Any) -> Optional[int]:
    """The caller's ``users.id`` (as ``api.chat.get_user_id`` resolves it), or None for a caller that is
    no person: a server key, a widget key or a widget turn, a caller with no principal. Never the chat
    default user ``get_user_id`` falls back to."""
    if ctx is None or is_server_key(ctx) or widget_turn() or getattr(ctx, "user", None) is None:
        return None
    return resolve_user_pk(db, ctx)


def _room_in_workspace(db: Any, workspace_id: Any, chat_id: Any) -> Optional[Chat]:
    """The room ``chat_id`` names in this workspace; None for a malformed id, another workspace's chat, a
    chat that is not a room, or no workspace."""
    try:
        wanted = chat_id if isinstance(chat_id, uuid.UUID) else uuid.UUID(str(chat_id))
        workspace = workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))
    except (TypeError, ValueError, AttributeError):
        return None
    return db.query(Chat).filter(
        Chat.id == wanted, Chat.workspace_id == workspace, Chat.kind == CHAT_KIND_ROOM,
    ).first()


__all__ = [
    "ACCESS_DENIED",
    "ACTIVE_IN_WORKSPACE",
    "CHAT_NOT_FOUND",
    "MANAGE_ROOMS",
    "OWNER_ONLY",
    "ROOM_NOT_FOUND",
    "ManagerAccess",
    "RoomAccess",
    "caller_person_id",
    "is_room",
    "personal_chat",
    "personal_chat_or_none",
    "room_for_manager",
    "room_for_member",
    "room_open_to",
]
