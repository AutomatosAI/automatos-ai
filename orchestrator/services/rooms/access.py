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

* **The product family** (``/api/product-rooms``, PRD-303). A product's server key opens only a product room
  (``room_kind`` = product) of its own workspace; any other room, and any room of another workspace, does
  not exist for it (404, never 403). A call made for an end user also names them, and they must be an
  active member of that room with their consent on record and no erase started; anyone else gets the
  same 404 (``product_room_for_end_user``). The people routes treat a product room as a room the caller
  is not in: it does not exist, except that a holder of ``rooms:manage`` may delete one
  (``room_for_manager(..., product_rooms_too=True)``, the delete route only).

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
from core.models.end_users import consent_record_id
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_PRODUCT, ChatMember
from core.security.surface import keyed_turn
from services.rooms.members import end_user_membership, person_membership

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


def room_for_manager(db: Any, ctx: Any, chat_id: Any, *, product_rooms_too: bool = False) -> ManagerAccess:
    """The room ``chat_id`` names, for a caller who may rename it, delete it or change its members: its
    room owner, or a holder of ``MANAGE_ROOMS`` (any room in the workspace, member or not).

    404 "Room not found" for anyone who may not open it (as ``room_for_member``, except that a holder of
    ``MANAGE_ROOMS`` need not be a member); 403 ``OWNER_ONLY`` for a member who is neither. A product room
    is found only with ``product_rooms_too`` (the delete route), and then only for a holder of
    ``MANAGE_ROOMS``: it has no person in it to own it (PRD-303 D10)."""
    user_id = _persons_id(db, ctx)
    workspace_id = getattr(ctx, "workspace_id", None)
    room = (_room_in_workspace(db, workspace_id, chat_id, product=None if product_rooms_too else False)
            if user_id is not None else None)
    if room is None or not workspace_permission_granted(db, ctx, ACTIVE_IN_WORKSPACE):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    if is_product_room(room):
        return _product_room_for_a_manager(db, ctx, room)
    member = person_membership(db, room.id, user_id)
    if member is not None and member.role == MEMBER_ROLE_OWNER:
        return ManagerAccess(room=room, member=member)
    if workspace_permission_granted(db, ctx, MANAGE_ROOMS):
        return ManagerAccess(room=room, member=member)
    if member is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=OWNER_ONLY)


def _product_room_for_a_manager(db: Any, ctx: Any, room: Chat) -> ManagerAccess:
    """A product room, from the people side: only a holder of ``MANAGE_ROOMS`` finds it, to delete it."""
    if workspace_permission_granted(db, ctx, MANAGE_ROOMS):
        return ManagerAccess(room=room, member=None)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)


# --------------------------------------------------------------------------- /api/product-rooms


def is_product_room(chat: Any) -> bool:
    """Whether ``chat`` is a product's room (PRD-303)."""
    return is_room(chat) and getattr(chat, "room_kind", None) == ROOM_KIND_PRODUCT


@dataclass(frozen=True)
class EndUserSeat:
    """A product room, and the end user a call is made for: their id as the product names them, their
    consent record's id and their active membership of the room (its display name)."""

    room: Chat
    end_user_id: str
    record_id: uuid.UUID
    member: ChatMember


def product_room_for_key(db: Any, ctx: Any, chat_id: Any) -> Chat:
    """The product room ``chat_id`` names in the server key's own workspace; 404 "Room not found" for any
    other caller, any room that is not a product room, and any room of another workspace."""
    room = None
    if ctx is not None and is_server_key(ctx):
        room = _room_in_workspace(db, getattr(ctx, "workspace_id", None), chat_id, product=True)
    if room is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    return room


def product_room_for_end_user(db: Any, ctx: Any, chat_id: Any, end_user_id: str) -> EndUserSeat:
    """The product room ``chat_id`` names, for a call the key makes for ``end_user_id``: they are an active
    member of it, their consent is on record and no erase of them has started. The same 404 as an unknown
    room otherwise, so a product's server that asks for the wrong person's room learns nothing."""
    room = product_room_for_key(db, ctx, chat_id)
    record = consent_record_id(db, room.workspace_id, end_user_id) if end_user_id else None
    member = end_user_membership(db, room.id, uuid.UUID(record)) if record is not None else None
    if member is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND)
    return EndUserSeat(room=room, end_user_id=end_user_id, record_id=uuid.UUID(record), member=member)


def _persons_id(db: Any, ctx: Any) -> Optional[int]:
    """The caller's ``users.id`` (as ``api.chat.get_user_id`` resolves it), or None for a caller that is
    no person: a server key, a widget key or a widget turn, a caller with no principal. Never the chat
    default user ``get_user_id`` falls back to."""
    if ctx is None or is_server_key(ctx) or keyed_turn() or getattr(ctx, "user", None) is None:
        return None
    return resolve_user_pk(db, ctx)


def _room_in_workspace(db: Any, workspace_id: Any, chat_id: Any, *,
                       product: Optional[bool] = False) -> Optional[Chat]:
    """The room ``chat_id`` names in this workspace; None for a malformed id, another workspace's chat, a
    chat that is not a room, or no workspace. ``product``: False, a room of the people routes only (a
    product room is none of theirs); True, a product room only; None, either."""
    try:
        wanted = chat_id if isinstance(chat_id, uuid.UUID) else uuid.UUID(str(chat_id))
        workspace = workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))
    except (TypeError, ValueError, AttributeError):
        return None
    query = db.query(Chat).filter(Chat.id == wanted, Chat.workspace_id == workspace, Chat.kind == CHAT_KIND_ROOM)
    if product is not None:
        kind_rule = Chat.room_kind == ROOM_KIND_PRODUCT
        query = query.filter(kind_rule if product else ~kind_rule)
    return query.first()


def people_room_in_workspace(db: Any, workspace_id: Any, chat_id: Any) -> Optional[Chat]:
    """The room ``chat_id`` names in this workspace, as the people routes know rooms: never a product's room, None for
    anything else. It says nothing of who may open it: the caller checks the person's membership."""
    return _room_in_workspace(db, workspace_id, chat_id)


__all__ = [
    "ACCESS_DENIED",
    "ACTIVE_IN_WORKSPACE",
    "CHAT_NOT_FOUND",
    "EndUserSeat",
    "MANAGE_ROOMS",
    "OWNER_ONLY",
    "ROOM_NOT_FOUND",
    "ManagerAccess",
    "RoomAccess",
    "caller_person_id",
    "is_product_room",
    "is_room",
    "people_room_in_workspace",
    "personal_chat",
    "personal_chat_or_none",
    "product_room_for_end_user",
    "product_room_for_key",
    "room_for_manager",
    "room_for_member",
    "room_open_to",
]
