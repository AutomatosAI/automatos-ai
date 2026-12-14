"""A product's rooms: its end users and its lean agents in one chat (PRD-303 §5.1 to §5.3, US-C1).

Routes for a product's backend only, each on its server key with a key scope (``server_key_only``, PRD-299's
gate): a publishable key, a person's session and the environment's API key are refused. Reading and posting for
an end user are ``api/product_rooms_posts.py``. The request bodies are ``api/product_rooms_models.py``; what each
route answers is ``services.rooms.product_views``.

| Route | Key scope | |
|---|---|---|
| ``POST /api/product-rooms`` | ``rooms:manage`` | make a product room with a title and its first members (201) |
| ``GET /api/product-rooms/{room_id}`` | ``rooms:read`` | the room and its members |
| ``POST /api/product-rooms/{room_id}/members`` | ``rooms:manage`` | add an end user (with a display name) or a lean agent (201) |
| ``DELETE /api/product-rooms/{room_id}/members?type=&id=`` | ``rooms:manage`` | remove one; an end user's display name goes with them |
| ``PATCH /api/product-rooms/{room_id}/members`` | ``rooms:manage`` | change an end user's display name |
| ``DELETE /api/product-rooms/{room_id}`` | ``rooms:manage`` | delete the room, its messages and its memberships |

Every route: 404 unless ``ROOMS_ENABLED`` and ``PRODUCTS_ENABLED`` are both on. A room is looked up in the key's
own workspace and only when it is a product room (``services.rooms.access.product_room_for_key``): any other room,
a room of the workspace's people included, is 404 "Room not found", never 403. An end user with no consent on
record, or whose erase has started, is 409; a member listed twice, an agent that is not a lean agent of the
workspace, a room past ``ROOM_MAX_MEMBERS`` or ``ROOM_MAX_AGENT_MEMBERS``, and two end users given one display name
in one request are 422; a member already in the room is 409, and so is a display name another active member of the
room holds, on an add and on a rename (compared after NFC and case folding). A change whose audit row could not be
written is rolled back whole: 503, try again.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from api.chat_server_key import service_user_for
from api.product_rooms_models import CreateProductRoomRequest, ProductMember, ProductMemberRef, RenameMemberRequest
from api.rooms_common import product_rooms_enabled, refusal
from api.rooms_turns import turn_in_flight
from core.auth.dependencies import RequestContext
from core.auth.scopes import ROOMS_MANAGE, ROOMS_POST, ROOMS_READ
from core.auth.server_key_gate import server_key_only
from core.database.database import get_db
from core.models.core import Agent
from core.models.end_users import EndUser
from core.models.rooms import MENTION_AGENT
from services.rooms.access import product_room_for_key
from services.rooms.audit import RoomNotSaved
from services.rooms.members import ALREADY_A_MEMBER
from services.rooms.product_rooms import (
    CONFLICT, ProductRoomRefused, add_product_member, agent_join, create_product_room,
    delete_product_room, end_user_join, remove_product_member, rename_end_user,
)
from services.rooms.product_views import member_ref, room_ref

router = APIRouter(prefix="/api/product-rooms", tags=["Product rooms"], dependencies=[Depends(product_rooms_enabled)])

# One dependency object per scope, shared by both routers of the family (``api/product_rooms_posts.py``), so a
# test stands in for each once (``app.dependency_overrides``).
READ_KEY = server_key_only(ROOMS_READ)
POST_KEY = server_key_only(ROOMS_POST)
MANAGE_KEY = server_key_only(ROOMS_MANAGE)
NOT_A_MEMBER = "Not a member of this room."


def product_refusal(refused: Exception) -> HTTPException:
    """A product room's refusal: 409 for an end user with no consent on record, for a member already in the room
    and for a display name another member holds, 503 for a change that could not be saved, 422 for anything else
    (``rooms_common.refusal``)."""
    if isinstance(refused, ProductRoomRefused) and refused.kind == CONFLICT:
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(refused))
    if isinstance(refused, RoomNotSaved) or str(refused) == ALREADY_A_MEMBER:
        return refusal(refused)
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(refused))


def _join(db: Session, workspace_id: Any, member: ProductMember) -> Any:
    if member.type == MENTION_AGENT:
        return agent_join(db, workspace_id, uuid.UUID(member.id))
    return end_user_join(db, workspace_id, member.id, member.name or "")


def _joins(db: Session, workspace_id: Any, members: List[ProductMember]) -> List[Any]:
    return [_join(db, workspace_id, member) for member in members]


def _not_a_member() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_A_MEMBER)


@router.post("", status_code=status.HTTP_201_CREATED)
def create_room(
    body: CreateProductRoomRequest,
    ctx: RequestContext = Depends(MANAGE_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Make a product room in the key's workspace, with its first members; the room, as ``GET`` answers it."""
    try:
        joins = _joins(db, ctx.workspace_id, body.members)
        creator = service_user_for(db, ctx.api_key_id)
        room = create_product_room(db, workspace_id=ctx.workspace_id, creator_id=creator, api_key_id=ctx.api_key_id,
                                   title=body.title, joins=joins)
    except (ProductRoomRefused, RoomNotSaved) as refused:
        raise product_refusal(refused) from None
    return room_ref(db, room)


@router.get("/{room_id}")
def get_room(
    room_id: str,
    ctx: RequestContext = Depends(READ_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The product room, its members, and whether an agent's turn runs in it now."""
    room = product_room_for_key(db, ctx, room_id)
    return {**room_ref(db, room), "turnInFlight": turn_in_flight(str(room.id))}


@router.post("/{room_id}/members", status_code=status.HTTP_201_CREATED)
def add_member(
    room_id: str,
    body: ProductMember,
    ctx: RequestContext = Depends(MANAGE_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Add an end user, with their display name, or a lean agent of the workspace; the member as the room shows
    them."""
    room = product_room_for_key(db, ctx, room_id)
    try:
        row = add_product_member(db, room, api_key_id=ctx.api_key_id, join=_join(db, ctx.workspace_id, body))
    except (ProductRoomRefused, RoomNotSaved) as refused:
        raise product_refusal(refused) from None
    return member_ref(db, room, row)


def _record_of(db: Session, workspace_id: Any, end_user_id: str) -> Any:
    """The end user's consent record id in the workspace, erasing or not (a removal needs no consent); None when
    the workspace has none of theirs."""
    return db.query(EndUser.id).filter(EndUser.workspace_id == workspace_id, EndUser.end_user_id == end_user_id).scalar()


def _removed(db: Session, room: Any, ctx: RequestContext, member: ProductMemberRef) -> Any:
    if member.type == MENTION_AGENT:
        agent_id = db.query(Agent.id).filter(Agent.public_id == uuid.UUID(member.id),
                                             Agent.workspace_id == room.workspace_id).scalar()
        if agent_id is None:
            return None
        return remove_product_member(db, room, api_key_id=ctx.api_key_id, agent_id=int(agent_id))
    record = _record_of(db, room.workspace_id, member.id)
    if record is None:
        return None
    return remove_product_member(db, room, api_key_id=ctx.api_key_id, record_id=record)


@router.delete("/{room_id}/members")
def remove_member(
    room_id: str,
    member_type: str = Query(..., alias="type"),
    member_id: str = Query(..., alias="id"),
    ctx: RequestContext = Depends(MANAGE_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove an end user (by end-user id) or an agent (by public id) from the room; 404 for one who is not an
    active member of it. An end user's display name goes with their membership."""
    room = product_room_for_key(db, ctx, room_id)
    try:
        member = ProductMemberRef(type=member_type, id=member_id)
    except ValidationError as refused:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=refused.errors()[0]["msg"]) from None
    try:
        row = _removed(db, room, ctx, member)
    except RoomNotSaved as refused:
        raise product_refusal(refused) from None
    if row is None:
        raise _not_a_member()
    return {"removed": True, "type": member.type, "id": member.id}


@router.patch("/{room_id}/members")
def rename_member(
    room_id: str,
    body: RenameMemberRequest,
    ctx: RequestContext = Depends(MANAGE_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Change an end user's display name in the room; 404 for one who is not an active member of it."""
    room = product_room_for_key(db, ctx, room_id)
    record = _record_of(db, room.workspace_id, body.endUserId)
    try:
        row = (rename_end_user(db, room, api_key_id=ctx.api_key_id, record_id=record, display_name=body.name)
               if record is not None else None)
    except (ProductRoomRefused, RoomNotSaved) as refused:
        raise product_refusal(refused) from None
    if row is None:
        raise _not_a_member()
    return member_ref(db, room, row)


@router.delete("/{room_id}")
def delete_room(
    room_id: str,
    ctx: RequestContext = Depends(MANAGE_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete the product room, with its messages and memberships."""
    room = product_room_for_key(db, ctx, room_id)
    room_key = str(room.id)
    try:
        delete_product_room(db, room, api_key_id=ctx.api_key_id)
    except RoomNotSaved as refused:
        raise product_refusal(refused) from None
    return {"deleted": True, "id": room_key}


__all__ = ["MANAGE_KEY", "NOT_A_MEMBER", "POST_KEY", "READ_KEY", "product_refusal", "router"]
