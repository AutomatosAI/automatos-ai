"""Managing a room: its members, leaving, renaming and deleting (PRD-289 Wave 1, §5.2, US-103).

| Route | Who | |
|---|---|---|
| ``POST /api/rooms/{room_id}/members`` | the room's owner, or ``rooms:manage`` | add a person or an agent (201) |
| ``DELETE /api/rooms/{room_id}/members?type=&id=`` | the room's owner, or ``rooms:manage`` | remove one |
| ``POST /api/rooms/{room_id}/leave`` | a member | leave |
| ``PATCH /api/rooms/{room_id}`` | the room's owner, or ``rooms:manage`` | rename |
| ``DELETE /api/rooms/{room_id}`` | the room's owner, or ``rooms:manage`` | delete, with its messages |

Each is gated by ``rooms:read``, which every workspace role holds: who may manage a room is decided per
room (``services.rooms.access.room_for_manager``). A room's owner manages it whatever their workspace
role; a holder of ``rooms:manage`` manages any room of the workspace, member or not; a non-member without
it gets 404 "Room not found", and a member who is neither 403. Like every room route: 404 while
``ROOMS_ENABLED`` is off, and refused to a server key and a widget key.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from api.rooms_common import READ_ROOMS, my_role, refusal, rooms_enabled
from api.rooms_models import AddMemberRequest, MemberType, RenameRoomRequest
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.rooms import manage, reads
from services.rooms.access import caller_person_id, room_for_manager, room_for_member
from services.rooms.audit import RoomNotSaved
from services.rooms.eligibility import JoinRefused
from services.rooms.members import MemberRefused

router = APIRouter(prefix="/api/rooms", tags=["Rooms"], dependencies=[Depends(rooms_enabled)])

NOT_A_MEMBER = "Not a member of this room."


@router.post("/{room_id}/members", status_code=status.HTTP_201_CREATED)
def add_room_member(
    room_id: str,
    body: AddMemberRequest,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Add a person or an agent; the room as it is now. 422 (nothing written) for one who may not join or
    a room past a limit, 409 for one who is already a member."""
    managed = room_for_manager(db, ctx, room_id)
    actor = caller_person_id(db, ctx)
    try:
        manage.add_room_member(db, managed.room, actor_id=actor,
                               member=manage.NewMember(kind=body.type, id=body.id, role=body.role))
    except (JoinRefused, MemberRefused, RoomNotSaved) as refused:
        raise refusal(refused) from None
    return reads.room_detail(db, managed.room, my_role(db, managed.room, actor))


@router.delete("/{room_id}/members")
def remove_room_member(
    room_id: str,
    member_type: MemberType = Query(..., alias="type"),
    member_id: int = Query(..., alias="id", gt=0),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove a person or an agent; the room as it is now. 404 for one who is not a member."""
    managed = room_for_manager(db, ctx, room_id)
    actor = caller_person_id(db, ctx)
    try:
        departure = manage.remove_room_member(db, managed.room, actor_id=actor, kind=member_type, member_id=member_id)
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    if departure is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_A_MEMBER)
    return reads.room_detail(db, managed.room, my_role(db, managed.room, actor))


@router.post("/{room_id}/leave")
def leave_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The caller leaves the room. When they were its last owner and people remain, the longest-standing of
    them becomes its owner (``newOwnerUserId``)."""
    opened = room_for_member(db, ctx, room_id)
    try:
        departure = manage.leave_room(db, opened.room, user_id=opened.member.user_id)
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    return {"left": True, "newOwnerUserId": departure.new_owner_user_id if departure else None}


@router.patch("/{room_id}")
def rename_room(
    room_id: str,
    body: RenameRoomRequest,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Rename the room; the room as it is now."""
    managed = room_for_manager(db, ctx, room_id)
    try:
        manage.rename_room(db, managed.room, actor_id=caller_person_id(db, ctx), title=body.title)
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    return reads.room_detail(db, managed.room, managed.member.role if managed.member else None)


@router.delete("/{room_id}")
def delete_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete the room, with its messages and memberships."""
    managed = room_for_manager(db, ctx, room_id)
    room_key = str(managed.room.id)
    try:
        manage.delete_room(db, managed.room, actor_id=caller_person_id(db, ctx))
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    return {"deleted": True, "id": room_key}
