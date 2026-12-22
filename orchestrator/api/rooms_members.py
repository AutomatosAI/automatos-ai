"""Managing a room: its members, leaving, renaming and deleting (PRD-289 Wave 1, §5.2, US-103).

| Route | Who | |
|---|---|---|
| ``POST /api/rooms/{room_id}/members`` | the room's owner, or ``rooms:manage`` | add a person or an agent (201) |
| ``DELETE /api/rooms/{room_id}/members?type=&id=`` | the room's owner, or ``rooms:manage`` | remove one |
| ``POST /api/rooms/{room_id}/leave`` | a member | leave |
| ``POST /api/rooms/{room_id}/mute`` | a member | mute the room for themselves: no push when mentioned |
| ``DELETE /api/rooms/{room_id}/mute`` | a member | unmute it |
| ``PATCH /api/rooms/{room_id}`` | the room's owner, or ``rooms:manage`` | rename |
| ``DELETE /api/rooms/{room_id}`` | the room's owner, or ``rooms:manage`` | delete, with its messages |

Each is gated by ``rooms:read``, which every workspace role holds: who may manage a room is decided per
room (``services.rooms.access.room_for_manager``). A room's owner manages it whatever their workspace
role; a holder of ``rooms:manage`` manages any room of the workspace, member or not; a non-member without
it gets 404 "Room not found", and a member who is neither 403. Like every room route: 404 while
``ROOMS_ENABLED`` is off, and refused to a server key and a widget key.

Muting (PRD-289 Wave 4, D12) sets the caller's own membership only, answers ``{"muted": bool}`` and is
idempotent; a non-member gets 404 "Room not found", as for a room that does not exist.

Reading a room always needs membership. Adding, removing and renaming answer a member with the room as it
is now (its title and roster); a holder of ``rooms:manage`` who is not a member gets the same status with
only the room's id and what the call changed (``member``, ``removed`` or ``title``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from api.rooms_common import READ_ROOMS, my_membership, refusal, rooms_enabled
from api.rooms_models import AddMemberRequest, MemberType, RenameRoomRequest
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.rooms import ChatMember
from services.rooms import manage, reads
from services.rooms.access import caller_person_id, room_for_manager, room_for_member
from services.rooms.audit import RoomNotSaved
from services.rooms.eligibility import JoinRefused
from services.rooms.members import MemberRefused, set_muted

router = APIRouter(prefix="/api/rooms", tags=["Rooms"], dependencies=[Depends(rooms_enabled)])

NOT_A_MEMBER = "Not a member of this room."
MEMBER_ID_MAX = 2**31 - 1  # users.id and agents.id are INTEGER


def _answer(db: Session, room: Any, member: Optional[ChatMember], changed: Dict[str, Any]) -> Dict[str, Any]:
    """The room as it is now to a member (``member``, their membership); to a manager who is none, its id and
    what changed."""
    if member is None:
        return {"id": str(room.id), **changed}
    return reads.room_detail(db, room, member.role, member.muted)


@router.post("/{room_id}/members", status_code=status.HTTP_201_CREATED)
def add_room_member(
    room_id: str,
    body: AddMemberRequest,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Add a person or an agent; the room as it is now (``_answer``). 422 (nothing written) for one who may not join or
    a room past a limit, 409 for one who is already a member."""
    managed = room_for_manager(db, ctx, room_id)
    actor = caller_person_id(db, ctx)
    try:
        manage.add_room_member(db, managed.room, actor_id=actor,
                               member=manage.NewMember(kind=body.type, id=body.id, role=body.role))
    except (JoinRefused, MemberRefused, RoomNotSaved) as refused:
        raise refusal(refused) from None
    added = {"type": body.type, "id": body.id, "role": body.role}
    return _answer(db, managed.room, my_membership(db, managed.room, actor), {"member": added})


@router.delete("/{room_id}/members")
def remove_room_member(
    room_id: str,
    member_type: MemberType = Query(..., alias="type"),
    member_id: int = Query(..., alias="id", gt=0, le=MEMBER_ID_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove a person or an agent; the room as it is now (``_answer``). 404 for one who is not a member."""
    managed = room_for_manager(db, ctx, room_id)
    actor = caller_person_id(db, ctx)
    try:
        departure = manage.remove_room_member(db, managed.room, actor_id=actor, kind=member_type, member_id=member_id)
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    if departure is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_A_MEMBER)
    removed = {"type": member_type, "id": member_id}
    return _answer(db, managed.room, my_membership(db, managed.room, actor), {"removed": removed})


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


def _set_mute(db: Session, ctx: RequestContext, room_id: str, muted: bool) -> Dict[str, bool]:
    """Set the caller's own membership of the room muted or not; 404 for a non-member."""
    opened = room_for_member(db, ctx, room_id)
    now = set_muted(db, opened.member, muted)
    db.commit()
    return {"muted": now}


@router.post("/{room_id}/mute")
def mute_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, bool]:
    """Mute the room for the caller: a mention of them in it sends no push. Muting it again changes nothing."""
    return _set_mute(db, ctx, room_id, True)


@router.delete("/{room_id}/mute")
def unmute_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, bool]:
    """Unmute the room for the caller. Unmuting a room that is not muted changes nothing."""
    return _set_mute(db, ctx, room_id, False)


@router.patch("/{room_id}")
def rename_room(
    room_id: str,
    body: RenameRoomRequest,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Rename the room; the room as it is now (``_answer``)."""
    managed = room_for_manager(db, ctx, room_id)
    try:
        manage.rename_room(db, managed.room, actor_id=caller_person_id(db, ctx), title=body.title)
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    return _answer(db, managed.room, managed.member, {"title": managed.room.title})


@router.delete("/{room_id}")
def delete_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Delete the room, with its messages and memberships. A holder of ``rooms:manage`` may delete a product room
    too (PRD-303 D10): it is listed nowhere in Studio, and has no person in it to own it."""
    managed = room_for_manager(db, ctx, room_id, product_rooms_too=True)
    room_key = str(managed.room.id)
    try:
        manage.delete_room(db, managed.room, actor_id=caller_person_id(db, ctx))
    except RoomNotSaved as failed:
        raise refusal(failed) from None
    return {"deleted": True, "id": room_key}
