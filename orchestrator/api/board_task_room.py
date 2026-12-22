"""A room from a ticket (PRD-297 Wave 5, §5.8, US-501, D8).

``POST /api/v1/tasks/{task_id}/room`` opens a room of a chosen kind (core's ``channel`` or
``standup``, or any module room kind on in the workspace) from a board ticket, adds the kind's
crew, records the bidirectional link on the ticket and the room, and posts the ticket's title
and description as the caller's first message — quoted as data, never instructions.

Gate:
* 404 while ``ROOMS_ENABLED`` is off (``rooms_enabled``).
* A human user signed in to the ticket's workspace (``the_person`` — never a server key, widget
  key, or automated agent call; D8: "A person's button. Nothing opens a room for them").
* Requires ``rooms:create`` and ``missions:read`` in the ticket's workspace.
* Idempotent for the caller: if a room is already linked and the caller is an active member, returns
  that room (200, ``alreadyLinked: true``) without creating a duplicate; if linked to another user's
  room, returns 409 without leaking it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from api.rooms_common import CREATE_ROOMS, refusal, rooms_enabled, the_person
from api.rooms_models import MEMBERS_IN_ONE_REQUEST_MAX, TITLE_MAX, UNKNOWN_ROOM_KIND, _check_positive_ids
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.rooms import CORE_ROOM_KINDS, ROOM_KIND_CHANNEL
from services.module_host.room_kinds import split_kind
from services.rooms import reads
from services.rooms.audit import RoomNotSaved
from services.rooms.eligibility import JoinRefused
from services.rooms.kinds import KindRefused
from services.rooms.members import MemberRefused
from services.rooms.messages import RoomMessageRefused
from services.rooms.ticket_rooms import TicketAlreadyHasRoom, TicketNotFound, open_room_from_ticket

READ_TICKETS = "missions:read"
CANNOT_READ_TICKET = "You do not have permission to read tickets in this workspace."

router = APIRouter(prefix="/api/v1/tasks", tags=["board-tasks"], dependencies=[Depends(rooms_enabled)])


class OpenTicketRoomRequest(BaseModel):
    """``POST /api/v1/tasks/{task_id}/room``."""

    model_config = ConfigDict(extra="forbid")

    room_kind: str = Field(ROOM_KIND_CHANNEL, validation_alias=AliasChoices("roomKind", "room_kind"))
    title: Optional[str] = Field(None, max_length=TITLE_MAX)
    agent_ids: Optional[List[int]] = Field(
        None, validation_alias=AliasChoices("agentIds", "agent_ids"), max_length=MEMBERS_IN_ONE_REQUEST_MAX
    )
    include_auto: Optional[bool] = Field(None, validation_alias=AliasChoices("includeAuto", "include_auto"))

    @field_validator("room_kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        if value not in CORE_ROOM_KINDS and split_kind(value) is None:
            raise ValueError(UNKNOWN_ROOM_KIND)
        return value

    @field_validator("agent_ids")
    @classmethod
    def _valid_agent_ids(cls, value: Optional[List[int]]) -> Optional[List[int]]:
        return _check_positive_ids(value)


@router.post("/{task_id}/room", status_code=status.HTTP_201_CREATED)
def open_ticket_room(
    task_id: int,
    body: OpenTicketRoomRequest,
    response: Response,
    ctx: RequestContext = Depends(require_workspace_permission(CREATE_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Open a room of ``body.room_kind`` from ``task_id`` as the signed-in person (PRD-297 US-501)."""
    creator = the_person(db, ctx)
    if not workspace_permission_granted(db, ctx, READ_TICKETS):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=CANNOT_READ_TICKET)
    try:
        opened = open_room_from_ticket(
            db,
            workspace_id=ctx.workspace_id,
            creator_id=creator,
            task_id=task_id,
            room_kind=body.room_kind,
            title=body.title,
            agent_ids=body.agent_ids,
            include_auto=body.include_auto,
        )
    except TicketNotFound as missing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(missing)) from None
    except TicketAlreadyHasRoom as conflict:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(conflict)) from None
    except (JoinRefused, MemberRefused, RoomNotSaved, KindRefused, RoomMessageRefused) as refused:
        raise refusal(refused) from None
    if opened.already_linked:
        response.status_code = status.HTTP_200_OK
    detail = reads.room_detail(db, opened.room, opened.my_role, opened.my_muted)
    return {
        **detail,
        "leftOut": [item.view() for item in opened.left_out],
        "alreadyLinked": opened.already_linked,
    }


__all__ = ["CANNOT_READ_TICKET", "OpenTicketRoomRequest", "READ_TICKETS", "open_ticket_room", "router"]
