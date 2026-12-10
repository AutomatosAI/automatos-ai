"""A room kind's crew (PRD-297 Wave 3, §5.6, US-301, D2, D4).

| Route | Gate | |
|---|---|---|
| ``GET /api/rooms/kinds/{module_id}/{kind_name}/crew`` | ``members:read`` | current crew, suggested crew, and ``suggestion_changed`` |
| ``PUT /api/rooms/kinds/{module_id}/{kind_name}/crew`` | ``rooms:manage`` | set the workspace's crew; grants module access (D4) and optionally revokes removed agents |
| ``DELETE /api/rooms/kinds/{module_id}/{kind_name}/crew`` | ``rooms:manage`` | reset the workspace's crew to the module's suggested crew |

Every route: 404 while ``ROOMS_ENABLED`` is off; scoped to the caller's workspace; refused to a server key
or widget key (``the_person``).
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from api.rooms_common import refusal, rooms_enabled, the_person
from api.rooms_models import SetRoomKindCrewRequest
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.rooms.audit import RoomNotSaved
from services.rooms.crews import CrewRefused, get_kind_crew, reset_kind_crew, set_kind_crew
from services.rooms.kinds import KindRefused

MEMBERS_READ = "members:read"
MANAGE_ROOMS = "rooms:manage"

router = APIRouter(prefix="/api/rooms/kinds", tags=["Rooms"], dependencies=[Depends(rooms_enabled)])


@router.get("/{module_id}/{kind_name}/crew")
def read_room_kind_crew(
    module_id: str,
    kind_name: str,
    ctx: RequestContext = Depends(require_workspace_permission(MEMBERS_READ)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Read the effective crew and module suggestion for ``<module_id>/<kind_name>`` in this workspace."""
    the_person(db, ctx)
    try:
        return get_kind_crew(db, ctx.workspace_id, module_id, kind_name)
    except KindRefused as refused:
        raise refusal(refused) from None


@router.put("/{module_id}/{kind_name}/crew")
def update_room_kind_crew(
    module_id: str,
    kind_name: str,
    body: SetRoomKindCrewRequest,
    ctx: RequestContext = Depends(require_workspace_permission(MANAGE_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Set the workspace's crew for ``<module_id>/<kind_name>`` (D2/D4)."""
    actor_id = the_person(db, ctx)
    try:
        return set_kind_crew(
            db,
            ctx.workspace_id,
            module_id,
            kind_name,
            agent_ids=body.agent_ids,
            include_auto=body.include_auto,
            revoke_module_agent_ids=body.revoke_module_agent_ids,
            actor_user_id=actor_id,
        )
    except (KindRefused, CrewRefused, RoomNotSaved) as refused:
        raise refusal(refused) from None


@router.delete("/{module_id}/{kind_name}/crew")
def delete_room_kind_crew(
    module_id: str,
    kind_name: str,
    ctx: RequestContext = Depends(require_workspace_permission(MANAGE_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Reset the workspace's crew for ``<module_id>/<kind_name>`` back to the module's suggestion."""
    actor_id = the_person(db, ctx)
    try:
        return reset_kind_crew(db, ctx.workspace_id, module_id, kind_name, actor_user_id=actor_id)
    except (KindRefused, RoomNotSaved) as refused:
        raise refusal(refused) from None
