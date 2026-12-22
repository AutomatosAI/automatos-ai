"""PRD-299 wave 4: ``platform_get_mission`` with ``include_cost`` (``GET /api/missions/{mission_id}/cost``).

With ``include_cost`` true, the Mission's answer gains ``cost``: each step's tokens, their total, the estimated
cost and the rate it was priced at, as the cost route gives them (``services.mission_cost``). A Mission's spend
is the Missions category's, so a server key reads it under ``missions:read`` (``governance_key_view``). The
cost block never carries the Mission's budget or ceilings (the owner's settings). A public widget's visitor
view gains nothing: ``include_cost`` is not read on its turn.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

INCLUDE_COST = "include_cost"
COST_UNREAD = "The Mission's cost could not be read just now."


def _the_run(db: Any, workspace_id: Any, mission_id: Any) -> Optional[Any]:
    from core.models.orchestration import OrchestrationRun

    try:
        run_id = mission_id if isinstance(mission_id, UUID) else UUID(str(mission_id))
    except (TypeError, ValueError, AttributeError):
        return None
    return db.query(OrchestrationRun).filter(OrchestrationRun.id == run_id,
                                             OrchestrationRun.workspace_id == workspace_id).first()


def _cost(db: Any, workspace_id: Any, mission_id: Any) -> Dict[str, Any]:
    """The Mission's cost block, without its id (the Mission names it); a fixed sentence when it cannot be
    read (logged)."""
    from services.mission_cost import mission_cost

    try:
        run = _the_run(db, workspace_id, mission_id)
        if run is None:
            return {"error": COST_UNREAD}
        return {key: value for key, value in mission_cost(db, run).items() if key != "mission_id"}
    except Exception:  # noqa: BLE001 — logged; the Mission is answered without its cost
        logger.exception("[Missions] could not read the cost of mission %s", mission_id)
        return {"error": COST_UNREAD}


def with_its_cost(handler: Handler) -> Handler:
    """Wrap ``handlers_missions.get_mission``: the call's ``include_cost`` is taken off what the handler is
    given, and a Mission it found gains ``cost`` when it was asked for (never on a widget's turn)."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from modules.tools.discovery.handlers_missions import _seen_as_a_visitor

        params = params or {}
        asked = params.get(INCLUDE_COST) is True
        out = await handler(db, workspace_id, {k: v for k, v in params.items() if k != INCLUDE_COST})
        mission = out.get("mission") if isinstance(out, dict) and out.get("success") else None
        if not asked or not isinstance(mission, dict) or _seen_as_a_visitor():
            return out
        return {**out, "mission": {**mission, "cost": _cost(db, workspace_id, mission.get("id"))}}
    return wrapped


__all__ = ["COST_UNREAD", "INCLUDE_COST", "with_its_cost"]
