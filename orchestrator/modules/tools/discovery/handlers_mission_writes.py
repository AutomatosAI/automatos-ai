"""PRD-299 wave 4: two Mission writes as actions, each calling what its REST route calls.

- ``platform_delete_mission``: ``DELETE /api/missions/{mission_id}`` (``services.mission_delete``). A finished
  Mission (completed, failed or cancelled) is deleted with its steps, events and linked board cards. The
  registry asks for confirmation, so a person confirms every call. A server key's call meets its rule first
  (``mission_key_deletes``).
- ``platform_import_mission_plan``: ``POST /api/missions/import-plan``
  (``CoordinatorService.import_plan``). The plan's steps and dependencies are kept as sent, the planner is not
  run, and the Mission waits for a person's approval. Off a key's turn the Mission narrates into the chat it was
  made from, as a person's chat Mission does (``handlers_missions._narration_origin``); a key's call carries no
  chat, and its Mission is recorded as the key's (``mission_import_key_writes``).

Neither changes a Mission on a public widget's turn (``handlers_missions._widget_cannot_change``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.mission_import_key_writes import HANDLER_FAILED, a_keys_plan_import, as_the_keys_import
from modules.tools.discovery.mission_key_deletes import a_keys_mission_delete
from modules.tools.discovery.mission_refs import DECIDES, takes_card_numbers

logger = logging.getLogger(__name__)

DELETED = "Mission {mission_id} deleted, with its {cards} board cards."
DELETE_FAILED = "The Mission could not be deleted just now. Try again later."
GOAL_REQUIRED = "goal is required"
PLAN_REQUIRED = "plan is required: an object holding tasks, each with a title"
GOAL_SHOWN = 200


@a_keys_mission_delete  # PRD-299 wave 4: a server key's delete meets its rule first (mission_key_deletes)
@takes_card_numbers(DECIDES)  # F241: a mission's card number is its mission
async def delete_mission(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete a finished Mission with its steps, events and linked board cards:
    ``{success, mission_id, cards_deleted, message}``."""
    from modules.tools.discovery.handlers_missions import _resolve_run, _widget_cannot_change
    from services.mission_delete import delete_finished_mission

    refused = _widget_cannot_change()
    if refused:
        return refused
    run, err = _resolve_run(db, workspace_id, params)
    if err:
        return err
    try:
        deleted = delete_finished_mission(db, workspace_id, run.id)
        if not deleted["success"]:
            return {"success": False, "error": deleted["error"]}
        db.commit()
    except Exception:  # noqa: BLE001 — logged; the caller is told it was not deleted
        db.rollback()
        logger.exception("[Missions] delete of mission %s failed", run.id)
        return {"success": False, "error": DELETE_FAILED}
    return {"success": True, "mission_id": deleted["mission_id"], "cards_deleted": deleted["cards_deleted"],
            "message": DELETED.format(mission_id=deleted["mission_id"], cards=deleted["cards_deleted"])}


def _import_config(params: Dict[str, Any]) -> Dict[str, Any]:
    """The new Mission's config: the caller's, without a narration origin it names; off a server key's turn,
    the server's own origin (the chat the call was made in), as ``POST /api/missions`` sets it."""
    from modules.tools.discovery.handlers_missions import _a_server_keys_turn, _narration_origin
    from services.chat_messenger import strip_caller_narration_origin

    config = strip_caller_narration_origin(params.get("config"))
    return config if _a_server_keys_turn() else {**config, **_narration_origin(params)}


def _steps(db: Session, run: Any) -> List[Dict[str, Any]]:
    """The new Mission's steps, in order: id, title, state, agent role, place in the plan."""
    from core.models.orchestration import OrchestrationTask

    rows = (db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id)
            .order_by(OrchestrationTask.sequence_number).all())
    return [{"id": step.id, "title": step.title, "state": step.state, "agent_role": step.agent_role,
             "sequence": step.sequence_number} for step in rows]


def _imported(db: Session, run: Any) -> Dict[str, Any]:
    """The answer: the new Mission (for a server key, as it reads one), waiting for a person's approval."""
    from core.models.orchestration_enums import RunState
    from modules.tools.discovery.handlers_missions import _plan_task_summary
    from modules.tools.discovery.mission_key_view import mission_seen
    from modules.tools.discovery.mission_key_writes import A_PERSON_APPROVES
    from services.mission_key_record import key_principal

    tasks = (run.plan or {}).get("tasks", [])
    answer = {"success": True, "mission_id": str(run.id), "state": run.state,
              "awaiting_approval": run.state == RunState.AWAITING_APPROVAL.value, "task_count": len(tasks)}
    if key_principal() is not None:
        return {**answer, "mission": mission_seen(run, _steps(db, run)), "message": A_PERSON_APPROVES}
    message = (f"Mission {run.id} created from the plan with {len(tasks)} task(s), kept as given, and is "
               f"awaiting approval.")
    return {**answer, "goal": (run.goal or "")[:GOAL_SHOWN], "tasks": _plan_task_summary(tasks), "message": message}


@a_keys_plan_import  # PRD-299 wave 4: a server key's plan meets its rule first (mission_import_key_writes)
async def import_mission_plan(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Make a Mission from a plan kept exactly as given; it waits for a person's approval."""
    from modules.tools.discovery.handlers_missions import _actor, _widget_cannot_change
    from services.coordinator_service import CoordinatorService
    from services.mission_key_record import key_principal

    refused = _widget_cannot_change()
    if refused:
        return refused
    goal, plan = params.get("goal"), params.get("plan")
    if not isinstance(goal, str) or not goal.strip():
        return {"success": False, "error": GOAL_REQUIRED}
    if not isinstance(plan, dict) or not plan.get("tasks"):
        return {"success": False, "error": PLAN_REQUIRED}
    try:
        run = CoordinatorService().import_plan(db=db, workspace_id=workspace_id, goal=goal, plan=plan,
                                               created_by=_actor(params), config=_import_config(params))
        principal = key_principal()
        if principal is not None:
            as_the_keys_import(db, run, principal)  # W1: recorded as the key's before it is committed
        db.commit()
    except ValueError as exc:
        db.rollback()
        return {"success": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — logged; the caller is told it was not made
        db.rollback()
        logger.exception("[Missions] plan import failed")
        return {"success": False, "error": f"{HANDLER_FAILED}{str(exc)[:300]}"}
    return _imported(db, run)


__all__ = ["delete_mission", "import_mission_plan"]
