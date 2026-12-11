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

  Off a key's turn (Auto, an agent) the import holds what ``platform_create_mission`` holds for the same caller:
  the owner's approval policy decides whether ``auto_approve`` counts (``handlers_missions._auto_approve_held``),
  a plan has at most ``mission_key_writes.MAX_STEPS`` steps (the planner's own limit), and what the planner sets
  on a new Mission is never taken from the call: a step's ``required_tools``, the plan's ``token_estimate`` and
  ``max_concurrent`` are dropped, and the coordinator sets them as for any plan. Open to an agent on purpose:
  the goal and each step's title, description, role, order, dependencies, checks, complexity and definition of
  done, as a plan agreed in a chat says them. The Mission still waits for a person's approval.

Neither changes a Mission on a public widget's turn (``handlers_missions._widget_cannot_change``). On a person's
chat turn the import waits for their click, as ``platform_create_mission`` does (``owner_only``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.mission_import_key_writes import HANDLER_FAILED, a_keys_plan_import, as_the_keys_import
from modules.tools.discovery.mission_key_deletes import a_keys_mission_delete
from modules.tools.discovery.mission_key_writes import MAX_STEPS
from modules.tools.discovery.mission_refs import DECIDES, takes_card_numbers

logger = logging.getLogger(__name__)

DELETED = "Mission {mission_id} deleted, with its {cards} board cards."
DELETE_FAILED = "The Mission could not be deleted just now. Try again later."
GOAL_REQUIRED = "goal is required"
PLAN_REQUIRED = "plan is required: an object holding tasks, each with a title"
GOAL_SHOWN = 200
TOO_MANY_STEPS = "plan holds at most {most} steps, as a Mission's planner makes. Nothing was made."
AUTO_APPROVE = "auto_approve"
# What the planner sets on a new Mission, never taken from an agent's plan (see the module).
PLAN_SET_BY_THE_PLANNER = frozenset({"token_estimate", "max_concurrent"})
STEP_SET_BY_THE_PLANNER = frozenset({"required_tools"})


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


def _import_config(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """(the new Mission's config, the note when its auto_approve was held). The config is the caller's, without a
    narration origin it names; off a server key's turn, the server's own origin (the chat the call was made in),
    as ``POST /api/missions`` sets it, and an ``auto_approve`` the owner's policy holds is dropped, as
    ``platform_create_mission`` drops it."""
    from modules.tools.discovery.handlers_missions import _a_server_keys_turn, _auto_approve_held, _narration_origin
    from services.chat_messenger import strip_caller_narration_origin

    config = strip_caller_narration_origin(params.get("config"))
    if _a_server_keys_turn():
        return config, ""
    held = _auto_approve_held(db, workspace_id, config)
    kept = {key: value for key, value in config.items() if not (held and key == AUTO_APPROVE)}
    return {**kept, **_narration_origin(params)}, held


def _as_the_planner_holds(plan: Dict[str, Any]) -> Dict[str, Any]:
    """The plan without what the planner sets on a new Mission (a new dict; see the module)."""
    steps = [{key: value for key, value in step.items() if key not in STEP_SET_BY_THE_PLANNER}
             if isinstance(step, dict) else step for step in plan["tasks"]]
    return {**{key: value for key, value in plan.items() if key not in PLAN_SET_BY_THE_PLANNER}, "tasks": steps}


def _steps(db: Session, run: Any) -> List[Dict[str, Any]]:
    """The new Mission's steps, in order: id, title, state, agent role, place in the plan."""
    from core.models.orchestration import OrchestrationTask

    rows = (db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id)
            .order_by(OrchestrationTask.sequence_number).all())
    return [{"id": step.id, "title": step.title, "state": step.state, "agent_role": step.agent_role,
             "sequence": step.sequence_number} for step in rows]


def _imported(db: Session, run: Any, held: str = "") -> Dict[str, Any]:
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
               f"awaiting approval.{held}")
    return {**answer, "goal": (run.goal or "")[:GOAL_SHOWN], "tasks": _plan_task_summary(tasks), "message": message}


@a_keys_plan_import  # PRD-299 wave 4: a server key's plan meets its rule first (mission_import_key_writes)
async def import_mission_plan(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Make a Mission from a plan whose steps and order are kept as given; it waits for a person's approval."""
    from modules.tools.discovery.handlers_missions import _actor, _widget_cannot_change
    from services.coordinator_service import CoordinatorService
    from services.mission_key_record import key_principal

    refused = _widget_cannot_change()
    if refused:
        return refused
    goal, plan = params.get("goal"), params.get("plan")
    if not isinstance(goal, str) or not goal.strip():
        return {"success": False, "error": GOAL_REQUIRED}
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list) or not plan["tasks"]:
        return {"success": False, "error": PLAN_REQUIRED}
    if len(plan["tasks"]) > MAX_STEPS:
        return {"success": False, "error": TOO_MANY_STEPS.format(most=MAX_STEPS)}
    try:
        config, held = _import_config(db, workspace_id, params)
        run = CoordinatorService().import_plan(db=db, workspace_id=workspace_id, goal=goal,
                                               plan=_as_the_planner_holds(plan), created_by=_actor(params),
                                               config=config)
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
    return _imported(db, run, held)


__all__ = ["delete_mission", "import_mission_plan"]
