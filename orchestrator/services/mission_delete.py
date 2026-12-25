"""A finished Mission deleted with the board cards linked to it (moved out of api/missions.py).

``DELETE /api/missions/{mission_id}`` and ``platform_delete_mission`` (PRD-299 wave 4) both call
``delete_finished_mission``: only a Mission in a terminal state (completed, failed, cancelled) is deleted. Its
cards go with it (the Mission's own card, linked by ``orchestration_run_id``, and each step's card, linked by
``orchestration_task_id``), and the run's delete takes its steps, events and dependencies with it. The caller
commits.
"""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import and_
from sqlalchemy.orm import Session

from core.models.core import BoardTask
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import TERMINAL_RUN_STATES, RunState
from services.workflow_engine import doors

BAD_REQUEST, NOT_FOUND_STATUS, CONFLICT = 400, 404, 409
NOT_FOUND = "Mission not found"
NOT_FINISHED = "Cannot delete mission in state '{state}'. Cancel it first."


def is_finished(state: Any) -> bool:
    """Whether a Mission in ``state`` is finished (a terminal state) and may be deleted."""
    try:
        return RunState(state) in TERMINAL_RUN_STATES
    except ValueError:
        return False


def finished_run(db: Session, workspace_id: Any, run_id: Any) -> Dict[str, Any]:
    """``{"success": True, "run": run}`` for the workspace's finished Mission ``run_id``; otherwise the refusal
    with the HTTP ``status`` the route answers it with."""
    run = (db.query(OrchestrationRun)
           .filter(and_(OrchestrationRun.id == run_id, OrchestrationRun.workspace_id == workspace_id)).first())
    if run is None:
        return {"success": False, "error": NOT_FOUND, "status": NOT_FOUND_STATUS}
    if of_a_workflow := doors.refusal(run):  # PRD-320 rule 11
        return {"success": False, "error": of_a_workflow, "status": CONFLICT}
    if not is_finished(run.state):
        return {"success": False, "error": NOT_FINISHED.format(state=run.state), "status": BAD_REQUEST}
    return {"success": True, "run": run}


def linked_cards(db: Session, run_id: Any) -> Any:
    """The query of the board cards linked to the Mission ``run_id``: its own card and each step's."""
    steps = db.query(OrchestrationTask.id).filter(OrchestrationTask.run_id == run_id)
    return db.query(BoardTask).filter(
        (BoardTask.orchestration_run_id == run_id) | (BoardTask.orchestration_task_id.in_(steps)))


def delete_finished_mission(db: Session, workspace_id: Any, run_id: Any) -> Dict[str, Any]:
    """Delete the workspace's finished Mission ``run_id`` and its linked cards (not committed):
    ``{success, mission_id, cards_deleted}``, or the refusal with its HTTP ``status``."""
    found = finished_run(db, workspace_id, run_id)
    if not found["success"]:
        return found
    run = found["run"]
    cards = linked_cards(db, run.id).delete(synchronize_session="fetch")
    db.delete(run)
    return {"success": True, "mission_id": str(run.id), "cards_deleted": int(cards or 0)}


__all__ = ["NOT_FINISHED", "NOT_FOUND", "delete_finished_mission", "finished_run", "is_finished", "linked_cards"]
