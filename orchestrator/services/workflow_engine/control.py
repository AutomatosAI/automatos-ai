"""Pause, resume and stop a run. They work on the Mission underneath, which is what the engine reads."""
from __future__ import annotations

from typing import List
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.orchestration_enums import ActorType, RunState
from core.models.workflow_definitions import OPEN_STATES, PAUSED, RUNNING, STOPPED, WorkflowRun
from core.workspaces.audit import AuditService
from services.orchestration_state import transition_run
from services.workflow_engine import approvals, ends, journal, move, people
from services.workflow_engine.checks import SPECS
from services.workflow_engine.format.graph import changes
from services.workflow_engine.moving import Moving


class CannotNow(ValueError):
    """The run is not in a state for that."""


class NoRun(LookupError):
    """This workspace has no such run."""


def pause(db: Session, workspace_id: UUID, run_id: UUID, person: int) -> WorkflowRun:
    """Nothing starts from here on. What is already going is still recorded."""
    moving = _open(db, workspace_id, run_id)
    who = people.name_of(db, person)
    if moving.mission.state != RunState.RUNNING.value:
        raise CannotNow("This run is not running.")
    transition_run(db, moving.mission, RunState.PAUSED, ActorType.HUMAN, str(person), stop_detail=f"Paused by {who}")
    return _save(moving, PAUSED, person, "workflow_run:paused")


def resume(db: Session, workspace_id: UUID, run_id: UUID, person: int) -> WorkflowRun:
    """Let it move again. No step is reset."""
    moving = _open(db, workspace_id, run_id)
    if moving.mission.state != RunState.PAUSED.value:
        raise CannotNow("This run is not paused.")
    transition_run(db, moving.mission, RunState.RUNNING, ActorType.HUMAN, str(person))
    return _save(moving, RUNNING, person, "workflow_run:resumed")


def stop(db: Session, workspace_id: UUID, run_id: UUID, person: int) -> WorkflowRun:
    """End it now. What it has already changed outside stays changed."""
    moving = _open(db, workspace_id, run_id)
    ends.end(moving, STOPPED, f"Stopped by {people.name_of(db, person)}", by=person)
    db.flush()
    return moving.run


def already_changed(moving: Moving) -> List[str]:
    """What a stop does not undo: each change that was made outside, or is being made now."""
    return [approvals.what(moving, moving.step(one))["says"] for one in moving.graph.order
            if changes(moving.step(one), SPECS)
            and (moving.state(one) == journal.DONE or moving.entry(one).get("call") or moving.entry(one).get("asked"))]


def _open(db: Session, workspace_id: UUID, run_id: UUID) -> Moving:
    if db.query(WorkflowRun.id).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first() is None:
        raise NoRun("There is no such run here.")
    moving = move.hold(db, run_id)
    if moving is None or moving.run.state not in OPEN_STATES or moving.mission is None:
        raise CannotNow("This run has ended.")
    return moving


def _save(moving: Moving, state: str, person: int, action: str) -> WorkflowRun:
    moving.run.state, moving.run.look_again_at = state, None
    AuditService(moving.db).add(moving.run.workspace_id, person, action, **ends.resource(moving.run),
                                details={"version": moving.run.version})
    moving.db.flush()
    return moving.run
