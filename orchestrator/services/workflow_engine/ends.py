"""The end of a run. The Mission is closed with it, by code: no model is asked whether the run succeeded."""
from __future__ import annotations

from typing import Optional

from core.models.orchestration_enums import TERMINAL_RUN_STATES, ActorType, RunState
from core.models.workflow_definitions import FAILED, FINISHED, STOPPED, WorkflowRun
from core.workspaces.audit import AuditService
from modules.coordination.mission_cancel import close_open_steps
from services.orchestration_state import transition_run
from services.workflow_engine import cards, journal
from services.workflow_engine.marks import ACTOR
from services.workflow_engine.moving import Moving

_ACTIONS = {FINISHED: "workflow_run:finished", FAILED: "workflow_run:failed", STOPPED: "workflow_run:stopped"}


def end(moving: Moving, state: str, outcome: str, *, by: Optional[int] = None) -> None:
    """End the run: its open steps, its cards and its Mission too. A call that is being made is still recorded later."""
    run = moving.run
    for claim in moving.claims:  # not made yet, and now they never will be
        moving.write(claim.call.step, call=None)
    moving.claims.clear()
    for step_id in moving.graph.order:
        entry = moving.entry(step_id)
        if entry.get("state") not in journal.OVER and not entry.get("call"):
            moving.write(step_id, state=journal.STOPPED, ended=moving.now.isoformat(), since=None, stuck=None)
    for card in cards.cards_of(moving.db, run, moving.graph.order):
        cards.close(card, outcome)
    moving.tell.clear()
    run.state, run.outcome, run.ended_at = state, outcome, moving.now
    run.waits, run.waiting_since, run.look_again_at = [], None, None
    _end_mission(moving, state, outcome)
    AuditService(moving.db).add(run.workspace_id, by, _ACTIONS[state], **resource(run),
                                details={"version": run.version, "outcome": outcome})


def resource(run: WorkflowRun) -> dict:
    return {"resource_type": "workflow_run", "resource_id": run.id, "resource_name": f"{run.title}: {run.about}"}


def _end_mission(moving: Moving, state: str, outcome: str) -> None:
    mission = moving.mission
    if mission is None or RunState(mission.state) in TERMINAL_RUN_STATES:
        return
    close_open_steps(moving.db, mission.id, by=ACTOR, reason=outcome)
    path = {FINISHED: (RunState.VERIFYING, RunState.COMPLETED), FAILED: (RunState.FAILED,), STOPPED: (RunState.CANCELLED,)}[state]
    for each in path:
        transition_run(moving.db, mission, each, ActorType.COORDINATOR, ACTOR, reason=outcome, stop_detail=outcome)
