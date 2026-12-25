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

MAY_HAVE_BEGUN = "The run ended while somebody was asked to do this. They may have begun"


def end(moving: Moving, state: str, outcome: str, *, by: Optional[int] = None) -> None:
    """End the run: its open steps, its cards and its Mission too. What a change that was sent has done is still found out later."""
    run = moving.run
    for claim in moving.claims:  # not made yet, and now they never will be
        moving.write(claim.call.step, call=None, unsettled=claim.only_ask or None)
    moving.claims.clear()
    for step_id in moving.graph.order:
        entry = moving.entry(step_id)
        if entry.get("unsettled") and entry.get("state") not in journal.OVER:
            moving.write(step_id, state=journal.WORKING, asked=None, since=None, stuck=None)
        elif entry.get("state") not in journal.OVER and not entry.get("call"):
            asked = moving.step(step_id).get("changes") and entry.get("state") == journal.WAITING and entry.get("began")
            moving.write(step_id, state=journal.STOPPED, ended=moving.now.isoformat(), since=None, stuck=None,
                         why=MAY_HAVE_BEGUN if asked else entry.get("why"))
    for card in cards.cards_of(moving.db, run, list(journal.steps(run))):  # also when its file cannot be read any more
        if cards.is_open(card) and card.details["sort"] == cards.WORK:
            moving.called_off.append(card)
        cards.close(card, outcome)
    moving.tell.clear()
    moving.ended = True
    run.state, run.outcome, run.ended_at = state, outcome, moving.now
    run.waits, run.waiting_since, run.look_again_at = [], None, moving.unsettled()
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
