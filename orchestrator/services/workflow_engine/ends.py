"""The end of a run. The Mission is closed with it, by code: no model is asked whether the run succeeded."""
from __future__ import annotations

import logging
from typing import Optional
from uuid import UUID

from core.models.orchestration_enums import TERMINAL_RUN_STATES, ActorType, RunState
from core.models.workflow_definitions import FAILED, FINISHED, STOPPED
from core.workspaces.audit import AuditService
from modules.coordination.mission_cancel import close_open_steps
from services.orchestration_state import transition_run
from services.pdlc.workflow_sandbox import cancel_all_run_sandboxes, revoke_run_sandbox_grants_sync
from services.workflow_engine import cards, changed, journal, signals
from services.workflow_engine.marks import ACTOR, resource
from services.workflow_engine.moving import Moving

logger = logging.getLogger(__name__)
_ACTIONS = {FINISHED: "workflow_run:finished", FAILED: "workflow_run:failed", STOPPED: "workflow_run:stopped"}


def end(moving: Moving, state: str, outcome: str, *, by: Optional[int] = None) -> None:
    """End the run: its open steps, its cards and its Mission too. What a change that was sent has done is still found out later."""
    run = moving.run
    for claim in moving.claims:  # not made yet, and now they never will be
        if claim.read is None:
            moving.write(claim.call.step, call=None, unsettled=claim.only_ask or None)
    moving.claims.clear()
    for step_id in moving.all_steps():
        entry = moving.entry(step_id)
        if entry.get("unsettled") and entry.get("state") not in journal.OVER:
            moving.write(step_id, state=journal.WORKING, asked=None, since=None, stuck=None, again_at=None)
        elif entry.get("state") not in journal.OVER and not entry.get("call"):
            asked = changed.may_have_begun(moving, moving.step(step_id))
            moving.write(step_id, state=journal.STOPPED, ended=moving.now.isoformat(), since=None, stuck=None,
                         why=changed.MAY_HAVE_BEGUN if asked else entry.get("why"))
            if asked:
                changed.nobody_knows(moving, moving.step(step_id), by=by, why=changed.MAY_HAVE_BEGUN)
    for card in cards.cards_of(moving.db, run, list(journal.steps(run))):  # also when its file cannot be read any more
        if cards.is_open(card) and card.details["sort"] == cards.WORK:
            moving.called_off.append(card)
        cards.close(card, outcome)
    moving.tell.clear()
    moving.ended = True
    run.state, run.outcome, run.ended_at = state, outcome, moving.now
    run.waits, run.waiting_since, run.look_again_at = [], None, moving.unsettled()
    signals.cleanup_waiters_for_run(moving.db, run.id)
    revoke_run_sandbox_grants_sync(moving.db, run.id)
    _end_mission(moving, state, outcome)
    AuditService(moving.db).add(run.workspace_id, by, _ACTIONS[state], **resource(run),
                                details={"version": run.version, "outcome": outcome})


async def cleanup_run_sandboxes(workspace_id: UUID, run_id: UUID) -> int:
    """Best-effort async cleanup of lingering ``workflow_agent`` / ``workflow_check`` sandboxes."""
    try:
        return await cancel_all_run_sandboxes(workspace_id, run_id)
    except Exception:  # noqa: BLE001 — reaper handles any stragglers
        logger.warning("[workflows] best-effort sandbox cleanup failed for run %s", run_id)
        return 0


def _end_mission(moving: Moving, state: str, outcome: str) -> None:
    mission = moving.mission
    if mission is None or RunState(mission.state) in TERMINAL_RUN_STATES:
        return
    close_open_steps(moving.db, mission.id, by=ACTOR, reason=outcome)
    path = {FINISHED: (RunState.VERIFYING, RunState.COMPLETED), FAILED: (RunState.FAILED,), STOPPED: (RunState.CANCELLED,)}[state]
    for each in path:
        transition_run(moving.db, mission, each, ActorType.COORDINATOR, ACTOR, reason=outcome, stop_detail=outcome)
