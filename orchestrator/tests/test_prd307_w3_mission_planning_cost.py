"""PRD-307 Wave 3: planning and re-planning a Mission are booked to that Mission.

Planned from chat, a Mission's planning was booked to the chat; planned on the coordinator's tick, to its workspace
alone. Neither named the Mission, so its cost and its own budget left the planning out. Now both planner calls run
in the Mission's scope wherever they start, in the planner's lane. The ask they belong to stays the turn's, and a run
nobody waits for keeps its lane, so the credit meter still never charges the trial for it. The budget's side is in
``test_f153_a_budget_pause_says_why.py``.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from core.llm.usage_context import LANE_CHAT, LANE_PLANNER, current_usage_scope, usage_scope
from core.models.orchestration_enums import RunState
from modules.coordination.planner import MissionPlanner, PlanValidationError
from services.credits.asks import BACKGROUND_LANES, is_background_lane

ASK = "ask-of-the-chat-turn"


@pytest.fixture
def booked(monkeypatch):
    """What a model call made by the planner would be booked under; the planner itself stops there."""
    import services.coordinator_service as coordinator

    seen = []

    async def _plan(**kwargs):
        seen.append(dict(current_usage_scope()))
        raise PlanValidationError("stop here")

    monkeypatch.setattr(MissionPlanner, "decompose", _plan)
    monkeypatch.setattr(MissionPlanner, "replan", _plan)
    monkeypatch.setattr(coordinator, "transition_run", lambda *a, **k: None)
    monkeypatch.setattr(coordinator, "_store_mission_memory_safe", AsyncMock())
    monkeypatch.setattr(coordinator, "notify_mission_failed", AsyncMock())
    return seen


def _mission(db, ws, state):
    from core.models.orchestration import OrchestrationRun

    run = OrchestrationRun(workspace_id=ws, goal="Hire a chef", state=state, created_by="user_test", config={})
    db.add(run)
    db.flush()
    return run


def _plan_it(db, run):
    from services.coordinator_service import CoordinatorService

    return CoordinatorService()._run_planning(db, run)


def _replan_it(db, run):
    from services.coordinator_service import CoordinatorService

    return CoordinatorService().replan_mission(db, run.id, "user_test")


@pytest.mark.parametrize("start, state", [(_plan_it, RunState.PLANNING), (_replan_it, RunState.FAILED)])
def test_the_planners_calls_are_the_missions_on_the_tick_and_in_a_chat(db_session, seed_workspace, booked, start,
                                                                       state):
    ws = UUID(seed_workspace())
    run = _mission(db_session, ws, state.value)

    with pytest.raises(PlanValidationError):
        asyncio.run(start(db_session, run))
    with usage_scope(request_type=LANE_CHAT, execution_id=f"chat:{uuid4()}", workspace_id=ws, ask_id=ASK), \
            pytest.raises(PlanValidationError):
        asyncio.run(start(db_session, run))

    for scope in booked:
        assert (scope["request_type"], scope["execution_id"], scope["workspace_id"]) == (
            LANE_PLANNER, f"mission:{run.id}", ws)
    assert [scope.get("ask_id") for scope in booked] == [None, ASK]


@pytest.mark.parametrize("lane", sorted(BACKGROUND_LANES))
def test_a_plan_made_in_the_background_keeps_the_lane_the_trial_never_pays_for(db_session, seed_workspace, booked,
                                                                               lane):
    ws = UUID(seed_workspace())
    run = _mission(db_session, ws, RunState.PLANNING.value)

    with usage_scope(request_type=lane, execution_id="heartbeat:7", workspace_id=ws), \
            pytest.raises(PlanValidationError):
        asyncio.run(_plan_it(db_session, run))

    [scope] = booked
    assert scope["execution_id"] == f"mission:{run.id}"
    assert is_background_lane(scope["request_type"])
