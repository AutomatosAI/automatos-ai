"""#2102: a mission step that no agent can take, or that a strict blueprint refuses, fails and says why.

The dispatcher marked such a step failed, but a queued (or retrying) step was not allowed to fail, so:

- with no agent for it, the error rolled the tick back and the mission tried again five seconds later, for ever;
- with a refusal by a strict blueprint, the error was swallowed as "the check could not be made" and the step ran.

Failing is final, so what passes must not cause it: a busy agent still fits, and a step matched without its agents'
capability cards (their embedding call failed) waits a while first.

These use the real ``transition_task`` and, for the mission's end, the real reconciler.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.models.orchestration_enums import RunState, TaskState
from modules.coordination import agent_matcher
from modules.coordination import dispatcher as dispatcher_module
from modules.coordination.agent_matcher import MATCH_THRESHOLD, AgentMatcher
from modules.coordination.dispatcher import MissionDispatcher
from modules.coordination.match_signals import SemanticSignals
from modules.coordination.match_wait import SCORES_WAIT, WAITING_FOR_SCORES, WAITING_SINCE_KEY
from modules.coordination.reconciler import MissionReconciler

VIOLATION = "agent has no persona"


@pytest.fixture
def mission(db_session, seed_workspace, monkeypatch):
    """A running mission of two steps, and no embedding calls."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    monkeypatch.setattr(dispatcher_module.AgentMatcher, "compute_semantic_signals_sync", lambda **_: None)
    monkeypatch.setattr(db_session, "autoflush", False)  # as the app's sessions are
    run = OrchestrationRun(workspace_id=UUID(seed_workspace()), goal="Fix the shop page", state=RunState.RUNNING.value,
                           created_by="user_test", config={}, max_concurrent=1)
    db_session.add(run)
    db_session.flush()
    steps = [OrchestrationTask(run_id=run.id, title=title, description="Do it.", sequence_number=n, agent_role="engineer",
                               state=TaskState.PENDING.value, state_type="initial", max_retries=3, attempt_number=0)
             for n, title in enumerate(("Change the page", "Check the page"), start=1)]
    db_session.add_all(steps)
    db_session.flush()
    return NS(db=db_session, run=run, steps=steps)


def _matching(monkeypatch, match):
    monkeypatch.setattr(dispatcher_module.AgentMatcher, "match", lambda **_: match)


def _blueprint(monkeypatch, check):
    monkeypatch.setattr("services.blueprint_validator.check_authority", check)


def _reconcile(mission, monkeypatch):
    told = []

    async def notify(db, run):
        told.append(run.id)

    monkeypatch.setattr(MissionReconciler, "_notify_run_failed", staticmethod(notify))
    asyncio.run(MissionReconciler.reconcile(mission.db, mission.run))
    mission.db.refresh(mission.run)
    return told


@pytest.mark.parametrize("state", [TaskState.PENDING, TaskState.QUEUED, TaskState.RETRYING])
def test_a_step_no_agent_can_take_fails_with_its_reason(mission, monkeypatch, state):
    step = mission.steps[0]
    step.state = state.value
    mission.db.flush()
    _matching(monkeypatch, None)

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [])

    assert not result.dispatched and "no_agent_available" in result.error
    assert step.state == TaskState.FAILED.value and "No roster agent matched for role 'engineer'" in step.failure_detail


def test_the_mission_ends_and_its_owner_is_told_once(mission, monkeypatch):
    _matching(monkeypatch, None)

    MissionDispatcher.dispatch_ready(mission.db, mission.run, [])
    told = _reconcile(mission, monkeypatch)

    assert mission.run.state == RunState.FAILED.value  # the tick reads running missions only, so none tries it again
    assert told == [mission.run.id]
    assert "No roster agent matched for role 'engineer'" in mission.run.stop_detail


def test_nothing_more_starts_in_a_mission_a_step_has_ended(mission, monkeypatch):
    """The second step would match and be paid for, in a mission that fails later in the same tick."""
    asked = []
    monkeypatch.setattr(dispatcher_module.AgentMatcher, "match", lambda **kw: asked.append(kw["task"].title))

    MissionDispatcher.dispatch_ready(mission.db, mission.run, [])

    assert asked == ["Change the page"] and mission.steps[1].state == TaskState.PENDING.value


@pytest.mark.parametrize("skill", [0.45, 0.4375])  # over the threshold when free, and exactly at it
def test_a_busy_agent_that_fits_still_fits(monkeypatch, skill):
    """Its score is over the threshold when it is free and under it while it is busy."""
    agent = NS(id=7, name="WRITER", description="", status="active", tags=["writer"], slug="writer")
    monkeypatch.setattr(agent_matcher, "_build_tool_map", lambda db, ids: {})
    monkeypatch.setattr(agent_matcher, "_build_history_map", lambda db, ids, **kw: {})
    monkeypatch.setattr(agent_matcher, "_get_busy_agent_ids", lambda db, ids: frozenset({agent.id}))
    monkeypatch.setattr(agent_matcher, "shadow_assignment", lambda *a, **kw: None)
    monkeypatch.setattr(agent_matcher, "_compute_skill_match", lambda *a: skill)
    monkeypatch.setattr(agent_matcher, "_compute_model_fit", lambda **kw: 0.5)
    task = NS(id=1, agent_role="writer", input_context={})

    matched = AgentMatcher.match(db=None, task=task, agents=[agent], task_spec={"required_tools": ["canva"]})

    assert matched is not None and matched.agent_id == agent.id
    assert matched.total_score < MATCH_THRESHOLD <= agent_matcher._score_when_free(matched)


def test_a_busy_agents_score_when_free_is_the_one_it_has_when_free(monkeypatch):
    """Adding to the rounded busy score gave 0.3999 here, under the threshold; free, the agent scores 0.4."""
    monkeypatch.setattr(agent_matcher, "_compute_skill_match", lambda *a: 0.0)
    monkeypatch.setattr(agent_matcher, "_compute_model_fit", lambda **kw: 0.5)
    free, busy = (agent_matcher._score_agent(
        agent=NS(id=7, name="WRITER"), required_tools=["canva", "slack"], agent_role="writer", preferred_model=None,
        agent_tools={"canva"}, is_busy=is_busy, semantic_score=0.5427) for is_busy in (False, True))

    assert free.total_score == MATCH_THRESHOLD == agent_matcher._score_when_free(busy)
    assert busy.total_score < free.total_score  # it still ranks below a free one


CARDED = NS(id=7, semantic_embedding=[0.1, 0.2])


def test_a_step_matched_without_the_agents_cards_waits_then_fails(mission, monkeypatch):
    step = mission.steps[0]
    _matching(monkeypatch, None)

    for _ in range(2):  # it is asked again each tick, and keeps the time its wait began
        result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [CARDED])
        assert result.skipped_reason == WAITING_FOR_SCORES and step.state == TaskState.QUEUED.value
    began = datetime.fromisoformat(step.input_context[WAITING_SINCE_KEY])
    step.input_context = {WAITING_SINCE_KEY: (began - SCORES_WAIT - timedelta(seconds=1)).isoformat()}

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [CARDED])

    assert "no_agent_available" in result.error and step.state == TaskState.FAILED.value
    assert WAITING_SINCE_KEY not in step.input_context  # a retry waits its own time


def test_a_step_that_waited_is_matched_and_forgets_its_wait(mission, monkeypatch):
    from core.models.core import Agent

    step = mission.steps[0]
    writer = Agent(name="Engineer", agent_type="custom", description="Engineer", status="active", tags=["engineer"],
                   workspace_id=mission.run.workspace_id)
    mission.db.add(writer)
    step.input_context = {"kept": 1, WAITING_SINCE_KEY: datetime.now(timezone.utc).isoformat()}
    mission.db.flush()

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [writer])  # the real match and claim
    mission.db.flush()
    mission.db.refresh(step)

    assert result.dispatched and step.input_context["kept"] == 1
    assert WAITING_SINCE_KEY not in step.input_context


@pytest.mark.parametrize("run_state, step_state", [
    (RunState.FAILED, TaskState.SKIPPED), (RunState.PAUSED, TaskState.QUEUED)], ids=["retried", "paused"])
def test_a_step_waits_its_whole_time_again_when_the_mission_is_resumed(mission, monkeypatch, run_state, step_state):
    """Its first wait began before the mission stopped, hours ago."""
    from modules.coordination.mission_retry import retries_a_failed_mission

    step = mission.steps[1]
    mission.run.state, step.state = run_state.value, step_state.value
    step.input_context = {"kept": 1, WAITING_SINCE_KEY: (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()}
    if step_state == TaskState.SKIPPED:  # the step before it failed
        mission.steps[0].state, step.failure_reason_code = TaskState.FAILED.value, "dependency_failed"
    mission.db.flush()
    _matching(monkeypatch, None)
    service = NS(_get_run=lambda db, run_id: mission.run)

    retries_a_failed_mission(lambda self, db, run_id, actor_id: mission.run)(service, mission.db, mission.run.id, "owner")
    assert step.input_context == {"kept": 1}
    result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [CARDED])

    assert result.skipped_reason == WAITING_FOR_SCORES and step.state == TaskState.QUEUED.value


def test_a_step_that_waits_for_a_redo_forgets_its_wait():
    from modules.coordination.redo_dependents import _context_to_run_again

    step = NS(input_context={"kept": 1, WAITING_SINCE_KEY: datetime.now(timezone.utc).isoformat()}, output=None)
    assert _context_to_run_again(step, keep_words=False) == {"kept": 1}


def test_a_step_compared_with_the_cards_fails_at_once(mission, monkeypatch):
    _matching(monkeypatch, None)
    monkeypatch.setattr(dispatcher_module.AgentMatcher, "compute_semantic_signals_sync",
                        lambda **_: SemanticSignals(similarity_by_agent={7: 0.1}, field_by_agent={}))

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, mission.steps[0], [CARDED])

    assert "no_agent_available" in result.error


@pytest.mark.parametrize("state", [TaskState.PENDING, TaskState.QUEUED, TaskState.RETRYING])
def test_a_step_a_strict_blueprint_refuses_never_runs(mission, monkeypatch, state):
    step = mission.steps[0]
    step.state = state.value
    mission.db.flush()
    _matching(monkeypatch, NS(agent_id=7))
    _blueprint(monkeypatch, lambda db, workspace_id, agent_id: (False, [VIOLATION]))
    monkeypatch.setattr(MissionDispatcher, "claim_task", staticmethod(lambda *a: pytest.fail("a refused step was claimed")))

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, step, [])

    assert not result.dispatched and result.error == f"authority_denied: {VIOLATION}"
    assert step.state == TaskState.FAILED.value and VIOLATION in step.failure_detail


def test_a_mission_whose_step_is_refused_ends_too(mission, monkeypatch):
    _matching(monkeypatch, NS(agent_id=7))
    _blueprint(monkeypatch, lambda db, workspace_id, agent_id: (False, [VIOLATION]))

    for _ in range(3):  # each step is refused in turn, one a tick
        MissionDispatcher.dispatch_ready(mission.db, mission.run, [])
        told = _reconcile(mission, monkeypatch)
        if mission.run.state == RunState.FAILED.value:
            break

    assert mission.run.state == RunState.FAILED.value and told == [mission.run.id]
    assert VIOLATION in mission.run.stop_detail


def test_an_error_while_refusing_is_never_permission(mission, monkeypatch):
    def broken(**_):
        raise RuntimeError("the refusal could not be written")

    _matching(monkeypatch, NS(agent_id=7))
    _blueprint(monkeypatch, lambda db, workspace_id, agent_id: (False, [VIOLATION]))
    mission.steps[0].state = TaskState.QUEUED.value
    mission.db.flush()
    monkeypatch.setattr(dispatcher_module, "transition_task", broken)
    monkeypatch.setattr(MissionDispatcher, "claim_task", staticmethod(lambda *a: pytest.fail("a refused step was claimed")))

    with pytest.raises(RuntimeError):
        MissionDispatcher._dispatch_single(mission.db, mission.run, mission.steps[0], [])


@pytest.mark.parametrize("check", [
    lambda db, workspace_id, agent_id: (True, ["advisory: no job title"]),
    lambda db, workspace_id, agent_id: (_ for _ in ()).throw(RuntimeError("no such blueprint")),
])
def test_advice_and_a_check_that_cannot_be_made_let_the_step_run(mission, monkeypatch, check):
    claimed = []
    _matching(monkeypatch, NS(agent_id=7))
    _blueprint(monkeypatch, check)
    monkeypatch.setattr(MissionDispatcher, "claim_task", staticmethod(lambda db, task, agent_id: claimed.append(agent_id)))

    result = MissionDispatcher._dispatch_single(mission.db, mission.run, mission.steps[0], [])

    assert claimed == [7] and result.skipped_reason == "claim_failed"  # reached the claim, which this test declines
