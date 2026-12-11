"""PRD-299 wave 3 (the owner's decision, 11 Dec 2026): a Watch never replans or reruns, on its own, work a server
key started.

``services/watch_key_work.py`` holds the rule; ``watch_actions.run_mission_action``,
``watch_actions.run_board_task_action`` and ``watch_rerun.request_rerun`` read it. Under the workspace's
full_auto policy, where a Watch's step on a person's work runs at once:

- a Watch's replan of a Mission a key started raises the approval a corrective step already raises (one pending
  grant, its reason ``KEY_WORK_REASON``) and runs nothing; a person's Mission is replanned as before;
- a Watch's rerun of a Playbook run a key started raises the rerun's own approval and launches nothing; a
  person's rerun of that run, and a Watch's rerun of a person's run, launch as before; the copy a person's yes
  launches carries the key's mark, so the Watch's rerun of that copy asks again;
- a ticket a key filed is not re-run by its Watch: the Watch escalates to a person instead.

The planner and the playbook engine are stubbed and notifications captured at the dispatcher seam, as in
tests/test_prd204_watch_actions.py and tests/test_prd204_rerun.py.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine, text

from core.database.database import get_database_url
from core.models.approval_grants import SUBJECT_PLAYBOOK_RUN, ApprovalGrant
from core.services.approval_policy import ApprovalDecision
from services.mission_key_record import BY, KIND, PLAN_BY_A_KEY, STARTED_BY
from services.watch_key_work import (
    KEY_TICKET_HELD,
    KEY_WORK_POLICY,
    KEY_WORK_REASON,
    decided_for_the_mission,
    decided_for_the_rerun,
    held_for_a_person,
    key_mark_of,
    mission_a_key_started,
    run_a_key_started,
    ticket_a_key_filed,
)
from services.watch_service import WatchService

A_KEY = "sdk:00000000-0000-4000-8000-000000000302"
KEYS_START = {STARTED_BY: {KIND: "api_key", BY: A_KEY}}
FULL_AUTO = {"approval_policy": {"policy": "full_auto"}, "autonomy": {"level": "full"}}
CLEANUP = (
    "DELETE FROM watch_events WHERE watch_id IN (SELECT id FROM watches WHERE workspace_id = CAST(:w AS uuid))",
    "DELETE FROM watches WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM orchestration_runs WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM recipe_executions WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM workflow_recipes WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM workspaces WHERE id = CAST(:w AS uuid)",
)


def _full_auto():
    """The workspace policy's decision under full_auto: run at once."""
    return ApprovalDecision(auto_approve=True, reason="full_auto", policy="full_auto", ceiling=5.0,
                            estimated_cost=1.25, countdown_seconds=None)


# ---------------------------------------------------------------------------
# The rule, read from the work alone
# ---------------------------------------------------------------------------


def test_the_work_a_key_started_is_told_from_its_own_record():
    assert mission_a_key_started(NS(config=KEYS_START)) is True
    assert mission_a_key_started(NS(config={PLAN_BY_A_KEY: {KIND: "api_key", BY: A_KEY}})) is True
    assert mission_a_key_started(NS(config={"origin_surface": "chat"})) is False
    assert mission_a_key_started(NS(config=None)) is False
    assert run_a_key_started(NS(triggered_by="api_key", execution_metadata=None)) is True
    assert run_a_key_started(NS(triggered_by="schedule", execution_metadata={"api_key": A_KEY})) is True
    assert run_a_key_started(NS(triggered_by="user@example.com", execution_metadata={})) is False
    assert ticket_a_key_filed(NS(created_by_type="api_key")) == KEY_TICKET_HELD
    assert ticket_a_key_filed(NS(created_by_type="user")) is None
    assert key_mark_of(NS(triggered_by="watch_rerun", execution_metadata={"api_key": A_KEY})) == {"api_key": A_KEY}
    assert key_mark_of(NS(triggered_by="api_key", execution_metadata=None)) == {"api_key": "api_key"}
    assert key_mark_of(NS(triggered_by="user@example.com", execution_metadata={})) == {}


def test_a_step_on_a_keys_work_asks_a_person_whatever_the_policy_says():
    policy = _full_auto()
    held = held_for_a_person(policy)
    assert (held.auto_approve, held.policy, held.reason) == (False, KEY_WORK_POLICY, KEY_WORK_REASON)
    assert (held.ceiling, held.estimated_cost, held.countdown_seconds) == (5.0, 1.25, None)
    assert policy.auto_approve is True  # the policy's own decision is left as it was
    assert decided_for_the_mission(NS(config=KEYS_START), policy).auto_approve is False
    assert decided_for_the_mission(NS(config={}), policy) is policy
    keys_run = NS(triggered_by="api_key", execution_metadata=None)
    assert decided_for_the_rerun(keys_run, True, policy).auto_approve is False
    assert decided_for_the_rerun(keys_run, False, policy) is policy
    assert decided_for_the_rerun(NS(triggered_by="rerun", execution_metadata=None), True, policy) is policy


# ---------------------------------------------------------------------------
# The database: a Mission's replan and a Playbook run's rerun
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine():
    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = str(uuid.uuid4())
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name, settings) VALUES (CAST(:id AS uuid), :n, CAST(:s AS jsonb))"),
              {"id": ws, "n": "prd299-watch-on-a-key", "s": json.dumps(FULL_AUTO)})
    s.commit()
    s.close()
    yield ws
    s = new_session.sweep()
    for statement in CLEANUP:
        s.execute(text(statement), {"w": ws})
    s.commit()
    s.close()


@pytest.fixture
def quiet(monkeypatch):
    """The planner, the engine and the notices, recorded instead of run or sent."""
    import services.watch_rerun as watch_rerun
    from core.services.notification_dispatcher import NotificationDispatcher
    from services.coordinator_service import CoordinatorService

    said = NS(replans=[], launches=[])

    async def _replan(self, db, run_id, actor_id, notes=None, **kwargs):
        said.replans.append(run_id)
        return None

    async def _bell(self, *args, **kwargs):
        return {"dispatched_to": ["in_app"]}

    monkeypatch.setattr(CoordinatorService, "replan_mission", _replan)
    monkeypatch.setattr(NotificationDispatcher, "dispatch", _bell)
    monkeypatch.setattr(watch_rerun, "launch_execution", lambda execution: said.launches.append(execution))
    return said


def _mission(s, ws, config):
    from core.models.orchestration import OrchestrationRun

    run = OrchestrationRun(workspace_id=ws, goal="Cost the menu", state="failed", state_type="terminal",
                           created_by="user_owner", config=config, budget_spent={"cost": 0.5})
    s.add(run)
    s.commit()
    watch = WatchService.create_watch(s, workspace_id=ws, watch_type="mission", target_type="mission",
                                      target_id=str(run.id), title="Watch: Cost the menu",
                                      policy="score_and_improve")
    s.commit()
    return run, watch


def _grants(s, ws):
    return s.query(ApprovalGrant).filter(ApprovalGrant.workspace_id == ws).all()


def test_a_watch_asks_a_person_before_it_replans_a_mission_a_key_started(workspace, new_session, quiet):
    from services.watch_actions import run_mission_action

    s = new_session()
    try:
        run, watch = _mission(s, workspace, KEYS_START)
        outcome = asyncio.run(run_mission_action(s, watch, "replan", diagnosis="a step is missing"))
        s.commit()
        assert (outcome.executed, outcome.parked) == (False, True) and quiet.replans == []
        grants = _grants(s, workspace)
        assert [(g.subject_type, g.subject_id, g.tool_name) for g in grants] == [
            (SUBJECT_PLAYBOOK_RUN, str(run.id), "watch_replan")]
        assert grants[0].reason == KEY_WORK_REASON
    finally:
        s.close()


def test_a_watch_replans_a_persons_mission_as_before(workspace, new_session, quiet):
    from services.watch_actions import run_mission_action

    s = new_session()
    try:
        run, watch = _mission(s, workspace, None)
        outcome = asyncio.run(run_mission_action(s, watch, "replan", diagnosis="a step is missing"))
        s.commit()
        assert outcome.executed is True and quiet.replans == [run.id]
        assert _grants(s, workspace) == []
    finally:
        s.close()


def _run_of(s, ws, triggered_by, metadata=None):
    from core.models import WorkflowTemplate
    from core.models.core import RecipeExecution

    recipe = WorkflowTemplate(template_id=f"prd299-w3-{uuid.uuid4().hex[:10]}", name="Menu costing",
                              description="prd299", workspace_id=ws, template_definition={"steps": []},
                              steps=[{"step_id": "s1", "order": 1, "prompt_template": "cost it"}],
                              created_by="user_owner")
    s.add(recipe)
    s.commit()
    original = RecipeExecution(execution_id=f"exec-{uuid.uuid4().hex[:12]}", recipe_id=recipe.id, workspace_id=ws,
                               status="completed", input_data={"menu": "spring"}, attempt_count=1,
                               triggered_by=triggered_by, execution_metadata=metadata)
    s.add(original)
    s.commit()
    return recipe, original


def _rerun(s, ws, recipe, original, triggered_by):
    from services.watch_rerun import request_rerun

    return asyncio.run(request_rerun(s, workspace_id=ws, recipe=recipe, original=original,
                                     triggered_by=triggered_by))


def test_a_watch_asks_a_person_before_it_reruns_a_playbook_run_a_key_started(workspace, new_session, quiet):
    s = new_session()
    try:
        recipe, original = _run_of(s, workspace, "api_key")
        outcome = _rerun(s, workspace, recipe, original, "watch_rerun")
        s.commit()
        assert (outcome.launched, quiet.launches) == (False, [])
        grants = _grants(s, workspace)
        assert [(g.subject_id, g.tool_name, g.reason) for g in grants] == [
            (original.execution_id, "playbook_rerun", KEY_WORK_REASON)]
    finally:
        s.close()


def test_a_watch_asks_a_person_before_it_reruns_the_copy_of_a_run_a_key_started(workspace, new_session, quiet):
    from core.auth.server_key_gate import KEY_RUN_METADATA
    from services.watch_rerun import resume_playbook_run_grant

    s = new_session()
    try:
        recipe, original = _run_of(s, workspace, "api_key", {KEY_RUN_METADATA: A_KEY})
        first = _rerun(s, workspace, recipe, original, "watch_rerun")
        asyncio.run(resume_playbook_run_grant(s, s.get(ApprovalGrant, first.grant_id)))  # a person said yes
        s.commit()
        (copy,) = quiet.launches
        assert (copy.retry_of, copy.triggered_by) == (original.execution_id, "watch_rerun")
        assert copy.execution_metadata[KEY_RUN_METADATA] == A_KEY
        again = _rerun(s, workspace, recipe, copy, "watch_rerun")
        s.commit()
        assert (again.launched, len(quiet.launches)) == (False, 1)
        asked = [(g.tool_name, g.reason) for g in _grants(s, workspace) if g.subject_id == copy.execution_id]
        assert asked == [("playbook_rerun", KEY_WORK_REASON)]
    finally:
        s.close()


def test_a_persons_rerun_and_a_watchs_rerun_of_a_persons_run_launch_as_before(workspace, new_session, quiet):
    s = new_session()
    try:
        recipe, keys = _run_of(s, workspace, "api_key")
        assert _rerun(s, workspace, recipe, keys, "rerun").launched is True
        recipe, persons = _run_of(s, workspace, "user@example.com")
        assert _rerun(s, workspace, recipe, persons, "watch_rerun").launched is True
        assert len(quiet.launches) == 2 and _grants(s, workspace) == []
    finally:
        s.close()


# ---------------------------------------------------------------------------
# A ticket a key filed: the Watch escalates instead of re-running it
# ---------------------------------------------------------------------------


class _OneTicket:
    """The one read run_board_task_action makes of the ticket."""

    def __init__(self, task):
        self.task = task

    def query(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def with_for_update(self, *args, **kwargs):
        return self

    def first(self):
        return self.task

    def flush(self):
        return None


def _ticket(created_by_type):
    return NS(id=4243, assigned_agent_id=7, status="failed", source_type="user", source_id=None, lease_until=None,
              created_by_type=created_by_type)


def _board_watch():
    return NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), title="Watch: Cost the menu", status="watching",
              target_type="board_task", target_id="4243", actions_taken=0, action_budget=2, lineage=[],
              created_by=None, origin_chat_id=None, quality_threshold=0.8)


def test_a_watch_escalates_a_ticket_a_key_filed_instead_of_re_running_it(monkeypatch):
    import api.board_tasks as board_tasks
    import services.watch_actions as watch_actions

    said = NS(reruns=[], escalated=[])

    async def _escalate(db, watch, *, reason):
        said.escalated.append(reason)

    monkeypatch.setattr(board_tasks, "_redispatch_task", lambda db, task: said.reruns.append(task.id))
    monkeypatch.setattr(watch_actions, "escalate_watch_now", _escalate)
    outcome = asyncio.run(watch_actions.run_board_task_action(_OneTicket(_ticket("api_key")), _board_watch(),
                                                              "rerun", diagnosis="below the bar"))
    assert (outcome.escalated, outcome.detail) == (True, KEY_TICKET_HELD)
    assert (said.reruns, said.escalated) == ([], [KEY_TICKET_HELD])
