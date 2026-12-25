"""PRD-320 rule 11: only the engine moves a workflow's run. One test for each other way in."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.auth import workspace_admin
from core.auth.a_person import require_a_person
from core.models.core import BoardTask
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import TaskState
from services.coordinator_service import CoordinatorService
from services.workflow_engine import doors
from services.workflow_engine.doors import MovedByItsWorkflow
from tests.test_prd320_w1_approvals import PATH
from tests.test_prd320_w1_engine import REVIEW

pytest_plugins = ("tests.helpers_prd320",)


@pytest.fixture
def run(world):
    """A run with an agent step going."""
    found = world.start(REVIEW)
    world.go(found)
    return found


@pytest.fixture
def ended(world, run):
    world.agent_ends(run, "The model did not answer", state=TaskState.FAILED)
    assert world.go(run).state == "failed"
    return run


def ticket(world, run) -> int:
    with world.sessions() as db:
        return db.query(BoardTask.id).filter(BoardTask.orchestration_task_id == world.tasks(run)[-1].id).scalar()


COORDINATOR = [
    ("approve_plan", {"actor_id": "1"}), ("update_mission_plan", {"actor_id": "1", "task_edits": []}),
    ("replan_mission", {"actor_id": "1"}), ("resume_mission", {"actor_id": "1"}),
]


@pytest.mark.parametrize("method, given", COORDINATOR)
def test_the_coordinator_refuses_to_change_it(world, ended, method, given):
    mission = world.run(ended).mission_id
    with world.sessions() as db, pytest.raises(MovedByItsWorkflow, match="run of a workflow"):
        found = getattr(CoordinatorService(), method)(db=db, run_id=mission, **given)
        if asyncio.iscoroutine(found):
            asyncio.run(found)
    assert world.mission(ended).state == "failed"


def test_the_pages_resume_does_not_retry_an_ended_run(world, ended):
    from api.mission_retry import _retry_if_failed

    ctx = SimpleNamespace(workspace_id=world.id, user=SimpleNamespace(id="1"))
    with world.sessions() as db, pytest.raises(HTTPException) as refused:
        _retry_if_failed(db, world.run(ended).mission_id, ctx)
    assert refused.value.status_code == 409 and "it has ended" in refused.value.detail


def test_a_resumed_run_runs_no_step_again(world):
    run = world.start(REVIEW + PATH)
    world.go(run)
    world.agent_ends(run, "It broke", state=TaskState.FAILED)
    world.control("pause", run)
    with world.sessions() as db, pytest.raises(doors.MovedByItsWorkflow, match="resume or stop it"):
        CoordinatorService().resume_mission(db, world.run(run).mission_id, "1")
    assert world.go(run).state == "paused"
    world.control("resume", run)
    assert [task.state for task in world.tasks(run)] == ["failed"]
    assert world.go(run).state == "failed"


def test_it_is_not_saved_as_a_playbook_or_deleted(world, ended):
    from services.mission_delete import delete_finished_mission
    from services.mission_to_playbook import save_mission_as_playbook

    mission = world.run(ended).mission_id
    with world.sessions() as db:
        for refused in (save_mission_as_playbook(db, world.id, mission, {"name": "x"}), delete_finished_mission(db, world.id, mission)):
            assert not refused["success"] and refused["status"] == 409 and "run of a workflow" in refused["error"]


def test_nobody_creates_a_mission_that_says_it_is_a_workflows():
    from services.coordinator_service import _creator_config

    assert "workflow" in doors.config_refusal({"workflow": {}}).lower() and doors.config_refusal({"a": 1}) is None
    assert "workflow" not in _creator_config({"workflow": {"run": "x"}, "a": 1})


def test_the_watcher_leaves_it_alone(world, ended):
    from services import watch_actions

    watch = SimpleNamespace(target_id=str(world.run(ended).mission_id), workspace_id=world.id, id=1)
    with world.sessions() as db, pytest.MonkeyPatch.context() as patch:
        patch.setattr(watch_actions, "_resolve_run", lambda session, _watch: session.get(OrchestrationRun, world.run(ended).mission_id))
        outcome = asyncio.run(watch_actions.run_mission_action(db, watch, watch_actions.ACTION_REASSIGN))
    assert "run of a workflow" in outcome.error


def test_a_steps_ticket_is_not_moved_assigned_judged_or_deleted(world, run):
    from api import board_tasks
    from services.board_task_delete import delete_board_task
    from services.run_redo import redo_refusal

    ctx, number = SimpleNamespace(workspace_id=world.id, user=SimpleNamespace(id="1"), auth_type="clerk"), ticket(world, run)
    with world.sessions() as db:
        for route in (lambda: board_tasks._lock_task_for_patch(db, ctx, number, {}, None),
                      lambda: board_tasks._ticket_for_verdict(db, ctx, number),
                      lambda: board_tasks._ticket_for_verdict(db, ctx, number, its_mission_decides=False)):
            with pytest.raises(HTTPException) as refused:
                route()
            assert refused.value.status_code == 409 and "run of a workflow" in refused.value.detail
        assert "run of a workflow" in redo_refusal(db, db.get(BoardTask, number))
        assert delete_board_task(db, world.id, number)["status"] == 409


@pytest.mark.parametrize("tool, given", [
    ("assign_board_task", {"agent_name": "Writer"}), ("update_board_task", {"title": "New"}),
    ("update_board_task_status", {"status": "done"}),
])
def test_autos_ticket_tools_refuse(world, run, tool, given):
    from modules.tools.discovery import handlers_board_tasks

    with world.sessions() as db:
        said = asyncio.run(getattr(handlers_board_tasks, tool)(db, world.id, {"task_id": ticket(world, run), **given}))
        db.rollback()
    assert not said["success"] and "run of a workflow" in str(said)


def test_a_ticket_given_to_another_agent_changes_nothing(world, run):
    from modules.coordination.step_card_agent import pin_the_cards_agent

    with world.sessions() as db:
        db.query(BoardTask).filter(BoardTask.id == ticket(world, run)).update({"assigned_agent_id": world.writer})
        task = db.get(OrchestrationTask, world.tasks(run)[0].id)
        agents = [SimpleNamespace(id=world.writer, name="Writer", workspace_id=world.id, status="active")]
        assert pin_the_cards_agent(db, db.get(OrchestrationRun, task.run_id), task, agents) is None


@pytest.mark.parametrize("rule", ["require_grant_answerer", "require_grant_revoker"])
def test_the_approvals_routes_refuse_its_cards_whoever_asks(world, rule):
    run = world.start(PATH)
    world.go(run)
    card = world.cards(run, "approve")[0].id
    ctx = SimpleNamespace(workspace_id=world.id, user=SimpleNamespace(id=str(world.people["owner"])), auth_type="clerk")
    with world.sessions() as db, pytest.raises(HTTPException) as refused:
        getattr(workspace_admin, rule)(card, ctx=ctx, db=db)
    assert refused.value.status_code == 409 and "Open its run" in refused.value.detail


def test_nothing_else_can_write_a_yes(world):
    from core.services.approval_grants import ANSWER_ON_ITS_RUN, AnsweredOnItsRun, approval_values, answer_pending_grant
    from core.models.approval_grants import ApprovalGrant

    run = world.start(PATH)
    world.go(run)
    with world.sessions() as db:
        card = db.get(ApprovalGrant, world.cards(run, "approve")[0].id)
        with pytest.raises(AnsweredOnItsRun, match=ANSWER_ON_ITS_RUN):
            approval_values(card, granted_by="user:1", now=world.now)
        answer_pending_grant(db, card.id, answer_text="yes", answered_by="user:1")
        db.commit()
    assert world.cards(run, "approve")[0].status == "pending"


@pytest.mark.parametrize("lane", [None, "env_key", "sdk_key", "anonymous"])
def test_a_request_with_no_person_behind_it_answers_nothing(lane):
    ctx = SimpleNamespace(auth_type=lane, user=SimpleNamespace(id="1"))
    with pytest.raises(HTTPException) as refused:
        require_a_person(ctx=ctx, db=None)
    assert refused.value.status_code == 403


@pytest.mark.parametrize("given", [
    {"status": "assigned"}, {"status": "in_progress", "note": "Look again"}, {"status": "done", "_approval_grant_id": 1},
])
@pytest.mark.parametrize("bulk", [False, True])
def test_auto_does_not_send_back_or_approve_an_answered_step(world, run, given, bulk):
    from modules.tools.discovery import handlers_board_tasks

    world.agent_ends(run, '{"risk": "low", "findings": "x"}')
    number = ticket(world, run)
    with world.sessions() as db:
        db.query(BoardTask).filter(BoardTask.id == number).update({"status": "review", "result": "x"})
        db.commit()
        which = {"task_ids": [number]} if bulk else {"task_id": number}
        said = asyncio.run(handlers_board_tasks.update_board_task_status(db, world.id, {**which, **given}))
        db.commit()
        assert "run of a workflow" in str(said) and db.get(BoardTask, number).status == "review"
    assert [task.state for task in world.tasks(run)] == ["verified"]


@pytest.mark.parametrize("method, path, given", [
    ("post", "/replan", {}), ("post", "/resume", {}), ("patch", "/settings", {"check_each_step": True}),
])
def test_the_missions_routes_answer_409_with_the_reason(world, ended, method, path, given):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import mission_settings, missions
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db
    from core.auth.super_admin import SUPER_ADMIN_ROLE

    app = FastAPI()
    app.include_router(mission_settings.router)
    app.include_router(missions.router)
    ctx = SimpleNamespace(workspace_id=world.id, auth_type="clerk", user=SimpleNamespace(id="1", clerk_user_id=None, system_role=SUPER_ADMIN_ROLE))
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    with world.sessions() as db:
        app.dependency_overrides[get_db] = lambda: db
        said = getattr(TestClient(app), method)(f"/api/missions/{world.run(ended).mission_id}{path}", json=given)
    assert (said.status_code, "run of a workflow" in said.text) == (409, True), said.text
