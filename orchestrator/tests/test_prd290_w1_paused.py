"""PRD-290 Wave 1 (US-103, D4) — a module's agents and Playbooks pause while it is off, on every run path.

* Switching off pauses the workspace's active copies (``paused``), deletes nothing, and leaves an agent a person
  set inactive as it is; switching on resumes the paused ones. Removing the package pauses them in every workspace
  and keeps every copy and source row; they say their module is no longer on this install.
* Each start path that did not read the agent's status refuses a paused one: the chat's chosen agent, a ticket's
  assignee, the board's claim, the heartbeat tick, the proactive check-in and the scheduled task. A room's mention
  already reads the status. A Playbook's pause is derived (``run_refusal``, the net every run passes).
* A person cannot set a paused agent active while its module is off; inactive is allowed.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import agents as agents_api
from api import board_task_create, chat
from core.workspaces.audit import AuditLog
from config import config
from core.models import AgentStatus, AgentUpdate
from core.models.core import Agent, BoardTask, WorkflowTemplate
from core.models.proactive import RUN_SKIPPED_PAUSED
from services import agent_status, heartbeat_service, playbook_run_refusal, scheduled_task_steps
from services.board_dispatcher import claim_tasks
from services.marketplace_bundles import module_items
from services.module_host import entitlement, module_paused, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, remove_package
from services.proactive import runner
from services.rooms.eligibility import JoinRefused, check_agent
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def world(db):
    """A workspace with Auto and the crew module switched on, then off: its copies paused."""
    ws = h.workspace(db)
    b.auto(db, ws)
    db.commit()
    crew = b.crew()
    crew.package = b.add(db, ws, crew)
    actor = Actor(workspace_id=ws, user_id=None)
    switching.switch_on(db, actor, crew.package, [])
    copies = b.copies(db, ws, crew.id)
    playbook_id = next(iter(b.playbook_copies(db, ws, crew.id).values())).id
    return SimpleNamespace(ws=ws, crew=crew, actor=actor, watch=copies["Watchkeeper"].id, mate=copies["Mate"].id,
                           playbook_id=playbook_id)


def _off(db, world):
    switching.switch_off(db, world.actor, world.crew.package)
    db.expire_all()


def _on(db, world):
    switching.switch_on(db, world.actor, world.crew.package, [])
    db.expire_all()


def _agent(db, agent_id) -> Agent:
    return db.get(Agent, agent_id)


def _off_sentence(db, world) -> str:
    return module_paused.AGENT_PAUSED_OFF.format(name="Watchkeeper", module=world.crew.id)


# --------------------------------------------------------------------------- off, on, removed


def test_off_pauses_the_copies_deletes_nothing_and_on_resumes_them(db, world):
    _off(db, world)
    assert {name: row.status for name, row in b.copies(db, world.ws, world.crew.id).items()} == {
        "Watchkeeper": "paused", "Mate": "paused"}
    assert len(b.playbook_copies(db, world.ws, world.crew.id)) == 1
    assert len(module_items.source_agents(db, world.crew.id)) == 2
    (audit,) = [row for row in db.query(AuditLog).filter(
        AuditLog.resource_id == world.crew.id, AuditLog.action == switching.SWITCHED_OFF)]
    assert audit.details["agents_paused"] == 2

    _on(db, world)
    assert {row.status for row in b.copies(db, world.ws, world.crew.id).values()} == {"active"}


def test_an_agent_a_person_set_inactive_stays_inactive_through_off_and_on(db, world):
    _agent(db, world.mate).status = "inactive"
    db.commit()
    _off(db, world)
    assert _agent(db, world.mate).status == "inactive"
    _on(db, world)
    assert _agent(db, world.mate).status == "inactive"
    assert _agent(db, world.watch).status == "active"


def test_removing_the_package_keeps_every_copy_paused_and_says_the_module_is_gone(db, world):
    assert remove_package(db, world.crew.id, world.actor) is True
    db.expire_all()

    assert {row.status for row in b.copies(db, world.ws, world.crew.id).values()} == {"paused"}
    assert len(b.playbook_copies(db, world.ws, world.crew.id)) == 1
    assert len(module_items.source_agents(db, world.crew.id)) == 2
    assert module_paused.agent_pause_refusal(db, _agent(db, world.watch)) == module_paused.AGENT_PAUSED_GONE.format(
        name="Watchkeeper", module=world.crew.id)
    playbook = db.get(WorkflowTemplate, world.playbook_id)
    assert playbook_run_refusal.run_refusal(playbook) == module_paused.PLAYBOOK_PAUSED_GONE.format(
        id=playbook.id, name=playbook.name, module=world.crew.id)


# --------------------------------------------------------------------------- the run paths


def test_a_playbook_the_module_brought_cannot_start_while_it_is_off(db, world):
    playbook = db.get(WorkflowTemplate, world.playbook_id)
    assert playbook_run_refusal.run_refusal(playbook) is None
    _off(db, world)
    playbook = db.get(WorkflowTemplate, world.playbook_id)
    assert playbook_run_refusal.run_refusal(playbook) == module_paused.PLAYBOOK_PAUSED_OFF.format(
        id=playbook.id, name=playbook.name, module=world.crew.id)
    _on(db, world)
    assert playbook_run_refusal.run_refusal(db.get(WorkflowTemplate, world.playbook_id)) is None


def test_a_workspace_playbook_with_a_step_on_a_paused_agent_cannot_start(db, world):
    own = WorkflowTemplate(template_id=f"own-{world.playbook_id}", name="Own", description="Own",
                           owner_type="workspace", owner_id=str(world.ws), workspace_id=world.ws,
                           template_definition={}, created_by="test",
                           steps=[{"order": 1, "agent_id": world.watch, "prompt": "Go"}])
    db.add(own)
    db.flush()
    _off(db, world)
    refusal = playbook_run_refusal.run_refusal(db.get(WorkflowTemplate, own.id))
    assert refusal == module_paused.STEP_AGENT_PAUSED.format(id=own.id, name="Own", reason=_off_sentence(db, world))


def test_the_chat_refuses_a_chosen_paused_agent(db, world):
    assert chat._explicitly_chosen_agent(db, world.ws, world.watch) == world.watch
    _off(db, world)
    with pytest.raises(HTTPException) as refused:
        chat._explicitly_chosen_agent(db, world.ws, world.watch)
    assert (refused.value.status_code, refused.value.detail) == (409, _off_sentence(db, world))


def test_a_ticket_cannot_be_assigned_to_a_paused_agent(db, world):
    assert board_task_create._assignee(db, world.ws, world.watch) == world.watch
    _off(db, world)
    with pytest.raises(HTTPException) as refused:
        board_task_create._assignee(db, world.ws, world.watch)
    assert (refused.value.status_code, refused.value.detail) == (409, _off_sentence(db, world))


def test_the_board_does_not_claim_a_paused_agent_s_ticket_until_the_module_is_on(db, world):
    _off(db, world)
    ticket = BoardTask(workspace_id=world.ws, title="Check the moorings", priority="medium", source_type="user",
                       status="assigned", assigned_agent_id=world.watch, attempts=0)
    db.add(ticket)
    db.flush()
    assert claim_tasks(db, worker_id="w-1", limit=10, lease_seconds=60, workspace_id=world.ws) == []
    db.commit()
    _on(db, world)
    claimed = claim_tasks(db, worker_id="w-1", limit=10, lease_seconds=60, workspace_id=world.ws)
    assert [task.id for task in claimed] == [ticket.id]


def test_the_heartbeat_does_not_tick_a_paused_agent(db, world):
    result = {"status": "ok", "findings": []}
    assert heartbeat_service._agent_cannot_tick(db, _agent(db, world.watch), result) is False
    _off(db, world)
    assert heartbeat_service._agent_cannot_tick(db, _agent(db, world.watch), result) is True
    assert result["status"] == "skipped"
    assert result["findings"] == [{"check": "paused", "detail": _off_sentence(db, world)}]


def test_the_proactive_check_in_of_a_paused_agent_is_refused_at_its_start(db, world, monkeypatch):
    refused = []
    monkeypatch.setattr(runner, "expire_lapsed", lambda *_args: None)
    monkeypatch.setattr(runner, "owner_id", lambda *_args: None)
    monkeypatch.setattr(runner, "start_refusal", lambda *_args: None)
    monkeypatch.setattr(runner, "held_back", lambda *_args: None)
    monkeypatch.setattr(runner, "record_refusal", lambda _db, record, refusal: refused.append(refusal) or "refused")
    _off(db, world)
    record = SimpleNamespace(workspace_id=world.ws, agent_id=world.watch)

    assert runner._prepare_agent(db, record, {}, datetime.now(timezone.utc)) == "refused"
    assert [(r.outcome, r.reason) for r in refused] == [(RUN_SKIPPED_PAUSED, runner.AGENT_PAUSED)]


def test_a_scheduled_task_of_a_paused_agent_does_not_fire(db, world):
    task = SimpleNamespace(target_agent_id=world.watch)
    assert scheduled_task_steps.skipped_while_paused(db, task, 1) is False
    _off(db, world)
    assert scheduled_task_steps.skipped_while_paused(db, task, 1) is True
    assert scheduled_task_steps.skipped_while_paused(db, SimpleNamespace(target_agent_id=None), 1) is False


def test_a_room_mention_of_a_paused_agent_is_refused(db, world):
    check_agent(db, world.ws, world.watch)
    _off(db, world)
    with pytest.raises(JoinRefused):
        check_agent(db, world.ws, world.watch)


# --------------------------------------------------------------------------- a person's edit


def test_a_person_cannot_set_a_paused_agent_active_while_its_module_is_off(db, world):
    _off(db, world)
    ctx = SimpleNamespace(workspace_id=world.ws)
    agent = _agent(db, world.watch)
    with pytest.raises(HTTPException) as refused:
        agents_api._update_agent_identity(db, ctx, agent, AgentUpdate(status=AgentStatus.ACTIVE))
    assert refused.value.status_code == 409
    assert refused.value.detail == agent_status.STAYS_PAUSED.format(name="Watchkeeper")
    assert agent.status == "paused"

    agents_api._update_agent_identity(db, ctx, agent, AgentUpdate(status=AgentStatus.INACTIVE))
    assert agent.status == "inactive"


def test_an_agent_no_module_brought_is_set_active_as_before(db, world):
    own = Agent(name="Own", agent_type="custom", owner_type="workspace", owner_id=str(world.ws),
                workspace_id=world.ws, status="inactive")
    db.add(own)
    db.flush()
    agents_api._update_agent_identity(db, SimpleNamespace(workspace_id=world.ws), own,
                                      AgentUpdate(status=AgentStatus.ACTIVE))
    assert own.status == "active"
