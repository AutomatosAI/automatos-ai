"""PRD-290 Wave 1 (US-103, D4) review fixes: a module's pause holds on every path that sets an agent's status.

* One status setter (``services.agent_status.set_agent_status``) serves the update route and the
  ``platform_update_agent`` tool: the tool can't set a paused copy active while its module is off (F1).
* The rule is keyed on the module, not the agent's current status: a copy a person set inactive while its module was
  off can't be set active, nor one whose package left the install; a module that can't be read refuses (F2).
* The agent factory never activates a copy of a module that is off, whatever its status, and writes ``active``
  only through the one setter, so the Missions coordinator's activation can't undo the pause; the run's own guard
  refuses a paused agent (F3).
* ``paused`` is in the update schema (a PUT echoing it is no 422) and belongs to the module: kept while the module
  is off, refused on any other agent (F4).
* A board PATCH that assigns a ticket to a paused agent is the create's 409, in the same words (F16).

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from api import agents as agents_api
from api import board_task_create, board_task_patch
from config import config
from core.models import AgentStatus, AgentUpdate
from core.models.core import Agent, BoardTask
from modules.agents.factory.agent_factory import AgentFactory
from modules.tools.discovery.handlers_agents import update_agent
from services import agent_status
from services.module_host import entitlement, module_paused, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, remove_package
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
    """A workspace with Auto and the crew module switched on: its two copies active."""
    ws = h.workspace(db)
    b.auto(db, ws)
    db.commit()
    crew = b.crew()
    crew.package = b.add(db, ws, crew)
    actor = Actor(workspace_id=ws, user_id=None)
    switching.switch_on(db, actor, crew.package, [])
    copies = b.copies(db, ws, crew.id)
    return SimpleNamespace(ws=ws, crew=crew, actor=actor, watch=copies["Watchkeeper"].id, mate=copies["Mate"].id)


def _off(db, world):
    switching.switch_off(db, world.actor, world.crew.package)
    db.expire_all()


def _agent(db, agent_id) -> Agent:
    return db.get(Agent, agent_id)


def _put(db, world, agent, status):
    agents_api._update_agent_identity(db, SimpleNamespace(workspace_id=world.ws), agent, AgentUpdate(status=status))


def _stays(name="Watchkeeper"):
    return agent_status.STAYS_PAUSED.format(name=name)


# --------------------------------------------------------------------------- F1: the tool


def test_the_update_tool_cannot_set_a_paused_copy_active_while_its_module_is_off(db, world):
    _off(db, world)
    answer = asyncio.run(update_agent(db, world.ws, {"agent_id": world.watch, "status": "active",
                                                     "description": "Changed too"}))
    assert answer == {"success": False, "error": _stays(), "agent_id": world.watch}
    agent = _agent(db, world.watch)
    assert (agent.status, agent.description) == ("paused", "Keeps the watch.")


def test_the_update_tool_sets_inactive_and_sets_an_agent_no_module_brought_as_before(db, world):
    _off(db, world)
    answer = asyncio.run(update_agent(db, world.ws, {"agent_id": world.watch, "status": "inactive"}))
    assert answer["success"] is True and _agent(db, world.watch).status == "inactive"
    own = Agent(name="Own", agent_type="custom", owner_type="workspace", owner_id=str(world.ws),
                workspace_id=world.ws, status="inactive")
    db.add(own)
    db.flush()
    answer = asyncio.run(update_agent(db, world.ws, {"agent_id": own.id, "status": "active"}))
    assert answer["success"] is True and own.status == "active"


# --------------------------------------------------------------------------- F2: keyed on the module


def test_a_copy_set_inactive_while_its_module_is_off_cannot_be_set_active(db, world):
    _off(db, world)
    agent = _agent(db, world.watch)
    _put(db, world, agent, AgentStatus.INACTIVE)
    assert agent.status == "inactive"
    for runnable in (AgentStatus.ACTIVE, AgentStatus.TRAINING):
        with pytest.raises(HTTPException) as refused:
            _put(db, world, agent, runnable)
        assert (refused.value.status_code, refused.value.detail) == (409, _stays())
    assert agent.status == "inactive"


def test_a_copy_whose_package_left_the_install_cannot_be_set_active(db, world):
    agent = _agent(db, world.mate)
    _put(db, world, agent, AgentStatus.INACTIVE)
    db.commit()
    assert remove_package(db, world.crew.id, world.actor) is True
    db.expire_all()
    with pytest.raises(HTTPException) as refused:
        _put(db, world, _agent(db, world.mate), AgentStatus.ACTIVE)
    assert refused.value.detail == _stays("Mate")


def test_a_copy_set_active_while_its_module_is_on_is_allowed(db, world):
    agent = _agent(db, world.watch)
    _put(db, world, agent, AgentStatus.INACTIVE)
    _put(db, world, agent, AgentStatus.ACTIVE)
    assert agent.status == "active"


def test_a_module_that_cannot_be_read_refuses_a_runnable_status(db, world, monkeypatch):
    def unreadable(*_args):
        raise OperationalError("SELECT", {}, Exception("the pool is exhausted"))

    monkeypatch.setattr(agent_status, "module_is_on", unreadable)
    agent = _agent(db, world.watch)
    agent.status = "inactive"
    with pytest.raises(agent_status.StatusRefused) as refused:
        agent_status.set_agent_status(db, agent, "active")
    assert refused.value.message == agent_status.MODULE_UNREADABLE.format(name="Watchkeeper")
    assert agent.status == "inactive"
    agent_status.set_agent_status(db, agent, "inactive")  # stopping it never needs the module


# --------------------------------------------------------------------------- F3: the factory and the Missions path


def test_the_factory_never_activates_a_paused_agent_and_the_run_guard_refuses_it(db, world):
    _off(db, world)
    factory = AgentFactory(db_session=db)
    assert asyncio.run(factory.activate_agent(world.watch)) is None
    db.expire_all()
    assert _agent(db, world.watch).status == "paused"
    refusal = factory._inactive_refusal(world.watch)  # the run the coordinator starts with the bare id
    assert refusal is not None and refusal["refused"] == "agent_inactive"


@pytest.mark.parametrize("status", ["inactive", "training"])
def test_the_factory_never_activates_a_copy_of_an_off_module_whatever_its_status(db, world, status):
    _off(db, world)
    agent = _agent(db, world.mate)
    agent.status = status  # set before the one setter held it, or by a path that never asked it
    db.commit()
    assert asyncio.run(AgentFactory(db_session=db).activate_agent(world.mate)) is None
    db.expire_all()
    assert _agent(db, world.mate).status == status


def test_the_factory_writes_active_through_the_one_setter_which_refuses_an_off_modules_copy(db, world):
    from modules.agents.factory import agent_factory

    _off(db, world)
    agent = _agent(db, world.mate)
    with pytest.raises(agent_status.StatusRefused):
        agent_factory._mark_active(db, agent)  # checked again at the write
    assert agent.status == "paused"
    assert agent_factory._held_by_its_module(db, agent) is True


# --------------------------------------------------------------------------- F4: paused in the schema


def test_a_put_echoing_paused_is_accepted_while_the_module_is_off(db, world):
    assert AgentUpdate(status="paused").status is AgentStatus.PAUSED
    _off(db, world)
    agent = _agent(db, world.watch)
    _put(db, world, agent, AgentStatus.PAUSED)
    assert agent.status == "paused"


def test_a_person_cannot_set_paused_on_an_agent_whose_module_is_on_or_that_has_none(db, world):
    agent = _agent(db, world.watch)
    with pytest.raises(HTTPException) as refused:
        _put(db, world, agent, AgentStatus.PAUSED)
    assert refused.value.detail == agent_status.PAUSE_IS_THE_MODULES.format(name="Watchkeeper")
    assert agent.status == "active"
    answer = asyncio.run(update_agent(db, world.ws, {"agent_id": world.watch, "status": "paused"}))
    assert answer["success"] is False and _agent(db, world.watch).status == "active"


# --------------------------------------------------------------------------- F16: a board PATCH


def test_a_patch_cannot_assign_a_ticket_to_a_paused_agent(db, world):
    ticket = BoardTask(workspace_id=world.ws, title="Check the moorings", priority="medium", source_type="user",
                       status="inbox", attempts=0)
    db.add(ticket)
    db.flush()
    assert board_task_patch.patch_agent(db, world.ws, ticket, {"assigned_agent_id": world.watch}) == world.watch
    _off(db, world)
    with pytest.raises(HTTPException) as refused:
        board_task_patch.patch_agent(db, world.ws, ticket, {"assigned_agent_id": world.watch})
    with pytest.raises(HTTPException) as created:
        board_task_create._assignee(db, world.ws, world.watch)
    assert (refused.value.status_code, refused.value.detail) == (created.value.status_code, created.value.detail)
    assert refused.value.detail == module_paused.AGENT_PAUSED_OFF.format(name="Watchkeeper", module=world.crew.id)
    ticket.assigned_agent_id = world.watch  # the ticket's own agent, sent back with another field, still saves
    assert board_task_patch.patch_agent(db, world.ws, ticket, {"assigned_agent_id": world.watch}) == world.watch
