"""PRD-290 US-104 review fixes: who a module-record call is made for and by, from the server only.

* **The War Room chain (F18).** A person's message in a room mentions Auto; Auto's turn asks a module's agent
  (``platform_ask_agent``); the asked agent's turn creates a record and waits on it. Each turn of the chain runs as
  the room's root person: ``ask_jobs.plan_for`` puts ``root_user_id`` as the turn's asker, the turn's stream
  builds its caller context with that person (``build_tool_caller_context``), and the executor hands the record
  handler that person as ``_driving_user_id``, never what the model wrote. Each agent's turn has its own
  ``_turn_id``, so each is counted on its own. No model runs: the test starts at the seam each step hands over.
* **The writing agent (F5).** The executor strips a record call's ``_agent_id`` and ``_agent_name`` and puts back
  only the agent the server context names; ``exec_platform`` puts the runtime's agent there for the four record
  tools. The handler reads the agent's name from its row in the call's workspace.
* **A how-to question (F15)** never makes a record write.

Real Postgres where a record is written, rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.orm import Session

from config import config
from consumers.chatbot.service import build_tool_caller_context
from core.models.core import Agent
from core.models.module_host import ModuleRecord
from core.security.room_turn import RoomTurn, room_turn
from core.workspaces.audit import AuditLog
from modules.tools.discovery import handlers_module_record_wait as waits
from modules.tools.discovery import handlers_module_records as tools
from modules.tools.discovery import module_record_writers as writers
from modules.tools.discovery import record_tool_agent
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.question_turns import REFUSED_ON_A_QUESTION
from modules.tools.execution import exec_platform
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.records.audit import MODULE_RECORD_RESOURCE, action_name
from services.rooms import ask_jobs
from services.rooms.turn_input import ASKED
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w1_brings as b

LIST, GET = "platform_list_module_records", "platform_get_module_record"
CREATE, CHANGE = "platform_create_module_record", "platform_change_module_record"
WORKSPACE = uuid.UUID(int=290_018)
FORGED = {"_agent_id": 1, "_agent_name": "Someone else", "_driving_user_id": 1, "_turn_id": "forged"}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _agent(db, ws, name) -> int:
    row = Agent(name=name, agent_type="custom", owner_type="workspace", owner_id=str(ws), workspace_id=ws,
                status="active")
    db.add(row)
    db.flush()
    return row.id


@pytest.fixture
def room(db, monkeypatch):
    """A workspace with the records module on, its owner (the room's person), Auto and the module's agent."""
    ws = h.workspace(db)
    mod = r.module_on(db, ws)
    _ctx, root = h.member(db, ws, "owner")
    auto, watch = b.auto(db, ws).id, b.module_agent(db, ws, mod.id, "Watchkeeper").id
    db.commit()
    monkeypatch.setattr(ask_jobs, "SessionLocal", MagicMock)  # plan_for reads only the asked agent's name
    monkeypatch.setattr(ask_jobs, "names_of", lambda _db, _users, agents: ({}, {watch: "Watchkeeper"}))
    return SimpleNamespace(ws=ws, mod=mod, root=root, auto=auto, watch=watch, room_id=str(uuid.uuid4()))


def _context(turn_id, person, agent_id, tool):
    """The context one turn's stream builds for a call (``stream_response_with_agent``), as ``exec_platform``
    hands it on: the turn's person and id, and the runtime's agent for a record tool."""
    built = build_tool_caller_context(user_query="Open an incident for the full disk", conversation_id=None,
                                      turn_id=turn_id, driving_clerk=None, prior_action=None,
                                      driving_user_id=person)
    return record_tool_agent.with_calling_agent(built, tool, agent_id)


def _handed(db, ws, tool, params, context, turn):
    """What the executor hands the record handler for this call, inside the room's turn."""
    with room_turn(turn):
        return PlatformActionExecutor(db, ws)._server_params(tool, {**params, **FORGED}, context, False)


def _audit(db, ws, done):
    return (db.query(AuditLog)
            .filter(AuditLog.workspace_id == ws, AuditLog.resource_type == MODULE_RECORD_RESOURCE,
                    AuditLog.action == action_name(done))
            .order_by(AuditLog.id).all())


def _asked_plan(room):
    seen = ask_jobs.AskSeen(id=str(uuid.uuid4()), workspace_id=str(room.ws), room_id=room.room_id,
                            from_agent_id=room.auto, to_agent_id=room.watch, message_id=str(uuid.uuid4()),
                            reply_message_id=None, root_message_id=str(uuid.uuid4()), root_user_id=room.root,
                            waits=True)
    return ask_jobs.plan_for(seen, answering_agent_id=room.watch, message_id=seen.message_id, role=ASKED)


def _wait_with_the_module_answering(db, monkeypatch, record_id):
    """Each wait read on a session of its own; on the first pause the module's program closes the incident."""
    monkeypatch.setattr(waits, "_own_session", lambda bind: Session(bind=bind))
    clock = SimpleNamespace(now=1000.0)

    async def pause(seconds):
        row = db.get(ModuleRecord, uuid.UUID(record_id))
        row.data = {**row.data, "status": "closed"}
        db.commit()
        clock.now += seconds

    monkeypatch.setattr(waits, "_pause", pause)
    monkeypatch.setattr(waits, "time", SimpleNamespace(monotonic=lambda: clock.now))


# --------------------------------------------------------------------------- F18: the War Room chain


def test_the_asked_agents_record_calls_act_as_the_rooms_person_each_turn_counted_alone(db, room, monkeypatch):
    monkeypatch.setattr(config, "MODULE_RECORD_TOOL_WRITES_PER_TURN", 1)
    plan = _asked_plan(room)
    assert plan.asker_id == room.root and [call.agent_id for call in plan.agents] == [room.watch]
    create = {"module_id": room.mod.id, "type": "incident", "data": r.INCIDENT}

    # Auto's turn (the person's mention) writes once, its turn's one write.
    auto_turn = RoomTurn(room_id=room.room_id, workspace_id=str(room.ws), asker_id=room.root, agent_id=room.auto)
    auto_params = _handed(db, room.ws, CREATE, create, _context(uuid.uuid4().hex, room.root, room.auto, CREATE),
                          auto_turn)
    assert asyncio.run(tools.create_module_record(db, room.ws, auto_params))["success"] is True

    # The asked agent's turn: its own turn id, the root person, the asked agent.
    asked_turn = RoomTurn(room_id=room.room_id, workspace_id=str(room.ws), asker_id=plan.asker_id,
                          agent_id=room.watch, message_id=plan.message_id)
    asked_turn_id = uuid.uuid4().hex
    asked = _handed(db, room.ws, CREATE, create, _context(asked_turn_id, plan.asker_id, room.watch, CREATE),
                    asked_turn)
    assert (asked["_driving_user_id"], asked["_turn_id"], asked["_agent_id"]) == (room.root, asked_turn_id,
                                                                                   room.watch)
    assert "_agent_name" not in asked
    made = asyncio.run(tools.create_module_record(db, room.ws, asked))
    assert made["success"] is True, made
    again = asyncio.run(tools.create_module_record(db, room.ws, asked))
    assert again == {"success": False, "error": tools.TOO_MANY_WRITES.format(limit=1)}

    rows = _audit(db, room.ws, "created")
    assert [(row.user_id, row.details["agent_id"], row.details["agent_name"]) for row in rows] == [
        (room.root, room.auto, "Auto"), (room.root, room.watch, "Watchkeeper")]

    record_id = made[tools.RECORD_DATA_KEY]["id"]
    get = {"module_id": room.mod.id, "type": "incident", "record_id": record_id, "wait_seconds": 30,
           "field": "status", "while_value": "open"}
    read = _handed(db, room.ws, GET, get, _context(asked_turn_id, plan.asker_id, room.watch, GET), asked_turn)
    assert read["_driving_user_id"] == room.root
    _wait_with_the_module_answering(db, monkeypatch, record_id)
    got = asyncio.run(waits.get_module_record(db, room.ws, read))
    assert (got["success"], got["changed"]) == (True, True), got
    assert got[tools.RECORD_DATA_KEY]["data"]["status"] == "closed"


# --------------------------------------------------------------------------- F5: the writing agent


@pytest.mark.parametrize("tool", [LIST, GET, CREATE, CHANGE])
def test_a_record_calls_agent_keys_are_the_servers_never_the_models(tool):
    stripped = record_tool_agent.agent_of_the_call(tool, {"type": "incident", **FORGED}, None)
    assert "_agent_id" not in stripped and "_agent_name" not in stripped
    told = record_tool_agent.agent_of_the_call(tool, {"type": "incident", **FORGED},
                                               {record_tool_agent.CALLING_AGENT_KEY: 7})
    assert told["_agent_id"] == 7 and "_agent_name" not in told
    checked_in = record_tool_agent.agent_of_the_call(tool, dict(FORGED), {"check_in_agent_id": 8})
    assert checked_in["_agent_id"] == 8
    forged_context = record_tool_agent.agent_of_the_call(tool, dict(FORGED), {"calling_agent_id": "7"})
    assert "_agent_id" not in forged_context


def test_another_actions_params_are_left_as_they_were():
    assert record_tool_agent.agent_of_the_call("platform_list_agents", dict(FORGED), {"calling_agent_id": 7}) == FORGED
    assert record_tool_agent.with_calling_agent({"turn_id": "t"}, "platform_list_agents", 7) == {"turn_id": "t"}
    assert record_tool_agent.with_calling_agent(None, CREATE, 7) is None


@pytest.mark.parametrize("tool", [CREATE, CHANGE])
def test_the_executor_strips_the_models_agent_on_a_direct_call(tool):
    executor = PlatformActionExecutor(MagicMock(), WORKSPACE)
    handed = executor._server_params(tool, {"module_id": "acme.ops", **FORGED}, {"driving_user_id": "9"}, False)
    assert "_agent_id" not in handed and "_agent_name" not in handed and handed["_driving_user_id"] == 9


def test_exec_platform_puts_the_runtimes_agent_in_a_record_calls_context(monkeypatch):
    seen = []

    async def execute(self, action_name, params, caller_context=None):
        seen.append((action_name, params, caller_context))
        return {"success": True}

    monkeypatch.setattr(PlatformActionExecutor, "execute", execute)
    for tool in (CREATE, "platform_list_agents"):
        asyncio.run(exec_platform.execute_platform_action(
            SimpleNamespace(db=MagicMock()), tool, dict(FORGED), workspace_id=WORKSPACE,
            caller_context={"driving_user_id": "9"}, agent_id=7))
    (_, _, record_context), (_, _, other_context) = seen
    assert record_context == {"driving_user_id": "9", record_tool_agent.CALLING_AGENT_KEY: 7}
    assert other_context == {"driving_user_id": "9"}


def test_the_writer_reads_the_agents_name_in_this_workspace_only(db):
    ws, elsewhere = h.workspace(db), h.workspace(db)
    _ctx, pk = h.member(db, ws, "owner")
    own, foreign = _agent(db, ws, "Scout"), _agent(db, elsewhere, "Intruder")
    for agent_id, named in ((own, (own, "Scout")), (foreign, (None, None))):
        params = {"_driving_user_id": pk, "_agent_id": agent_id, "_agent_name": "Forged"}
        writer = tools._writer(ws, params, writers.calling_agent(db, ws, params))
        assert (writer.agent_id, writer.agent_name) == named


# --------------------------------------------------------------------------- F15: a how-to question


def test_a_how_to_question_never_makes_a_record_write():
    assert {CREATE, CHANGE} <= REFUSED_ON_A_QUESTION
    assert not {LIST, GET} & REFUSED_ON_A_QUESTION
