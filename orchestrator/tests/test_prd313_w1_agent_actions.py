"""PRD-313 US-105 — a call that writes, or reaches a connected app, leaves one row when it starts and one when
it ends, at every stage of the policy dial, and recording it never stops it."""
from __future__ import annotations

import asyncio
import json
import threading
import uuid

import pytest
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, engine
from core.models.core import Agent
from core.workspaces.audit import AuditService
from modules.policy import bus as policy_bus
from modules.policy.audit_handler import make_audit_handler
from modules.policy.types import Event
from modules.tools.discovery.platform_executor import Cleared, PlatformActionExecutor
from modules.tools.execution import action_rows
from modules.tools.execution.action_rows import FINISHED, STARTED
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from tests.helpers_prd313 import KEY_ID, as_key, committed_world, signed_in_api

PLANTED = "sk-prd313-never-in-a-row"
STAGES = ("off", "shadow", "destructive", "on")


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def ada(world, db):
    agent = Agent(name="Ada", agent_type="custom", status="active", workspace_id=world.workspace, configuration={})
    db.add(agent)
    db.commit()
    return agent


@pytest.fixture
def dial(monkeypatch):
    """Set the dial, with the audit handler attached to a bus of the test's own."""
    bus = policy_bus.PolicyBus()
    bus.register(Event.PRE_TOOL_USE, make_audit_handler(SessionLocal))
    monkeypatch.setattr("modules.policy.get_policy_bus", lambda: bus)

    def set_to(stage):
        monkeypatch.setattr("modules.policy.policy_plane_mode", lambda: stage)
        return bus
    return set_to


def _call(db, world, ada, tool, params, **more):
    context = {"driving_user_id": str(world.person), "user_id": world.person, "system_role": "user"}
    return UnifiedToolExecutor(db).execute_tool(
        tool, params, agent_id=ada.id, workspace_id=uuid.UUID(world.workspace), trace_id="turn-1",
        caller_context={**context, **more})


def _about(world):
    return [row for row in world.rows() if row.resource_type == "tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", STAGES)
async def test_a_write_leaves_one_row_that_it_started_and_one_that_it_finished(world, db, ada, dial, stage):
    dial(stage)
    await _call(db, world, ada, "write_file", {"path": "notes.txt", "content": PLANTED})
    db.commit()
    started, finished = _about(world)
    assert started.action == "tool:started" if stage == "off" else started.action.startswith("policy:")
    assert finished.action == "tool:finished"
    assert started.details["call_id"] == finished.details["call_id"]
    for row in (started, finished):
        assert (row.actor_type, row.user_id, row.resource_name) == ("agent", world.person, "write_file")
        assert row.details["agent_id"] == ada.id
        assert row.details["trace_id"] == "turn-1"
        assert PLANTED not in json.dumps(row.details) and "notes.txt" not in json.dumps(row.details)
    assert finished.details["outcome"] in ("succeeded", "failed", "refused", "waits_for_a_person")
    assert finished.details["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_off_blocks_nothing_and_a_read_leaves_no_row(world, db, ada, dial, monkeypatch):
    dial("off")
    ran = []

    async def runs(self, name, parameters, agent_id, **_):
        ran.append(name)
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    monkeypatch.setattr(UnifiedToolExecutor, "_execute_file_op", runs)
    assert (await _call(db, world, ada, "execute_command", {"command": f"rm -rf {PLANTED}"}))["success"]
    assert (await _call(db, world, ada, "read_file", {"path": "x"}))["success"]
    await _call(db, world, ada, "platform_execute", {"action": "platform_list_agents", "params": {}})
    assert ran == ["execute_command", "read_file"]
    assert [(r.action, r.resource_name) for r in _about(world)] == [
        ("tool:started", "execute_command"), ("tool:finished", "execute_command")]
    assert _about(world)[1].details["outcome"] == "succeeded"


@pytest.mark.asyncio
async def test_a_connected_app_is_recorded_by_the_action_it_runs(world, db, ada, dial, monkeypatch):
    dial("off")

    async def sends(self, *_, **__):
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_composio_execute", sends)
    monkeypatch.setattr("core.composio.client.composio_available", lambda: True)
    await _call(db, world, ada, "composio_execute", {"action": "gmail_fetch_emails", "params": {"query": PLANTED}})
    assert {r.resource_name for r in _about(world)} == {"GMAIL_FETCH_EMAILS"} and len(_about(world)) == 2


@pytest.mark.asyncio
async def test_a_call_that_dies_leaves_only_its_first_row(world, db, ada, dial, monkeypatch):
    dial("off")

    async def _gone(_db, call, _outcome):
        await call.writing

    monkeypatch.setattr(action_rows, "_finish", _gone)  # the process is gone
    await _call(db, world, ada, "execute_command", {"command": "true"})
    assert [r.action for r in _about(world)] == ["tool:started"]


@pytest.mark.asyncio
async def test_a_call_that_is_stopped_says_so(world, db, ada, dial, monkeypatch):
    dial("off")

    async def waits(self, *_, **__):
        await asyncio.sleep(30)

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", waits)
    running = asyncio.create_task(_call(db, world, ada, "execute_command", {"command": "true"}))
    while not _about(world):
        await asyncio.sleep(0.01)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert _about(world)[-1].details["outcome"] == "cancelled"


@pytest.mark.asyncio
async def test_a_row_that_cannot_be_written_does_not_stop_the_call(world, db, ada, dial, monkeypatch):
    dial("off")

    async def runs(self, *_, **__):
        return {"success": True}

    def broken(*_, **__):
        raise RuntimeError("no log today")

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    monkeypatch.setattr(AuditService, "_entry", broken)
    assert (await _call(db, world, ada, "execute_command", {"command": "true"}))["success"]
    monkeypatch.undo()
    assert _about(world) == []
    AuditService(db).log(world.workspace, None, "prd313:next")
    assert world.rows("audit:write_failed"), "what was lost is counted in the next row"


@pytest.mark.asyncio
async def test_a_process_with_no_handler_on_its_bus_still_records(world, db, ada, monkeypatch):
    monkeypatch.setattr("modules.policy.get_policy_bus", lambda: policy_bus.PolicyBus())
    monkeypatch.setattr("modules.policy.policy_plane_mode", lambda: "shadow")
    await _call(db, world, ada, "write_file", {"path": "a", "content": "b"})
    assert [r.action for r in _about(world)] == ["tool:started", "tool:finished"]


@pytest.mark.asyncio
async def test_the_approval_used_is_named_and_a_made_up_tool_is_not(world, db, ada, dial):
    dial("off")
    await _call(db, world, ada, "execute_command", {"command": "true"}, _resumed_from_grant=41)
    assert _about(world)[0].details["approval_id"] == 41
    await _call(db, world, ada, f"please run {PLANTED}", {})
    assert _about(world)[-1].resource_name == "<unknown>"
    assert PLANTED not in json.dumps([[r.resource_name, r.details] for r in _about(world)])


@pytest.mark.parametrize("answer, said", [
    ({"success": True}, "succeeded"), ({"success": False, "error": "x"}, "failed"), (None, "failed"),
    ({"success": False, "permission_denied": True}, "refused"),
    ({"success": False, "requires_approval": True, "permission_denied": True}, "waits_for_a_person"),
    ({"grant_id": 3}, "waits_for_a_person"),
])
def test_how_a_call_ended(answer, said):
    assert action_rows.outcome_of(answer) == said


@pytest.mark.parametrize("stage", STAGES)
def test_an_agent_asked_by_an_api_key_names_the_key_too(world, db, ada, dial, monkeypatch, stage):
    dial(stage)

    async def runs(self, *_, **__):
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    router = APIRouter()

    @router.post("/act", dependencies=[Depends(get_request_context_hybrid)])
    async def _act():
        return await UnifiedToolExecutor(db).execute_tool(
            "execute_command", {"command": "true"}, agent_id=ada.id, workspace_id=uuid.UUID(world.workspace))

    assert signed_in_api(as_key(world), router, sign_in=get_request_context_hybrid).post("/act").json()["success"]
    for row in _about(world):
        assert (row.actor_type, row.user_id, row.details["agent_id"]) == ("agent", None, ada.id)
        assert row.details["asked_by"] == f"sdk:{KEY_ID}"


@pytest.mark.asyncio
async def test_a_scheduled_checks_own_call_leaves_its_two_rows_and_a_read_none(world, db, ada, monkeypatch):
    executor = PlatformActionExecutor(db, uuid.UUID(world.workspace))

    async def _done(*_, **__):
        return {"success": True}

    monkeypatch.setattr(executor, "_run_cleared", _done)
    monkeypatch.setattr(executor, "clear", lambda *_: Cleared(None, False, None, False))
    await executor.execute("platform_list_agents", {})
    assert not _about(world)
    await executor.execute("platform_update_agent", {"agent_id": ada.id}, {"agent_id": ada.id})
    started, finished = _about(world)
    assert (started.action, finished.action) == (STARTED, FINISHED)
    assert {started.details["call_id"]} == {finished.details["call_id"]}
    assert finished.details["outcome"] == "succeeded"
    assert (started.actor_type, started.details["agent_id"]) == ("agent", ada.id)


@pytest.mark.asyncio
async def test_a_dial_that_cannot_be_read_is_recorded_as_off(world, db, ada, monkeypatch):
    def _broken():
        raise RuntimeError("no config")

    async def runs(self, *_, **__):
        return {"success": True}

    monkeypatch.setattr("modules.policy.policy_plane_mode", _broken)
    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    assert (await _call(db, world, ada, "execute_command", {"command": "true"}))["success"]
    assert [row.action for row in _about(world)] == [STARTED, FINISHED]


@pytest.mark.asyncio
@pytest.mark.parametrize("trace, kept", [("turn-1", "turn-1"), ("Ada Lovelace asked\nfor her salary", None)])
async def test_words_in_a_trace_id_are_left_out(world, db, ada, dial, monkeypatch, trace, kept):
    dial("shadow")

    async def runs(self, *_, **__):
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    await UnifiedToolExecutor(db).execute_tool(
        "execute_command", {"command": "true"}, agent_id=ada.id, workspace_id=uuid.UUID(world.workspace), trace_id=trace)
    rows = _about(world)
    assert len(rows) == 2 and {row.details.get("trace_id") for row in rows} == {kept}


@pytest.mark.asyncio
async def test_a_slow_database_does_not_hold_the_loop(world, db, ada, dial, monkeypatch):
    dial("off")
    threads = []
    real = action_rows._write
    monkeypatch.setattr(action_rows, "_write", lambda *a: (threads.append(threading.current_thread()), real(*a)))

    async def runs(self, *_, **__):
        return {"success": True}

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_shell", runs)
    await _call(db, world, ada, "execute_command", {"command": "true"})
    assert len(threads) == 2 and threading.main_thread() not in threads
