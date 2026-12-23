"""PRD-300 §5.9 (23 Dec 2026): a person's yes on an agent's dashboard save on a ticket runs the save on the click.

A card raised on a board ticket used to resume by sending the blocked ticket back to work, so the agent's next run
had to make the very same call to meet the yes. An agent's dashboard save's yes is single-use, so its card now runs
the stored call on the click, with the card's own context, and only then sends the ticket back to work. Any other
card on a ticket resumes as before.

No database, model or network: the executor and the board's re-queue are stood in for.
"""
from __future__ import annotations

import asyncio
import inspect
import uuid
from types import SimpleNamespace

import pytest

import api.approval_grants as ag
from modules.tools.discovery import dashboard_standing as standing

WS = uuid.uuid4()
TICKET = 9
SAVES = sorted(standing.LIVE_ON_THE_CALL | {standing.CHANGE})


@pytest.fixture
def board(monkeypatch):
    """What the click does: the calls it runs and the tickets it sends back to work, in order."""
    done = []

    async def execute_tool(self, **call):
        done.append(("ran", call["tool_name"]))
        return {"success": True}

    async def no_send(db, grant):
        return False

    monkeypatch.setattr("modules.tools.execution.unified_executor.UnifiedToolExecutor.__init__", lambda self, db: None)
    monkeypatch.setattr("modules.tools.execution.unified_executor.UnifiedToolExecutor.execute_tool", execute_tool)
    monkeypatch.setattr("modules.tools.discovery.agent_sends.sends_on_the_click", no_send)
    monkeypatch.setattr(ag, "_requeue_blocked_task", lambda db, ws, task_id: done.append(("requeued", task_id)) or True)
    return done


def _click(action):
    grant = SimpleNamespace(id=5, workspace_id=WS, agent_id=41, tool_name=action, details={
        "action": action, "params": {"dashboard_id": "d-1"}, "board_task_id": TICKET,
        "caller_context": {"board_task_id": TICKET}})
    asyncio.run(inspect.unwrap(ag._resume_tool_call)(None, grant))
    return grant


@pytest.mark.parametrize("action", SAVES)
def test_an_agents_dashboard_save_on_a_ticket_runs_on_the_click_then_the_ticket_goes_on(board, action):
    grant = _click(action)

    assert board == [("ran", action), ("requeued", TICKET)]
    assert grant.details["executed_result"].get("resumed_via") is None


def test_another_card_on_a_ticket_sends_the_ticket_back_to_work_as_before(board):
    grant = _click("platform_create_task")

    assert board == [("requeued", TICKET)]
    assert grant.details["executed_result"]["resumed_via"] == "board_task_requeue"
