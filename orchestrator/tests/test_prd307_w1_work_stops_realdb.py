"""PRD-307 Wave 1 (§10.3 item 8, §10.5): chat, an agent run, a chat over MCP and board work at a spending limit.

Each lane's own code runs, with a real ``LLMManager`` whose workspace is at its limit on the real database:

* a chat reply ends with the limit's sentence and its code, and asks the model nothing more;
* ``execute_with_prompt`` (what ``/execute`` runs) answers an error with the code, never a success;
* ``chat_with_agent`` over MCP answers a failure with the sentence;
* a board ticket waits with the reason, whether the limit was reached before it started or while it ran, and goes
  back to Assigned once the limit allows it, not before;
* one stopped after it changed something, with no record of what it did, or for the second time asks its owner, and
  only their answer starts it again.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

import tests.test_prd285_w1_tools_said_out_loud as agent_runs
import tests.test_prd299_w2_key_chats_with_an_agent as mcp_chats
from consumers.chatbot.turn_errors import TurnFailed, describe_turn_error
from core import context_guard
from core.services.ticket_reasons import QUESTION, SPEND_CEILING, SPEND_HOLD_KEY, blocked_code
from services.budgets.errors import BUDGET_EXCEEDED_CODE, BudgetExceededError
from services.budgets.stopped_work import CALLS_KEY, CANNOT_TELL, LIMIT_STOPS_KEY, RUN_AGAIN, STOPPED_BEFORE
from tests import helpers_prd307 as h
from tests.helpers_prd299 import mint_server_key, tool_text
from tests.test_a_turn_that_did_not_answer_is_a_marker import (  # noqa: F401 — _chat_budgets is a fixture
    ASKED, CARD_MOVE, TOOLS, _chat_budgets, _round, _service)
from tests.test_prd299_w2_key_chats_with_an_agent import (  # noqa: F401 — fixtures; new_session binds to engine
    client, engine, lean_on, route, workspace)

REACHED = "daily spending limit of $1.00 is reached: $1.00 is spent today"
PLENTY = 128_000
RUN = "run-1"


@pytest.fixture(autouse=True)
def _known_price(monkeypatch):
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.start_again()


@pytest.fixture
def ws(new_session):
    made = h.make_workspace(new_session)
    h.at_the_limit(new_session, made)
    yield made
    h.drop_workspace(new_session, made, ("board_tasks", "agents"))


# ── chat ────────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("_chat_budgets")
def test_a_chat_reply_ends_with_the_limits_sentence_and_asks_the_model_nothing_more(ws, monkeypatch):
    shortened = []
    monkeypatch.setattr(context_guard.ContextGuard, "_summarize", lambda *_a, **_k: shortened.append(1))
    provider, service = h.Provider(), _service()
    service.workspace_id = str(ws)
    runtime = NS(llm_manager=h.manager(ws, provider), agent_id=322, workspace_id=str(ws), metadata=NS(name="Auto"))
    first = _round("", [{"id": "call_1", "type": "function",
                         "function": {"name": "platform_execute", "arguments": json.dumps(CARD_MOVE)}}])
    messages = [{"role": "system", "content": "You are Auto."}, {"role": "user", "content": ASKED}]

    async def turn():
        async for _chunk in service._stream_tool_loop(first, messages, runtime, {}, TOOLS, prefetched=[]):
            pass

    with pytest.raises(TurnFailed) as stopped:
        asyncio.run(turn())
    assert stopped.value.error.code == BUDGET_EXCEEDED_CODE and REACHED in stopped.value.error.message
    assert provider.calls == 0 and shortened == []


# ── an agent run ────────────────────────────────────────────────────────────

def test_an_agent_run_answers_an_error_with_the_code(ws, monkeypatch):
    monkeypatch.setattr(agent_runs, "WORKSPACE", str(ws))
    monkeypatch.setattr(context_guard, "get_context_window", lambda *_a, **_k: PLENTY)
    provider = h.Provider()
    result = agent_runs._run(monkeypatch, h.manager(ws, provider), [])
    assert (result["status"], result["error_code"]) == ("error", BUDGET_EXCEEDED_CODE)
    assert REACHED in result["error"] and provider.calls == 0
    assert result[CALLS_KEY] == [], "it called nothing, so it may start again by itself"


# ── a chat over MCP ─────────────────────────────────────────────────────────

def test_a_chat_over_mcp_answers_a_failure_with_the_sentence(
        new_session, workspace, client, route, monkeypatch):  # noqa: F811 — fixtures
    ws, agents = workspace
    h.at_the_limit(new_session, UUID(ws))
    provider = h.Provider()

    async def the_agents_call(_db, workspace_id, _agent_id, _chat_id):
        with pytest.raises(BudgetExceededError) as stopped:
            await h.manager(workspace_id, provider).generate_response(h.MESSAGES)
        said = describe_turn_error(stopped.value)
        monkeypatch.setattr(mcp_chats, "TURN_FAILURE", said.message)
        monkeypatch.setattr(mcp_chats, "TURN_FAILURE_CODE", said.code)

    monkeypatch.setattr(mcp_chats, "_whose_turn", the_agents_call)
    route.mode = "error"
    key = mint_server_key(new_session, ws, mcp_chats.CHATS)["key"]
    reply = mcp_chats._call(client, key, agent_id=agents.gm, message=mcp_chats.ASKED)
    assert reply["isError"] is True and REACHED in tool_text(reply)
    assert provider.calls == 0


# ── board work ──────────────────────────────────────────────────────────────

@pytest.fixture
def ticket(new_session, ws, monkeypatch):
    """A ticket the dispatcher claimed as ``RUN``. No operator's ceiling, no approval, nothing sent."""
    import api.board_tasks as bt

    async def nothing(*_args, **_kwargs):
        return None

    for seam in ("_lease_heartbeat", "_dispatch_task_complete", "_dispatch_task_failed", "_auto_create_task_report"):
        monkeypatch.setattr(bt, seam, nothing)
    monkeypatch.setattr(bt, "_board_task_blocked_pending_approval", lambda *_a, **_k: False)
    monkeypatch.setattr("services.daily_spend_guard.refuse_new_work", lambda *_a, **_k: None)
    monkeypatch.setattr("services.daily_spend_guard.ceiling_usd", lambda _db: 0.0)
    monkeypatch.setattr("services.board_dispatcher.notify_task_available", lambda *_a, **_k: None)
    s = new_session()
    agent = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) VALUES "
                           "('Clerk', 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"w": str(ws)}).scalar()
    task = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, assigned_agent_id, source_type, attempts, runtime_ref) "
        "VALUES (CAST(:w AS uuid), 'Count the open tickets', 'in_progress', :a, 'user', 1, "
        "jsonb_build_object('run_id', CAST(:run AS text))) RETURNING id"),
        {"w": str(ws), "a": agent, "run": RUN}).scalar()
    s.commit()
    s.close()
    return NS(id=task, agent=agent, ws=ws)


def _launch(monkeypatch, ticket, answer=None, run_id=RUN):
    """The ticket's run to its end; what the agent factory was asked."""
    import api.board_tasks as bt

    asked, launched = [], []

    class _Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **kwargs):
            asked.append(kwargs)
            return answer

    monkeypatch.setattr("modules.agents.factory.agent_factory.AgentFactory", _Factory)
    monkeypatch.setattr(bt, "launch_guarded", lambda coro, **_kwargs: launched.append(coro))
    bt._launch_task_execution(task_id=ticket.id, agent_id=ticket.agent, workspace_id=str(ticket.ws),
                              prompt="Count the open tickets.", run_id=run_id)
    asyncio.run(launched[0])
    return asked


def _row(new_session, ticket):
    s = new_session()
    try:
        return s.execute(text("SELECT status, blocked_reason, error_message, runtime_ref FROM board_tasks "
                              "WHERE id = :id"), {"id": ticket.id}).first()
    finally:
        s.close()


def _release(new_session, ticket):
    from services.daily_spend_guard import release_spend_holds

    s = new_session()
    try:
        return ticket.id in release_spend_holds(s)
    finally:
        s.close()


def _is_held(row):
    return (row.status == "blocked" and REACHED in row.blocked_reason and SPEND_HOLD_KEY in row.runtime_ref
            and row.error_message is None and blocked_code(row) == SPEND_CEILING)


def test_a_ticket_at_the_limit_waits_without_starting_and_comes_back_when_it_is_raised(
        new_session, ticket, monkeypatch):
    assert _launch(monkeypatch, ticket) == []
    assert _is_held(_row(new_session, ticket))
    assert _release(new_session, ticket) is False
    assert _is_held(_row(new_session, ticket))

    h.set_limit(new_session, ticket.ws, daily=5)

    assert _release(new_session, ticket) is True
    row = _row(new_session, ticket)
    assert (row.status, row.blocked_reason) == ("assigned", None) and SPEND_HOLD_KEY not in row.runtime_ref


READ = {"action": "platform_list_tasks", "success": True}
SENT = {"action": "SLACK_SEND_MESSAGE", "success": True}


def _stopped(*calls, recorded=True):
    result = {"status": "error", "error": f"This workspace's {REACHED}.", "error_code": BUDGET_EXCEEDED_CODE}
    return {**result, CALLS_KEY: list(calls)} if recorded else result


def _start_again(new_session, ticket):
    """The dispatcher claims the ticket again, as the same run for the test."""
    s = new_session()
    s.execute(text("UPDATE board_tasks SET status = 'in_progress' WHERE id = :id"), {"id": ticket.id})
    s.commit()
    s.close()


@pytest.fixture
def questions(new_session, ticket, monkeypatch):
    """The questions on the ticket. Nobody's bell rings."""
    async def quiet(*_args, **_kwargs):
        return None

    monkeypatch.setattr("modules.tools.discovery.handlers_asks._tell_the_owner", quiet)

    def read():
        s = new_session()
        try:
            return s.execute(text("SELECT id, question_md, status FROM approval_grants WHERE workspace_id = "
                                  "CAST(:w AS uuid) AND subject_id = :id AND kind = 'question'"),
                             {"w": str(ticket.ws), "id": str(ticket.id)}).fetchall()
        finally:
            s.close()

    yield read
    s = new_session.sweep()
    s.execute(text("DELETE FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"), {"w": str(ticket.ws)})
    s.commit()
    s.close()


def test_a_ticket_stopped_before_it_changed_anything_waits_and_comes_back(new_session, ticket, questions, monkeypatch):
    h.set_limit(new_session, ticket.ws, daily=5)  # under it when the run starts
    assert len(_launch(monkeypatch, ticket, _stopped(READ))) == 1
    row = _row(new_session, ticket)
    assert _is_held(row) and row.runtime_ref[LIMIT_STOPS_KEY] == 1
    assert questions() == [] and _release(new_session, ticket) is True


@pytest.mark.parametrize("answer, said", [(_stopped(READ, SENT), "SLACK_SEND_MESSAGE"),
                                          (_stopped(recorded=False), CANNOT_TELL)])
def test_a_ticket_that_may_repeat_work_asks_its_owner_and_never_comes_back_by_itself(
        new_session, ticket, questions, monkeypatch, answer, said):
    h.set_limit(new_session, ticket.ws, daily=5)
    _launch(monkeypatch, ticket, answer)
    (question,) = questions()
    row = _row(new_session, ticket)
    assert REACHED in question.question_md and said in question.question_md and question.status == "pending"
    assert (row.status, blocked_code(row)) == ("blocked", QUESTION) and SPEND_HOLD_KEY not in row.runtime_ref
    assert _release(new_session, ticket) is False
    assert _row(new_session, ticket).status == "blocked"


def test_a_ticket_the_limit_stops_twice_asks_its_owner(new_session, ticket, questions, monkeypatch):
    h.set_limit(new_session, ticket.ws, daily=5)
    _launch(monkeypatch, ticket, _stopped(READ))
    assert _release(new_session, ticket) is True
    _start_again(new_session, ticket)

    _launch(monkeypatch, ticket, _stopped(READ))

    assert STOPPED_BEFORE in questions()[0].question_md
    assert _release(new_session, ticket) is False


def test_a_ticket_whose_owner_cannot_be_asked_is_blocked_with_the_reason(new_session, ticket, questions, monkeypatch):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("the question could not be written")

    monkeypatch.setattr("modules.tools.discovery.handlers_asks.stage_question", broken)
    h.set_limit(new_session, ticket.ws, daily=5)
    _launch(monkeypatch, ticket, _stopped(SENT))
    row = _row(new_session, ticket)
    assert row.status == "blocked" and "SLACK_SEND_MESSAGE" in row.blocked_reason and questions() == []
    assert SPEND_HOLD_KEY not in row.runtime_ref and row.runtime_ref[LIMIT_STOPS_KEY] == 1
    assert _release(new_session, ticket) is False


def test_the_owners_answer_starts_the_ticket_again(new_session, ticket, questions, monkeypatch):
    from api.approval_grants import apply_question_answer
    from core.models.approval_grants import ApprovalGrant

    monkeypatch.setattr("api.approval_grants._confirm_answer_into_chat", lambda *_a, **_k: None)
    h.set_limit(new_session, ticket.ws, daily=5)
    _launch(monkeypatch, ticket, _stopped(SENT))
    s = new_session()
    grant = s.query(ApprovalGrant).filter(ApprovalGrant.id == questions()[0].id).one()
    outcome = asyncio.run(apply_question_answer(s, grant, answer_text=RUN_AGAIN, answered_by="owner"))
    s.close()
    assert outcome.resumed is True and _row(new_session, ticket).status == "assigned"


def test_a_run_that_was_replaced_holds_nothing(new_session, ticket, monkeypatch):
    _launch(monkeypatch, ticket, run_id="a-run-that-was-replaced")
    assert _row(new_session, ticket).status == "in_progress"


def test_a_limit_that_only_warns_starts_the_ticket(new_session, ticket, monkeypatch):
    h.set_limit(new_session, ticket.ws, daily=1, hard_stop=False)
    assert len(_launch(monkeypatch, ticket, {"status": "success", "result": "There are 4 open tickets."})) == 1
    assert _row(new_session, ticket).status != "blocked"
