"""PRD-299 Wave 2, US-203 (section 5.6): a server key holding agents:chat chats with a lean agent over MCP.

``chat_with_agent`` (services/mcp_server/chat.py) is PRD-274's keyed chat turn: it runs ``api.chat._chat_turn``,
the turn ``POST /api/chat`` runs for a server key, with every rule of it. Through POST /api/v1/mcp, with
real keys:

- it is listed only to a key holding agents:chat, and refused without it in the executor's words;
- a turn with a lean agent answers with the reply's text, the chat's id and the reply's id, and the chat is
  the key's service user's; chat_id continues it; another key's chat is refused;
- Auto, an agent that is not lean, an integer id, another workspace's agent, a model off the key's list,
  an end user with no consent and a person's mode are each refused in the REST turn's words, saving nothing;
- the same idempotency_key runs the turn once; a repeat while it runs is refused in the turn's words;
- inside the turn it is the server key's turn, its own (it stores no memory), and an action the agent's
  tools grant but the key's scopes do not open is refused by the executor's gate (SERVER_KEY_REFUSAL);
- a turn past the tool's wait answers that it is still running, goes on to its end, and its
  idempotency_key then reads its answer.

The route runs as in production with its model stood in for, as tests/test_afp_w1_chat_turn_idempotency.py
stands in: the chat service's own turn runs (its marks, its lean grants, its reply id), and only the agent's
reply inside it (``_stream_response_with_agent_scoped``) is the test's. The detached turn and its end-of-turn
hooks are the real ones.
"""
from __future__ import annotations

import asyncio
import functools
import json
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api import chat, chat_server_key, chat_turn_keys
from consumers.chatbot import ChatService, StreamingChatService
from consumers.chatbot.reply_id import says_its_replys_id
from consumers.chatbot.streaming import get_streaming_handler
from core.models.chat_turn_keys import DONE, RUNNING, ChatTurnKey
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services import chat_turns
from services.mcp_server import chat as chat_tool
from services.mcp_server.caller import (
    ARGUMENTS_BOUND,
    MAX_ARGUMENTS_CHARS,
    MAX_WRITE_ARGUMENTS_CHARS,
    KeyCaller,
    KeyCallRefused,
    KeyTool,
)
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

TOOL = chat_tool.CHAT_TOOL
CHATS = ("mcp:connect", "agents:chat")
READS = ("mcp:connect", "tasks:read")
LEAN = {"runtime_profile": "lean"}
ASKED = "Roll for the gate."
ANSWER = "The gate opens on a 14."
TURN_FAILURE = "The agent could not answer just now."
TURN_FAILURE_CODE = "provider_unavailable"
# The lean agent's own tools grant this read (consumers.chatbot.lean_turn.LEAN_CORE_TOOLS); documents:read opens it.
GRANTED_NOT_OPENED = "platform_search_documents"
SLOW_SECONDS = 2.5
SHORT_WAIT = 1.0  # past the turn's start and its chat-id frame, short of its answer
TABLES = ("chat_turn_keys", "tool_execution_logs", "messages", "chats", "agents", "sdk_api_keys")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    with eng.begin() as conn:  # a test database built before these
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS model_allow_list JSONB"))
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS service_user_id INTEGER "
                          "REFERENCES users(id) ON DELETE SET NULL"))
        conn.execute(text("ALTER TABLE chats ADD COLUMN IF NOT EXISTS end_user_id VARCHAR(128)"))
    ChatTurnKey.__table__.create(eng, checkfirst=True)
    yield eng
    eng.dispose()


def _agent(s, ws, name, configuration, system=False):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, public_id, is_system_agent, slug) "
        "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST(:c AS json), gen_random_uuid(), :sys, :slug) "
        "RETURNING public_id"),
        {"n": name, "w": ws, "c": json.dumps(configuration), "sys": system,
         "slug": f"auto-{ws}" if system else None}).scalar()


def _drop(new_session, ws):
    s = new_session.sweep()
    users = s.execute(text("SELECT service_user_id FROM sdk_api_keys WHERE workspace_id = CAST(:id AS uuid) "
                           "AND service_user_id IS NOT NULL"), {"id": ws}).scalars().all()
    s.close()
    drop_workspace(new_session, ws, TABLES)
    if users:
        s = new_session.sweep()
        s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": list(users)})
        s.commit()
        s.close()


@pytest.fixture
def lean_on(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)


@pytest.fixture
def workspace(new_session, lean_on):
    """A workspace with a lean agent, an agent that is not lean and its Auto; another workspace's lean agent."""
    ws, other = make_workspace(new_session, "prd299-w2-chat"), make_workspace(new_session, "prd299-w2-chat-other")
    s = new_session()
    agents = NS(gm=str(_agent(s, ws, "GM", LEAN)), generalist=str(_agent(s, ws, "Generalist", {})),
                auto=str(_agent(s, ws, "Auto", LEAN, system=True)), theirs=str(_agent(s, other, "GM", LEAN)))
    s.commit()
    s.close()
    yield ws, agents
    _drop(new_session, ws)
    _drop(new_session, other)


@pytest.fixture
def route(monkeypatch):
    """The chat route with its model stood in for. The chat service's own turn runs (its marks, its lean
    grants, the reply's id on its chat-id frame); inside it, the stand-in records whose turn it is, calls the
    executor as the agent would call an action its tools grant, answers ``ANSWER`` and saves it as the real
    service does. ``ran.mode`` makes it fail with an error line, or answer slowly."""
    ran = NS(turns=[], seen=[], mode="answer")

    class _TheModel(StreamingChatService):
        def __init__(self, db, workspace_id=None):
            self.db, self.workspace_id = db, workspace_id
            self.widget_mode, self.widget_scopes, self.widget_team, self.widget_agent_lock = False, (), None, None
            self.streaming_handler = get_streaming_handler()
            self.chat_service = ChatService(db)

        @says_its_replys_id
        async def _stream_response_with_agent_scoped(self, chat_id, messages, agent_id, user_id, **kwargs):
            ran.turns.append(chat_id)
            handler = self.streaming_handler
            yield handler.format_aisdk_chat_id(chat_id)
            ran.seen.append(await _whose_turn(self.db, self.workspace_id, agent_id, chat_id))
            if ran.mode == "error":
                yield handler.format_aisdk_error(TURN_FAILURE, code=TURN_FAILURE_CODE)
                return
            if ran.mode == "slow":
                await asyncio.sleep(SLOW_SECONDS)
            yield handler.format_aisdk_text(ANSWER)
            yield handler.format_aisdk_finish()
            self.chat_service.save_message(chat_id=chat_id, role="assistant", workspace_id=self.workspace_id,
                                           parts=[{"type": "text", "text": ANSWER}], context_trace={})

    class _Queue:
        @asynccontextmanager
        async def acquire(self, key):
            yield

    async def _lane(db, ctx, request, message_text, history_length, before=""):
        return NS(agent_id=request.agentId, assessment=None, dashboards_model=None, session_agent=False, suggest_mission=False)

    async def _no_apps(*args, **kwargs):
        return True

    local = chat_turns.TurnRegistry()
    local._redis_resolved = True  # never dial Redis in tests
    monkeypatch.setattr(chat, "StreamingChatService", _TheModel)
    monkeypatch.setattr(chat, "get_session_queue", lambda: _Queue())
    monkeypatch.setattr(chat, "_turn_lane", _lane)
    monkeypatch.setattr(chat, "apps_skipped", _no_apps)
    monkeypatch.setattr(chat, "turn_history", lambda *args, **kwargs: [])
    monkeypatch.setattr(chat, "run_detached_turn", functools.partial(chat_turns.run_detached_turn, registry=local))
    return ran


async def _whose_turn(db, workspace_id, agent_id, chat_id):
    """Inside the turn: whose turn it is, and what the executor answers the agent's call of an action its
    own tools grant."""
    from core.security.end_user_turn import on_a_keys_own_turn
    from core.security.lean_grants import lean_turn
    from core.security.surface import keyed_turn, server_key_principal, server_key_turn
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    called = await UnifiedToolExecutor(db).execute_tool(
        tool_name="platform_execute", parameters={"action": GRANTED_NOT_OPENED, "params": {"query": "gate"}},
        agent_id=agent_id, workspace_id=workspace_id, caller_context={"conversation_id": chat_id})
    return NS(server_key=server_key_turn(), keyed=keyed_turn(), principal=server_key_principal(),
              keys_own=on_a_keys_own_turn(), lean=lean_turn(), called=called)


@pytest.fixture
def client(monkeypatch):
    return route_client(monkeypatch)


def _call(client, key, **arguments):
    return call_tool(client, key, TOOL, arguments)


def _count(new_session, statement, **params):
    s = new_session()
    try:
        return s.execute(text(statement), params).scalar()
    finally:
        s.close()


def _messages(new_session, ws):
    return _count(new_session, "SELECT count(*) FROM messages WHERE workspace_id = CAST(:w AS uuid)", w=ws)


def _service_user(new_session, key_id):
    return _count(new_session, "SELECT service_user_id FROM sdk_api_keys WHERE id = CAST(:k AS uuid)", k=str(key_id))


def _settled(new_session, ws, seconds=5.0):
    """Waits until no turn of the workspace's keys is still recorded as running; how many are done."""
    until = time.monotonic() + seconds
    while _count(new_session, "SELECT count(*) FROM chat_turn_keys WHERE workspace_id = CAST(:w AS uuid) "
                              "AND state = :s", w=ws, s=RUNNING) and time.monotonic() < until:
        time.sleep(0.05)
    return _count(new_session, "SELECT count(*) FROM chat_turn_keys WHERE workspace_id = CAST(:w AS uuid) "
                               "AND state = :s", w=ws, s=DONE)


# ── who may call it ─────────────────────────────────────────────────────────

def test_it_is_listed_only_to_a_key_holding_agents_chat(new_session, workspace, client):
    ws, _ = workspace
    holder = list_tools(client, mint_server_key(new_session, ws, CHATS)["key"])
    tool = next(listed for listed in holder if listed["name"] == TOOL)
    assert tool["inputSchema"]["required"] == ["agent_id", "message"]
    assert set(tool["inputSchema"]["properties"]) == set(chat_tool.ARGUMENTS)
    assert tool["annotations"]["readOnlyHint"] is False
    reader = list_tools(client, mint_server_key(new_session, ws, READS)["key"], list_all=True)
    assert TOOL not in [listed["name"] for listed in reader]


def test_a_key_without_agents_chat_is_refused_in_the_executors_words_and_nothing_runs(new_session, workspace,
                                                                                    client, route):
    ws, agents = workspace
    reply = _call(client, mint_server_key(new_session, ws, READS)["key"], agent_id=agents.gm, message=ASKED)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert route.turns == [] and _messages(new_session, ws) == 0


# ── the turn ────────────────────────────────────────────────────────────────

def test_a_key_chats_with_a_lean_agent_as_its_own_service_user(new_session, workspace, client, route):
    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)
    reply = _call(client, key["key"], agent_id=agents.gm, message=ASKED)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["reply"], answer["agent_id"], route.turns) == (ANSWER, agents.gm, [answer["chat_id"]])
    owner = _count(new_session, "SELECT user_id FROM chats WHERE id = CAST(:c AS uuid) AND workspace_id = "
                                "CAST(:w AS uuid)", c=answer["chat_id"], w=ws)
    assert owner is not None and owner == _service_user(new_session, key["id"])
    saved = _count(new_session, "SELECT parts::text FROM messages WHERE id = CAST(:m AS uuid) AND chat_id = "
                                "CAST(:c AS uuid) AND role = 'assistant'", m=answer["message_id"], c=answer["chat_id"])
    assert ANSWER in saved and _messages(new_session, ws) == 2  # the key's message and the reply


def test_chat_id_continues_the_keys_own_chat(new_session, workspace, client, route):
    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)["key"]
    first = tool_json(_call(client, key, agent_id=agents.gm, message=ASKED))
    again = tool_json(_call(client, key, agent_id=agents.gm, message="And the second gate?", chat_id=first["chat_id"]))
    assert again["chat_id"] == first["chat_id"] and again["message_id"] != first["message_id"]
    assert _count(new_session, "SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid)", w=ws) == 1
    assert _messages(new_session, ws) == 4


def test_another_keys_chat_is_refused_in_the_turns_words(new_session, workspace, client, route):
    from services.rooms.access import ACCESS_DENIED

    ws, agents = workspace
    mine = tool_json(_call(client, mint_server_key(new_session, ws, CHATS)["key"], agent_id=agents.gm, message=ASKED))
    reply = _call(client, mint_server_key(new_session, ws, CHATS)["key"], agent_id=agents.gm, message=ASKED,
                  chat_id=mine["chat_id"])
    assert (reply["isError"], tool_text(reply)) == (True, ACCESS_DENIED)
    assert _messages(new_session, ws) == 2


def test_each_refusal_of_the_rest_turn_is_the_tools_answer_and_saves_nothing(new_session, workspace, client, route):
    from api.end_user_memory import NO_CONSENT

    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)["key"]
    model = "claude-haiku-5-5"
    refusals = [
        ({"agent_id": agents.auto}, chat_server_key.NAME_A_LEAN_AGENT),
        ({"agent_id": agents.generalist}, chat_server_key.NAME_A_LEAN_AGENT),
        ({"agent_id": agents.theirs}, chat_server_key.NAME_A_LEAN_AGENT),
        ({"agent_id": 7}, chat_server_key.NAME_IT_BY_PUBLIC_ID),
        ({"agent_id": "GM"}, chat_server_key.NAME_IT_BY_PUBLIC_ID),
        ({"agent_id": agents.gm, "model": model}, f"{model} is not on this key's model allow-list."),
        ({"agent_id": agents.gm, "end_user_id": "learner-7"}, NO_CONSENT),
        ({"agent_id": agents.gm, "missionMode": True}, chat_tool.ONLY_THESE),
        ({"agent_id": agents.gm, "message": "  "}, chat_tool.NO_MESSAGE),
    ]
    for arguments, sentence in refusals:
        reply = _call(client, key, **{"message": ASKED, **arguments})
        assert (reply["isError"], tool_text(reply)) == (True, sentence), arguments
    assert route.turns == [] and _messages(new_session, ws) == 0
    assert _count(new_session, "SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid)", w=ws) == 0


def test_an_error_line_in_the_turn_is_a_failure_in_the_turns_words(new_session, workspace, client, route):
    ws, agents = workspace
    route.mode = "error"
    reply = _call(client, mint_server_key(new_session, ws, CHATS)["key"], agent_id=agents.gm, message=ASKED)
    assert (reply["isError"], tool_text(reply)) == (True, TURN_FAILURE)


# ── once per idempotency_key ────────────────────────────────────────────────

def test_the_same_idempotency_key_runs_the_turn_once(new_session, workspace, client, route):
    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)["key"]
    first = tool_json(_call(client, key, agent_id=agents.gm, message=ASKED, idempotency_key="turn-1"))
    assert _settled(new_session, ws) == 1
    again = tool_json(_call(client, key, agent_id=agents.gm, message=ASKED, idempotency_key="turn-1"))
    assert again == first and len(route.turns) == 1
    assert _messages(new_session, ws) == 2


def test_a_repeat_while_the_turn_runs_is_refused_in_the_turns_words(new_session, workspace, client, route):
    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)
    arguments = {"agent_id": agents.gm, "message": ASKED, "idempotency_key": "turn-2"}
    ctx = NS(workspace_id=uuid.UUID(ws), api_key_id=key["id"])
    s = new_session()
    try:  # the first request holds the key while its turn runs
        held = chat_turn_keys.claim(s, ctx, "turn-2", chat_turn_keys.request_hash(chat_tool.chat_request(arguments)))
    finally:
        s.close()
    assert isinstance(held, uuid.UUID)
    reply = _call(client, key["key"], **arguments)
    assert (reply["isError"], tool_text(reply)) == (True, chat_turn_keys.STILL_RUNNING)
    assert route.turns == [] and _messages(new_session, ws) == 0


# ── on the key's turn ───────────────────────────────────────────────────────

def test_inside_the_turn_it_is_the_keys_own_turn_and_its_scopes_bound_the_agent(new_session, workspace, client,
                                                                                route):
    ws, agents = workspace
    key = mint_server_key(new_session, ws, CHATS)
    assert tool_json(_call(client, key["key"], agent_id=agents.gm, message=ASKED))["reply"] == ANSWER
    (seen,) = route.seen
    assert (seen.server_key, seen.keyed, seen.principal) == (True, True, f"sdk:{key['id']}")
    assert seen.keys_own is True and seen.lean is True  # no end user: it stores no memory; the agent's grants hold
    assert seen.called["success"] is False and seen.called["error"] == SERVER_KEY_REFUSAL


def test_a_chat_turns_surface_keeps_a_keys_mark_and_changes_nothing_else():
    from core.security.surface import (SERVER_KEY, chat_turn_surface, server_key_principal, server_key_turn,
                                       turn_surface, widget_scopes, widget_turn)

    surface_of = chat_turn_surface
    with turn_surface(SERVER_KEY, CHATS, key="sdk:test"):
        with surface_of(False, (), None, None):
            assert (server_key_turn(), server_key_principal()) == (True, "sdk:test")
        with surface_of(True, ("chat",), None, None):  # a widget's turn is a widget's, as before
            assert (widget_turn(), server_key_turn(), widget_scopes()) == (True, False, frozenset({"chat"}))
    with surface_of(False, ("chat",), None, None):  # a person's turn carries no mark, as before
        assert (widget_turn(), server_key_turn()) == (False, False)
    with surface_of(True, ("chat",), None, None):
        assert widget_turn() is True


# ── how long it waits, and how much it takes ────────────────────────────────

def _caller(new_session, ws):
    key = mint_server_key(new_session, ws, CHATS)
    ctx = NS(workspace_id=uuid.UUID(ws), auth_type="sdk_key", api_key_id=key["id"],
             user=NS(id=f"sdk:{key['id']}", email=None, clerk_user_id=None, system_role="service"))
    return KeyCaller(workspace_id=uuid.UUID(ws), scopes=CHATS, principal=f"sdk:{key['id']}", request_context=ctx)


def _run_to_the_end(caller, arguments):
    """The tool through the runner, on the key's turn; then the turn it left running, and its end-of-turn hook."""
    from services.mcp_server.runner import run_tool

    async def run():
        answer = await run_tool(KeyTool(TOOL), arguments, caller)
        others = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        await asyncio.gather(*others, return_exceptions=True)
        return answer

    return asyncio.run(run())


def test_a_turn_past_the_wait_is_still_running_goes_on_and_its_key_reads_its_answer(new_session, workspace, route,
                                                                                   monkeypatch):
    ws, agents = workspace
    monkeypatch.setattr(chat_tool, "TURN_WAIT_SECONDS", SHORT_WAIT)
    route.mode = "slow"
    caller = _caller(new_session, ws)
    arguments = {"agent_id": agents.gm, "message": ASKED, "idempotency_key": "turn-3"}
    waited = _run_to_the_end(caller, arguments)
    assert waited["success"] is False and "is still running" in waited["error"] and "idempotency_key" in waited["error"]
    assert len(route.turns) == 1 and f"in chat {route.turns[0]}" in waited["error"]
    assert _settled(new_session, ws) == 1 and _messages(new_session, ws) == 2  # it went on, and answered
    read = _run_to_the_end(caller, arguments)
    assert read["success"] is True and read["result"]["reply"] == ANSWER and len(route.turns) == 1
    assert read["result"]["chat_id"] == route.turns[0] and read["result"]["message_id"] is not None


def test_its_arguments_fit_a_chat_message_under_the_routes_bound_on_a_write():
    assert MAX_ARGUMENTS_CHARS < chat_tool.MAX_CHAT_ARGUMENTS_CHARS <= MAX_WRITE_ARGUMENTS_CHARS
    caller = KeyCaller(workspace_id=None, scopes=CHATS, principal="sdk:test")
    long = {"agent_id": str(uuid.uuid4()), "message": "x" * MAX_ARGUMENTS_CHARS}
    assert caller.resolve_parameters(KeyTool(TOOL), long) == long
    with pytest.raises(KeyCallRefused) as refused:
        caller.resolve_parameters(KeyTool(TOOL), {"message": "x" * (chat_tool.MAX_CHAT_ARGUMENTS_CHARS + 1)})
    assert str(refused.value) == ARGUMENTS_BOUND.format(bound=chat_tool.MAX_CHAT_ARGUMENTS_CHARS)
