"""PRD-299 US-301 (analytics): what a server key holding analytics:read reads of the activity feed.

Through POST /api/v1/mcp with real keys, on a workspace with a visitor's chat, two tickets (one done, one
blocked with a stored error), a failed Playbook run and an agent's failed routine whose report is a file on the
volume; and another workspace with a chat and a ticket of its own:

- a key holding analytics:read alone reads the chat by its title (its id, kind, status and times), never its
  first words or which agent it was with, and no other kind: the total counts only the chat;
- each other kind is read only with its scope (tasks:read, playbooks:read, agents:read); a stored failure reads
  as one fixed sentence, a routine gives no link to its report's file, and an agent is named only with
  agents:read;
- a type filter naming a kind the key does not read answers nothing of it, with a note naming the scope;
- another workspace's entries never appear; a key without analytics:read is refused;
- off a key's turn the feed answers as before.

agent_reports has no SQLAlchemy model: the routine's query reads it, so the module's engine builds it
(``helpers_harness_runs.agent_reports_engine``).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.activity_key_view import CHAT_FIELDS, FAILED_TEXT, NOT_READ_NOTE
from tests.helpers_harness_runs import agent_reports_engine
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import seed_playbook

FEED = "platform_get_activity_feed"
ANALYTICS = ("mcp:connect", "analytics:read")
EVERY_KIND = ("mcp:connect", "analytics:read", "tasks:read", "playbooks:read", "agents:read")
TICKETS_ONLY = ("mcp:connect", "analytics:read", "tasks:read")
TABLES = ("tool_execution_logs", "messages", "chats", "agent_reports", "heartbeat_results", "recipe_executions",
          "workflow_recipes", "board_tasks", "agents", "sdk_api_keys")
FIRST_WORDS = "Hi, I am Vera and my order is late"
STORED_ERROR = "the host at 10.0.0.9 refused"
AGENT = "Concierge"
REPORT_PATH = "reports/concierge/r.md"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it; builds agent_reports where the models did not
    yield from agent_reports_engine()


def _now():
    """Naive UTC a few minutes ago, inside the feed's window."""
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=5)


def _agent(s, ws, name):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status) VALUES (:n, 'custom', CAST(:w AS uuid), "
        "'active') RETURNING id"), {"n": name, "w": ws}).scalar()


def _visitor(s):
    tag = uuid.uuid4().hex[:12]
    return s.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, 'Vera', true) RETURNING id"),
        {"u": f"prd299-feed-{tag}", "e": f"prd299-feed-{tag}@example.invalid"}).scalar()


def _chat(s, ws, person, title, agent):
    from core.models.core import Chat, Message

    chat = Chat(user_id=person, workspace_id=UUID(ws), title=title, widget_key_id=uuid.uuid4(),
                last_context={"agent_id": agent, "agent_name": AGENT}, created_at=_now(), updated_at=_now())
    s.add(chat)
    s.flush()
    s.add(Message(chat_id=chat.id, workspace_id=UUID(ws), role="user", parts=[{"type": "text", "text": FIRST_WORDS}]))
    return str(chat.id)


def _ticket(s, ws, title, status, agent, **columns):
    from core.models.core import BoardTask

    task = BoardTask(workspace_id=UUID(ws), title=title, status=status, priority="low", assigned_agent_id=agent,
                     started_at=datetime.now(timezone.utc) - timedelta(minutes=5), **columns)
    s.add(task)
    s.flush()
    return task.id


def _failed_run(s, ws, agent):
    from core.models.core import RecipeExecution

    playbook = seed_playbook(s, ws, "Morning prep", [{"step_number": 1, "prompt_template": "Prep", "agent_id": agent}])
    s.add(RecipeExecution(execution_id=f"prd299-{uuid.uuid4().hex[:10]}", recipe_id=playbook, workspace_id=UUID(ws),
                          status="failed", error_message=STORED_ERROR, started_at=_now()))


def _failed_routine(s, ws, agent):
    beat = s.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, findings, created_at) VALUES "
        "('agent', :sid, CAST(:w AS uuid), 'error', CAST(:f AS jsonb), :at) RETURNING id"),
        {"sid": str(agent), "w": ws, "f": json.dumps([{"check": "error", "detail": STORED_ERROR}]), "at": _now()})
    s.execute(text(
        "INSERT INTO agent_reports (workspace_id, agent_id, agent_name, heartbeat_result_id, report_type, title, "
        "status, file_path) VALUES (CAST(:w AS uuid), :a, :n, :h, 'standup', 'Heartbeat', 'critical', :p)"),
        {"w": ws, "a": agent, "n": AGENT, "h": beat.scalar(), "p": REPORT_PATH})


def _seed(new_session, ws, other):
    s = new_session()
    agent, visitor = _agent(s, ws, AGENT), _visitor(s)
    ids = {"agent": agent, "visitor": visitor, "chat": _chat(s, ws, visitor, "Late order for table nine", agent),
           "done": _ticket(s, ws, "Bake the bread", "done", agent, result="Bread baked"),
           "blocked": _ticket(s, ws, "Fix the oven", "blocked", agent, error_message=STORED_ERROR)}
    _failed_run(s, ws, agent)
    _failed_routine(s, ws, agent)
    theirs = _agent(s, other, "Elsewhere agent")
    _chat(s, other, visitor, "Elsewhere chat", theirs)
    _ticket(s, other, "Elsewhere ticket", "done", theirs, result="Elsewhere result")
    s.commit()
    s.close()
    return ids


@pytest.fixture
def floor(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-feed"), make_workspace(new_session, "prd299-feed-other")
    ids = _seed(new_session, ws, other)
    yield NS(ws=ws, other=other, ids=ids, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)
    s = new_session.sweep()
    s.execute(text("DELETE FROM users WHERE id = :id"), {"id": ids["visitor"]})
    s.commit()
    s.close()


def _feed(floor, scopes, **params):
    key = mint_server_key(floor.new_session, floor.ws, scopes)["key"]
    reply = call_tool(floor.client, key, "run_action", {"action": FEED, "params": params})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply), tool_text(reply)


def _by_type(answer):
    found = {}
    for item in answer["items"]:
        found = {**found, item["type"]: [*found.get(item["type"], []), item]}
    return found


def test_a_key_holding_analytics_read_alone_reads_the_chat_by_its_title(floor):
    answer, said = _feed(floor, ANALYTICS)
    assert [item["type"] for item in answer["items"]] == ["chat"] and answer["total"] == 1
    chat = answer["items"][0]
    assert tuple(chat) == CHAT_FIELDS
    assert (chat["id"], chat["name"]) == (floor.ids["chat"], "Late order for table nine")
    for unseen in ("Vera", AGENT, "Elsewhere", "Bake the bread"):
        assert unseen not in said, unseen


def test_each_other_kind_is_read_with_its_scope_and_a_stored_failure_as_one_sentence(floor):
    answer, said = _feed(floor, EVERY_KIND)
    kinds = _by_type(answer)
    assert set(kinds) == {"chat", "task", "recipe", "routine"} and answer["total"] == 5
    blocked = next(item for item in kinds["task"] if item["name"] == "Fix the oven")
    assert (blocked["error_message"], blocked["summary"]) == (FAILED_TEXT, FAILED_TEXT)
    assert (kinds["recipe"][0]["error_message"], kinds["recipe"][0]["summary"]) == (FAILED_TEXT, FAILED_TEXT)
    routine = kinds["routine"][0]
    assert (routine["error_message"], routine["source_url"]) == (FAILED_TEXT, None)
    assert blocked["agent"]["name"] == AGENT
    for unseen in ("10.0.0.9", REPORT_PATH, "Elsewhere", "Vera"):
        assert unseen not in said, unseen


def test_an_agent_is_named_only_to_a_key_that_also_holds_agents_read(floor):
    answer, said = _feed(floor, TICKETS_ONLY)
    assert {item["type"] for item in answer["items"]} == {"chat", "task"} and answer["total"] == 3
    done = next(item for item in answer["items"] if item.get("name") == "Bake the bread")
    assert (done["agent"], done["agents"]) == ({"id": floor.ids["agent"]}, [{"id": floor.ids["agent"]}])
    assert done["summary"] == "Bread baked"
    assert AGENT not in said


def test_a_type_filter_naming_a_kind_the_key_does_not_read_answers_none_with_a_note(floor):
    answer, _ = _feed(floor, ANALYTICS, type="task,recipe")
    assert (answer["items"], answer["total"]) == ([], 0)
    assert answer["notes"] == [NOT_READ_NOTE.format(kind="task", scope="tasks:read"),
                               NOT_READ_NOTE.format(kind="recipe", scope="playbooks:read")]
    mixed, _ = _feed(floor, ANALYTICS, type="chat,routine")
    assert [item["type"] for item in mixed["items"]] == ["chat"]
    assert mixed["notes"] == [NOT_READ_NOTE.format(kind="routine", scope="agents:read")]


def test_a_key_without_analytics_read_is_refused(floor):
    key = mint_server_key(floor.new_session, floor.ws, ("mcp:connect", "tasks:read"))["key"]
    reply = call_tool(floor.client, key, "run_action", {"action": FEED, "params": {}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)


def test_off_a_keys_turn_the_feed_answers_as_before(floor):
    from modules.tools.discovery.handlers_activity import get_activity_feed

    s = floor.new_session()
    try:
        answer = asyncio.run(get_activity_feed(s, UUID(floor.ws), {}))
    finally:
        s.close()
    kinds = _by_type(answer)
    assert kinds["chat"][0]["summary"] == FIRST_WORDS and kinds["chat"][0]["agent"]["name"] == AGENT
    blocked = next(item for item in kinds["task"] if item["name"] == "Fix the oven")
    assert blocked["error_message"] == STORED_ERROR
    assert kinds["routine"][0]["source_url"] == f"/deliverables/explorer?path={REPORT_PATH}"
