"""PRD-299 US-103 (agents): a server key holding agents:read reads its workspace's agents over MCP.

No keyed REST route reads agents, so the bar is the owner's view, less what no key reads. Through
POST /api/v1/mcp:

- platform_list_agents and platform_get_agent answer the owner's view: the model settings, the persona's
  preview, the heartbeat, the tags; never a session agent's working directory (a folder on its person's
  computer); another workspace's agent is never listed or read;
- platform_get_agent_heartbeat answers the heartbeat as the owner set it; platform_recommend_agent ranks
  only the workspace's own agents;
- platform_fleet_status answers each agent's line, naming what it works on only where the key also holds
  that work's scope (a board ticket is tasks:read's), and counting open questions, never naming them;
- a key without agents:read is listed none of them and is refused each;
- a widget turn holding agents:read keeps the visitor's view.

The patterns are tests/test_prd299_w1_key_reads_tasks.py (the route, real keys, the second workspace) and
tests/test_prd299_w1_server_key_surface.py (the agent handlers on a key's turn).
"""
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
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

AGENTS = ("mcp:connect", "agents:read")
AGENTS_AND_BOARD = ("mcp:connect", "agents:read", "tasks:read")
PRIVATE = "£42k"
FOLDER = "/home/chef/offers"
TABLES = ("tool_execution_logs", "approval_grants", "board_tasks", "agents", "sdk_api_keys")
OFFERED = ("platform_fleet_status", "platform_get_agent", "platform_get_agent_heartbeat", "platform_list_agents",
           "platform_recommend_agent")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _agent(s, ws, name, configuration, persona=None):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, description, configuration, model_config, "
        "custom_persona_prompt, tags) VALUES (:n, 'custom', CAST(:w AS uuid), 'active', :d, CAST(:c AS json), "
        "CAST(:m AS json), :p, CAST(:t AS json)) RETURNING id"),
        {"n": name, "w": ws, "d": f"{name} for the kitchen", "c": json.dumps(configuration),
         "m": json.dumps({"model_id": "openai/gpt-4o-mini", "provider": "openrouter", "temperature": 0.3}),
         "p": persona, "t": json.dumps(["hr"])}).scalar()


def _seed(new_session, ws, prefix=""):
    """A recruiter (an API agent with a heartbeat) at work on #0007, which waits on a question; a writer
    (a session agent with a working directory)."""
    s = new_session()
    heartbeat = {"heartbeat": {"enabled": True, "interval_minutes": 60, "prompt": f"Check offers at {PRIVATE}",
                               "notification_channel": "in_app"}}
    recruiter = _agent(s, ws, f"{prefix}Recruiter", heartbeat, persona=f"Never offer over {PRIVATE}")
    writer = _agent(s, ws, f"{prefix}Writer", {"runtime": "cli", "provider": "claude", "model": "sonnet",
                                               "working_directory": FOLDER})
    task = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, assigned_agent_id, workspace_seq, "
        "started_at, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'in_progress', 'high', :a, 7, "
        "now(), 'api_key', 'sdk:test') RETURNING id"), {"w": ws, "t": f"Offer letter at {PRIVATE}", "a": recruiter},
    ).scalar()
    s.execute(text(
        "INSERT INTO approval_grants (workspace_id, subject_type, subject_id, status, kind, question_md, agent_id) "
        "VALUES (CAST(:w AS uuid), 'board_task', :t, 'pending', 'question', :q, :a)"),
        {"w": ws, "t": str(task), "q": f"Is {PRIVATE} the ceiling?", "a": recruiter})
    s.commit()
    s.close()
    return {"recruiter": recruiter, "writer": writer, "task": task}


@pytest.fixture
def team(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-agents"), make_workspace(new_session, "prd299-agents-other")
    ids, elsewhere = _seed(new_session, ws), _seed(new_session, other, prefix="Elsewhere ")
    key = mint_server_key(new_session, ws, AGENTS)
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "key": key["key"], "client": route_client(monkeypatch),
           "new_session": new_session}
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(team, name, arguments=None, key=None):
    reply = call_tool(team["client"], key or team["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(team, name, params=None, key=None):
    return _call(team, "run_action", {"action": name, "params": params or {}}, key=key)


def test_a_key_lists_its_workspaces_agents_as_the_owner_does_less_a_sessions_folder(team):
    listed = _call(team, "platform_list_agents")
    rows = {row["name"]: row for row in listed["agents"]}
    assert set(rows) == {"Recruiter", "Writer"} and listed["count"] == 2
    recruiter, writer = rows["Recruiter"], rows["Writer"]
    assert recruiter["id"] == team["ids"]["recruiter"] and recruiter["has_persona"] is True
    assert (recruiter["temperature"], recruiter["tags"], recruiter["heartbeat_enabled"]) == (0.3, ["hr"], True)
    assert (writer["runtime"], writer["provider"], writer["model_id"]) == ("cli", "claude", "sonnet")
    assert "working_directory" not in writer and FOLDER not in str(listed)
    assert "Elsewhere" not in str(listed)
    assert {row["name"] for row in _run(team, "platform_list_agents")["agents"]} == {"Recruiter", "Writer"}


def test_a_key_reads_an_agent_its_persona_preview_and_heartbeat_by_name_and_by_run_action(team):
    agent = _call(team, "platform_get_agent", {"agent_id": team["ids"]["recruiter"]})["agent"]
    assert agent["system_prompt_preview"] == f"Never offer over {PRIVATE}" and agent["has_system_prompt"] is True
    assert agent["heartbeat"]["prompt"] == f"Check offers at {PRIVATE}" and agent["temperature"] == 0.3
    assert agent["description"] == "Recruiter for the kitchen" and "can_run" in agent
    by_name = _run(team, "platform_get_agent", {"agent_name": "Writer"})["agent"]
    assert by_name["id"] == team["ids"]["writer"] and FOLDER not in str(by_name)
    heartbeat = _call(team, "platform_get_agent_heartbeat", {"agent_id": team["ids"]["recruiter"]})
    assert heartbeat["heartbeat"]["prompt"] == f"Check offers at {PRIVATE}" and heartbeat["is_configured"] is True
    again = _run(team, "platform_get_agent_heartbeat", {"agent_name": "Recruiter"})
    assert again["heartbeat"]["notification_channel"] == "in_app"


def test_another_workspaces_agent_is_never_read_or_recommended(team):
    for name in ("platform_get_agent", "platform_get_agent_heartbeat"):
        for params in ({"agent_id": team["elsewhere"]["recruiter"]}, {"agent_name": "Elsewhere Recruiter"}):
            reply = call_tool(team["client"], team["key"], name, params)
            assert "Elsewhere" not in tool_text(reply) and PRIVATE not in tool_text(reply)
    ranked = _call(team, "platform_recommend_agent", {"objective": "write an offer letter", "limit": 10})
    assert {row["name"] for row in ranked["candidates"]} <= {"Recruiter", "Writer"} and ranked["considered"] == 2
    assert "Elsewhere" not in str(ranked)


def test_the_fleet_names_a_tickets_work_only_with_tasks_read_and_never_names_a_question(team):
    fleet = _call(team, "platform_fleet_status")
    assert any(line.startswith("Recruiter — blocked: awaiting answer") for line in fleet["lines"])
    asked = fleet["anomalies"]["blocked_with_open_ask"]
    assert [(row["agent"], row["open_asks"]) for row in asked] == [("Recruiter", 1)]
    assert PRIVATE not in str(fleet) and "Elsewhere" not in str(fleet)

    s = team["new_session"]()
    s.execute(text("UPDATE approval_grants SET status = 'granted' WHERE workspace_id = CAST(:w AS uuid)"),
              {"w": team["ws"]})
    s.commit()
    s.close()
    without_board = _run(team, "platform_fleet_status")
    assert "Recruiter — working — queue 0" in without_board["text"] and PRIVATE not in str(without_board)
    assert " tok / $" not in str(fleet) and " tok / $" not in str(without_board)  # cost is not the agents category's
    board_key = mint_server_key(team["new_session"], team["ws"], AGENTS_AND_BOARD)["key"]
    with_board = _call(team, "platform_fleet_status", key=board_key)
    assert f"Recruiter — working: Offer letter at {PRIVATE} — queue 0" in with_board["text"]


def test_a_key_without_agents_read_is_listed_none_and_refused_each(team):
    key = mint_server_key(team["new_session"], team["ws"], ("mcp:connect", "tasks:read"))["key"]
    listed = {tool["name"] for tool in list_tools(team["client"], key, list_all=True)}
    assert listed and not listed & set(OFFERED)
    for name in OFFERED:
        params = {"agent_id": team["ids"]["recruiter"], "objective": "offers"}
        by_name = call_tool(team["client"], key, name, params)
        via_run = call_tool(team["client"], key, "run_action", {"action": name, "params": params})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name


def test_a_widget_turn_with_agents_read_keeps_the_visitors_view(new_session, team):
    """Stays as it was: a widget turn's view does not change."""
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery import handlers_agents as agents

    s = new_session()
    ws = UUID(team["ws"])
    try:
        with turn_surface(WIDGET, ("chat", "agents:read")):
            listed = asyncio.run(agents.list_agents(s, ws, {}))
            one = asyncio.run(agents.get_agent(s, ws, {"agent_id": team["ids"]["recruiter"]}))
    finally:
        s.close()
    visitor = {"name", "description", "status"}
    assert [set(row) for row in listed["agents"]] == [visitor, visitor] and set(one["agent"]) == visitor
    assert PRIVATE not in str((listed, one))


def test_the_fleet_gives_cost_only_with_the_cost_scope_and_never_names_a_host():
    """An agent's cost is read under the scope the cost actions open; a CLI host, a person's computer, is read
    by number and whether it is online. Any other turn reads the state as it is."""
    from core.security.server_key_actions import SCOPE_OF
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.fleet_key_view import COST_ACTION, fleet_as_a_key_reads_it

    cost = {"tokens": 1200, "usd": 0.42}
    state = {"agents": [{"name": "Recruiter", "current": None, "blocked": {"count": 0, "open_asks": []},
                         "cost_24h": cost}],
             "hosts": [{"id": "h-1", "name": "Priyas-MacBook", "online": True, "capabilities": {"cli": "claude"}},
                       {"id": "h-2", "name": "kitchen-pc", "online": False}]}
    with turn_surface(SERVER_KEY, AGENTS):
        seen = fleet_as_a_key_reads_it(state)
        assert "hosts" not in fleet_as_a_key_reads_it({"agents": []})
    assert "cost_24h" not in seen["agents"][0] and "0.42" not in str(seen)
    assert seen["hosts"] == [{"name": "1", "online": True}, {"name": "2", "online": False}]
    with turn_surface(SERVER_KEY, AGENTS + (SCOPE_OF[COST_ACTION],)):
        with_cost = fleet_as_a_key_reads_it(state)
    assert with_cost["agents"][0]["cost_24h"] == cost and "Priyas" not in str(with_cost)
    assert fleet_as_a_key_reads_it(state) == state
