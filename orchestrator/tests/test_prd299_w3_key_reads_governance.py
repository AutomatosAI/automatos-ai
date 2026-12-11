"""PRD-299 US-301 (governance): a server key holding governance:read reads its workspace's blueprints over MCP.

Blueprints are the workspace's own readiness rules for its agents: a blueprint has no team and no person
(core/models/blueprints.py), and no keyed REST route reads one. Through POST /api/v1/mcp:

- platform_list_blueprints and platform_get_blueprint answer the workspace's own blueprints with their
  rules; another workspace's blueprint is never listed, and read by its id it answers as one not found;
- platform_validate_agent checks one of the workspace's own agents against a blueprint (the default, or one
  named by id); another workspace's agent answers as one not found, and another workspace's blueprint is
  never used or named; the agent's name is given only to a key that also holds agents:read;
- platform_check_budget is not offered: it gives a Mission's cost ceiling, which missions:read withholds;
- a key without governance:read is listed none of these and is refused each.

The pattern is tests/test_prd299_w1_key_reads_tasks.py: the route, real keys, real handlers and the real
database, with a second workspace beside the key's own. Nothing is stood in for.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.mcp_server.caller import UNKNOWN_TOOL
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

GOVERNANCE = ("mcp:connect", "governance:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_HERE = ("platform_get_blueprint", "platform_list_blueprints", "platform_validate_agent")
NOT_OFFERED_HERE = ("platform_check_budget",)
TABLES = ("tool_execution_logs", "agent_blueprints", "agents", "sdk_api_keys")
OWN_BLUEPRINT = "Kitchen standard"
OTHER_BLUEPRINT = "Harbour standard"
OWN_AGENT = "Menu writer"
OTHER_AGENT = "Harbour writer"
REQUIRED_TAG = "menu"
BLUEPRINT_KEYS = {"id", "name", "description", "rules", "is_default", "created_at"}
NO_SUCH_BLUEPRINT = "Blueprint not found"
NO_SUCH_AGENT = "Agent not found"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, blueprint, agent):
    """A default blueprint that recommends the tag ``menu``, and an agent tagged ``kitchen`` (so it passes
    with one warning); their ids."""
    s = new_session()
    try:
        blueprint_id = s.execute(text(
            "INSERT INTO agent_blueprints (workspace_id, name, description, rules, is_default) "
            "VALUES (CAST(:w AS uuid), :n, :d, CAST(:r AS jsonb), true) RETURNING id"),
            {"w": ws, "n": blueprint, "d": f"{blueprint} for every agent",
             "r": json.dumps({"required_tags": [REQUIRED_TAG], "enforce_mode": "advisory"})}).scalar()
        agent_id = s.execute(text(
            "INSERT INTO agents (name, agent_type, workspace_id, status, tags) "
            "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST(:t AS json)) RETURNING id"),
            {"n": agent, "w": ws, "t": json.dumps(["kitchen"])}).scalar()
        s.commit()
    finally:
        s.close()
    return str(blueprint_id), int(agent_id)


@pytest.fixture
def rules(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-governance"), make_workspace(new_session, "prd299-governance-b")
    blueprint, agent = _seed(new_session, ws, OWN_BLUEPRINT, OWN_AGENT)
    their_blueprint, their_agent = _seed(new_session, other, OTHER_BLUEPRINT, OTHER_AGENT)
    key = mint_server_key(new_session, ws, GOVERNANCE)
    yield NS(ws=ws, blueprint=blueprint, agent=agent, their_blueprint=their_blueprint, their_agent=their_agent,
             key=key["key"], client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(rules, name, arguments=None):
    reply = call_tool(rules.client, rules.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(rules, name, params=None):
    return _call(rules, "run_action", {"action": name, "params": params or {}})


def test_a_key_holding_governance_read_is_listed_its_reads_and_not_the_budget_check(rules):
    listed = {tool["name"] for tool in list_tools(rules.client, rules.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed and listed.isdisjoint(NOT_OFFERED_HERE)


def test_a_key_lists_its_own_workspaces_blueprints_only(rules):
    for listed in (_call(rules, "platform_list_blueprints"), _run(rules, "platform_list_blueprints")):
        assert listed["total"] == 1 and [row["name"] for row in listed["blueprints"]] == [OWN_BLUEPRINT]
        row = listed["blueprints"][0]
        assert set(row) == BLUEPRINT_KEYS and row["id"] == rules.blueprint and row["is_default"] is True
        assert row["rules"] == {"required_tags": [REQUIRED_TAG], "enforce_mode": "advisory"}
        assert OTHER_BLUEPRINT not in json.dumps(listed)


def test_a_key_reads_its_own_blueprint_by_id_and_never_another_workspaces(rules):
    read = _call(rules, "platform_get_blueprint", {"blueprint_id": rules.blueprint})["blueprint"]
    assert (read["id"], read["name"]) == (rules.blueprint, OWN_BLUEPRINT)
    assert read["rules"]["required_tags"] == [REQUIRED_TAG]
    via_run = _run(rules, "platform_get_blueprint", {"blueprint_id": rules.blueprint})["blueprint"]
    assert via_run["name"] == OWN_BLUEPRINT
    theirs = call_tool(rules.client, rules.key, "platform_get_blueprint", {"blueprint_id": rules.their_blueprint})
    assert theirs["isError"] is True and tool_text(theirs).startswith(NO_SUCH_BLUEPRINT)
    assert OTHER_BLUEPRINT not in tool_text(theirs)


def test_a_key_checks_its_own_agent_against_its_own_blueprint(rules):
    checked = _call(rules, "platform_validate_agent", {"agent_id": rules.agent})
    assert (checked["pass"], checked["blueprint_name"]) == (True, OWN_BLUEPRINT)
    assert checked["failures"] == [] and checked["warnings"] == [f"Missing recommended tags: {REQUIRED_TAG}"]
    named = _run(rules, "platform_validate_agent", {"agent_id": rules.agent, "blueprint_id": rules.blueprint})
    assert named["blueprint_name"] == OWN_BLUEPRINT and named["enforce_mode"] == "advisory"


def test_the_check_names_the_agent_only_for_a_key_that_reads_agents(new_session, rules):
    unnamed = _call(rules, "platform_validate_agent", {"agent_id": rules.agent})
    assert "agent_name" not in unnamed and OWN_AGENT not in json.dumps(unnamed)
    both = mint_server_key(new_session, rules.ws, (*GOVERNANCE, "agents:read"))["key"]
    named = call_tool(rules.client, both, "platform_validate_agent", {"agent_id": rules.agent})
    assert named["isError"] is False, tool_text(named)
    assert tool_json(named)["agent_name"] == OWN_AGENT


def test_another_workspaces_agent_and_blueprint_are_never_checked_or_named(rules):
    theirs = _call(rules, "platform_validate_agent", {"agent_id": rules.their_agent})
    assert (theirs["pass"], theirs["failures"]) == (False, [NO_SUCH_AGENT])
    by_their_blueprint = _run(rules, "platform_validate_agent",
                              {"agent_id": rules.agent, "blueprint_id": rules.their_blueprint})
    assert by_their_blueprint["blueprint_name"] is None and by_their_blueprint["pass"] is True
    for answer in (theirs, by_their_blueprint):
        assert OTHER_AGENT not in json.dumps(answer) and OTHER_BLUEPRINT not in json.dumps(answer)


def test_the_budget_check_is_not_offered(rules):
    params = {"run_id": rules.blueprint}
    by_name = call_tool(rules.client, rules.key, "platform_check_budget", params)
    assert (by_name["isError"], tool_text(by_name)) == (True, UNKNOWN_TOOL)
    via_run = call_tool(rules.client, rules.key, "run_action", {"action": "platform_check_budget", "params": params})
    assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL)


def test_a_key_without_governance_read_is_listed_none_and_refused_each(new_session, rules):
    board = mint_server_key(new_session, rules.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(rules.client, board, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    declared = {"platform_get_blueprint": {"blueprint_id": rules.blueprint}, "platform_list_blueprints": {},
                "platform_validate_agent": {"agent_id": rules.agent}}
    for name in OFFERED_HERE:
        by_name = call_tool(rules.client, board, name, declared[name])
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(rules.client, board, "run_action", {"action": name, "params": declared[name]})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
        assert OWN_BLUEPRINT not in tool_text(by_name) + tool_text(via_run), name
