"""PRD-299 wave 4 (agents): a server key reads the workspace's teams and its routing rules.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- team:read: platform_list_teams lists the workspace's teams by canonical name, each with its id, name and
  canonical name, as ``GET /api/teams`` reads them; another workspace's team is never listed;
- routing:read: platform_list_routing_rules lists the workspace's active rules, highest priority first, as
  ``GET /api/routing/rules`` reads them (``services.routing_rules.active_rules``); a switched-off rule and
  another workspace's are never listed; ``limit`` bounds the list (``total`` and ``more`` say what was cut),
  and one out of range is refused;
- off a key's turn both answer the same;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.agent_read_args import LIMIT_RANGE
from modules.tools.discovery.handlers_routing_rules import RULES_MOST
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text

TEAMS, RULES = "platform_list_teams", "platform_list_routing_rules"
TEAM_READ = ("mcp:connect", "team:read")
ROUTING_READ = ("mcp:connect", "routing:read")
TABLES = ("tool_execution_logs", "routing_rules", "teams", "sdk_api_keys")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _team(s, ws, name):
    return s.execute(text("INSERT INTO teams (workspace_id, name, normalized_name) VALUES (CAST(:w AS uuid), :n, "
                          ":c) RETURNING id"), {"w": ws, "n": name, "c": name.lower()}).scalar()


def _rule(s, ws, pattern, priority, active=True):
    return s.execute(text(
        "INSERT INTO routing_rules (workspace_id, source_pattern, intent_keywords, target_agent_id, priority, "
        "is_active, created_at) VALUES (CAST(:w AS uuid), :p, CAST(:k AS jsonb), 7, :pr, :a, now()) RETURNING id"),
        {"w": ws, "p": pattern, "k": json.dumps(["order", pattern]), "pr": priority, "a": active}).scalar()


def _seed(new_session, ws, other):
    s = new_session()
    teams = {"pastry": _team(s, ws, "Pastry"), "kitchen": _team(s, ws, "Kitchen")}
    _team(s, other, "Elsewhere")
    rules = {"low": _rule(s, ws, "email", 1), "high": _rule(s, ws, "telegram", 9),
             "off": _rule(s, ws, "slack", 20, active=False)}
    _rule(s, other, "elsewhere", 50)
    s.commit()
    s.close()
    return teams, rules


@pytest.fixture
def desk(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-teams"), make_workspace(new_session, "prd299-w4-teams-other")
    teams, rules = _seed(new_session, ws, other)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (TEAM_READ, ROUTING_READ)}
    yield NS(ws=ws, teams=teams, rules=rules, keys=keys, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, other):
        drop_workspace(new_session, each, TABLES)


def _reply(desk, scopes, action, params=None):
    return call_tool(desk.client, desk.keys[scopes], "run_action", {"action": action, "params": params or {}})


def _done(desk, scopes, action, params=None):
    reply = _reply(desk, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _off_a_keys_turn(desk, handler, params=None):
    s = desk.new_session()
    try:
        return asyncio.run(handler(s, UUID(desk.ws), params or {}))
    finally:
        s.close()


def test_a_key_lists_the_workspaces_teams_by_canonical_name(desk):
    answer = _done(desk, TEAM_READ, TEAMS)
    assert answer["teams"] == [
        {"id": desk.teams["kitchen"], "name": "Kitchen", "normalized_name": "kitchen"},
        {"id": desk.teams["pastry"], "name": "Pastry", "normalized_name": "pastry"},
    ]
    assert answer["count"] == 2 and "Elsewhere" not in json.dumps(answer)


def test_off_a_keys_turn_the_teams_answer_the_same(desk):
    from modules.tools.discovery.handlers_teams import list_teams

    answer = _off_a_keys_turn(desk, list_teams)
    assert answer["success"] is True
    assert [team["name"] for team in answer["teams"]] == ["Kitchen", "Pastry"]


def test_a_key_lists_the_active_routing_rules_highest_priority_first(desk):
    answer = _done(desk, ROUTING_READ, RULES)
    assert [rule["id"] for rule in answer["rules"]] == [desk.rules["high"], desk.rules["low"]]
    high = answer["rules"][0]
    assert (high["source_pattern"], high["intent_keywords"], high["target_agent_id"], high["priority"]) == \
        ("telegram", ["order", "telegram"], 7, 9)
    assert answer["count"] == 2 and "elsewhere" not in json.dumps(answer)


def test_the_rules_read_is_the_routes_own(desk):
    from modules.tools.discovery.handlers_routing_rules import list_routing_rules
    from services.routing_rules import active_rules

    answer = _off_a_keys_turn(desk, list_routing_rules)
    s = desk.new_session()
    try:
        assert answer["rules"] == active_rules(s, UUID(desk.ws))
    finally:
        s.close()


def test_the_limit_bounds_the_rules_and_one_out_of_range_is_refused(desk):
    cut = _done(desk, ROUTING_READ, RULES, {"limit": 1})
    assert [rule["id"] for rule in cut["rules"]] == [desk.rules["high"]]
    assert (cut["count"], cut["total"], cut["more"]) == (1, 2, True)
    whole = _done(desk, ROUTING_READ, RULES)
    assert (whole["count"], whole["total"], whole["more"]) == (2, 2, False)
    for said in (0, RULES_MOST + 1, "many"):
        reply = _reply(desk, ROUTING_READ, RULES, {"limit": said})
        assert (reply["isError"], tool_text(reply)) == (True, LIMIT_RANGE.format(most=RULES_MOST)), said


def test_a_key_without_the_scope_is_refused_each_read(desk):
    for scopes, action in ((TEAM_READ, RULES), (ROUTING_READ, TEAMS)):
        reply = _reply(desk, scopes, action)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
