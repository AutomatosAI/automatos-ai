"""PRD-299 US-301 (governance): a server key holding governance:read reads its workspace's blueprints over MCP.

Blueprints are the workspace's own readiness rules for its agents: a blueprint has no team and no person
(core/models/blueprints.py), and no keyed REST route reads one. Through POST /api/v1/mcp:

- platform_list_blueprints and platform_get_blueprint answer the workspace's own blueprints with their
  rules; another workspace's blueprint is never listed, and read by its id it answers as one not found;
- platform_validate_agent checks one of the workspace's own agents against a blueprint (the default, or one
  named by id); another workspace's agent answers as one not found, and another workspace's blueprint is
  never used or named; the agent's name is given only to a key that also holds agents:read;
- platform_check_budget gives one of the workspace's Missions' state (within, near or over its budget) and a
  fixed sentence when an alert stands, and its spend only to a key that also holds missions:read: never the
  ceilings, what remains, or the alert's figures; another workspace's Mission answers as one not found;
- a key without governance:read is listed none of these and is refused each.

The pattern is tests/test_prd299_w1_key_reads_tasks.py: the route, real keys, real handlers and the real
database, with a second workspace beside the key's own. Nothing is stood in for.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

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

GOVERNANCE = ("mcp:connect", "governance:read")
WITH_MISSIONS = (*GOVERNANCE, "missions:read")
BOARD_ONLY = ("mcp:connect", "tasks:read")
OFFERED_HERE = ("platform_check_budget", "platform_get_blueprint", "platform_list_blueprints",
                "platform_validate_agent")
TABLES = ("tool_execution_logs", "orchestration_runs", "agent_blueprints", "agents", "sdk_api_keys")
CEILING = {"max_cost": 7.0, "max_tokens": 900000, "alert_at_pct": 80}
NEAR_SPEND = {"cost": 6.0, "tokens": 1000, "api_calls": 3}
BUDGET_KEYS = {"run_id", "state", "alert"}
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


def _mission(new_session, ws, spent, config=CEILING):
    """A running Mission of ``ws`` with the owner's budget ``config`` and its spend; its id."""
    s = new_session()
    try:
        run_id = s.execute(text(
            "INSERT INTO orchestration_runs (workspace_id, goal, state, created_by, budget_config, budget_spent) "
            "VALUES (CAST(:w AS uuid), 'Cost the menu', 'running', 'user_owner', "
            "CAST(:c AS jsonb), CAST(:s AS jsonb)) RETURNING id"),
            {"w": ws, "c": json.dumps(config) if config is not None else None, "s": json.dumps(spent)}).scalar()
        s.commit()
    finally:
        s.close()
    return str(run_id)


@pytest.fixture
def rules(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-governance"), make_workspace(new_session, "prd299-governance-b")
    blueprint, agent = _seed(new_session, ws, OWN_BLUEPRINT, OWN_AGENT)
    their_blueprint, their_agent = _seed(new_session, other, OTHER_BLUEPRINT, OTHER_AGENT)
    key, missions = mint_server_key(new_session, ws, GOVERNANCE), mint_server_key(new_session, ws, WITH_MISSIONS)
    yield NS(ws=ws, blueprint=blueprint, agent=agent, their_blueprint=their_blueprint, their_agent=their_agent,
             key=key["key"], missions=missions["key"], client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(rules, name, arguments=None, key=None):
    reply = call_tool(rules.client, key or rules.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(rules, name, params=None):
    return _call(rules, "run_action", {"action": name, "params": params or {}})


def test_a_key_holding_governance_read_is_listed_its_reads_and_the_budget_check(rules):
    listed = {tool["name"] for tool in list_tools(rules.client, rules.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed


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


def test_a_key_reads_a_missions_state_and_alert_and_never_its_spend_or_ceilings(new_session, rules):
    near = _mission(new_session, rules.ws, NEAR_SPEND)
    for read in (_call(rules, "platform_check_budget", {"run_id": near}),
                 _run(rules, "platform_check_budget", {"run_id": near})):
        assert set(read) == BUDGET_KEYS and (read["run_id"], read["state"]) == (near, "near")
        assert read["alert"] == "This Mission's spend is near its budget."
        said = json.dumps(read)
        assert "6.0" not in said and "spent" not in said
        assert "7.0" not in said and "900000" not in said and "remaining" not in said and "%" not in said


def test_a_key_that_also_holds_missions_read_reads_the_spend_and_never_the_ceilings(new_session, rules):
    near = _mission(new_session, rules.ws, NEAR_SPEND)
    read = _call(rules, "platform_check_budget", {"run_id": near}, key=rules.missions)
    assert set(read) == {*BUDGET_KEYS, "spent"} and read["spent"] == {"cost": 6.0, "tokens": 1000}
    assert (read["state"], read["alert"]) == ("near", "This Mission's spend is near its budget.")
    said = json.dumps(read)
    assert "7.0" not in said and "900000" not in said and "remaining" not in said and "%" not in said


def test_a_mission_over_or_within_its_budget_reads_so_and_one_with_none_reads_as_within(new_session, rules):
    over = _mission(new_session, rules.ws, {"cost": 9.5, "tokens": 10})
    unset = _mission(new_session, rules.ws, {"cost": 1.0}, config=None)
    read = _call(rules, "platform_check_budget", {"run_id": over})
    assert (read["state"], read["alert"]) == ("over", "This Mission's spend is over its budget.")
    assert "9.5" not in json.dumps(read) and "7.0" not in json.dumps(read)
    assert _call(rules, "platform_check_budget", {"run_id": unset}) == {
        "run_id": unset, "state": "within", "alert": None}
    assert _call(rules, "platform_check_budget", {"run_id": over}, key=rules.missions)["spent"] == {
        "cost": 9.5, "tokens": 10}


def test_another_workspaces_mission_and_an_id_that_names_none_answer_as_not_found(new_session, rules):
    other = make_workspace(new_session, "prd299-governance-c")
    try:
        theirs = _mission(new_session, other, NEAR_SPEND)
        for run_id in (theirs, "not-a-mission"):
            reply = call_tool(rules.client, rules.key, "platform_check_budget", {"run_id": run_id})
            assert (reply["isError"], tool_text(reply)) == (True, "Mission not found"), run_id
    finally:
        drop_workspace(new_session, other, TABLES)


def test_the_budget_check_off_a_keys_turn_answers_as_before(new_session, rules):
    from core.database.database import SessionLocal
    from modules.tools.discovery.handlers_governance import check_budget_handler

    near = _mission(new_session, rules.ws, NEAR_SPEND)
    db = SessionLocal()
    try:
        answer = asyncio.run(check_budget_handler(db, uuid.UUID(rules.ws), {"run_id": near}))
    finally:
        db.close()
    assert (answer["status"], answer["budget_config"], answer["remaining_cost"]) == ("warning", CEILING, 1.0)


def test_a_key_without_governance_read_is_listed_none_and_refused_each(new_session, rules):
    board = mint_server_key(new_session, rules.ws, BOARD_ONLY)["key"]
    listed = {tool["name"] for tool in list_tools(rules.client, board, list_all=True)}
    assert listed.isdisjoint(OFFERED_HERE)
    declared = {"platform_get_blueprint": {"blueprint_id": rules.blueprint}, "platform_list_blueprints": {},
                "platform_validate_agent": {"agent_id": rules.agent},
                "platform_check_budget": {"run_id": _mission(new_session, rules.ws, NEAR_SPEND)}}
    for name in OFFERED_HERE:
        by_name = call_tool(rules.client, board, name, declared[name])
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(rules.client, board, "run_action", {"action": name, "params": declared[name]})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
        assert OWN_BLUEPRINT not in tool_text(by_name) + tool_text(via_run), name
