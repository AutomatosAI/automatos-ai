"""PRD-299 wave 4 (agents): the model limit on platform_list_llms, the skills page's list on
platform_list_workspace_skills, and platform_uninstall_skill.

- platform_list_llms asked with ``show_limit`` gives the owner's limit as ``GET /api/models/limit/models`` gives
  it, less whether the caller may change it; asked without it, the answer is as before (in-memory SQLite over
  the real tables, as the limit's own tests run);
- platform_list_workspace_skills lists, through POST /api/v1/mcp with a key holding workspace:read, the
  workspace's own skills and the Marketplace skills switched on for it, each with how many of its agents hold
  it, its version, tags and source, and the Marketplace's size, as ``GET /api/workspaces/{id}/skills`` lists
  them; another workspace's skills are never listed;
- platform_uninstall_skill, for a key holding marketplace:write, waits for a person: one approval whose card
  names the skill and how many agents hold it, and nothing is switched off. The key's rule refuses, before
  anybody is asked, a skill the workspace owns, one it has not switched on, another workspace's switch and an
  id out of shape. The granted run holds the rule again, switches the skill off and takes it from the agents
  that held it, and touches no other workspace. Off a key's turn the handler switches off what the route does;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_skill_uninstall import NOT_ENABLED
from modules.tools.discovery.skill_uninstall_key_writes import NAME_THE_SKILL, NOT_ON, OWNED
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import add_agent, count
from tests.helpers_prd299_w3_catalogue_writes import (
    catalogue_skill, drop_catalogue, grant_reasons, grants, own_skill, quiet, switch_on,
)

UNINSTALL, LIST_SKILLS = "platform_uninstall_skill", "platform_list_workspace_skills"
WRITE = ("mcp:connect", "marketplace:write")
MARKET_READ = ("mcp:connect", "marketplace:read")
WORKSPACE_READ = ("mcp:connect", "workspace:read")
SWITCHED_ON = ("SELECT count(*) FROM workspace_enabled_skills WHERE workspace_id = CAST(:w AS uuid) "
               "AND skill_id = :s")
HELD = "SELECT count(*) FROM agent_skills WHERE agent_id = :a AND skill_id = :s"
A_KEY = "sdk:00000000-0000-4000-8000-000000000405"
LINE_FIELDS = {"id", "name", "description", "category", "skill_type", "estimated_tokens", "enabled_at", "origin",
               "forked_from_skill_id", "assigned_agent_count", "skill_version", "tags", "skill_source"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


# ── platform_list_llms: show_limit ────────────────────────────────────────────


def test_asked_for_the_limit_the_models_list_gives_it_as_the_limit_route_does(monkeypatch):
    from modules.tools.discovery.llm_listing import list_llms
    from tests.helpers_prd287_w4_limit import IN, OPENROUTER, limit_world, switch_on as limit_on

    world = limit_world(monkeypatch)
    try:
        assert "model_limit" not in list_llms(world.db, world.workspace, {})
        assert "model_limit" not in list_llms(world.db, world.workspace, {"show_limit": "yes"})
        limit_on(world.db, world.workspace)
        answer = list_llms(world.db, world.workspace, {"show_limit": True})
    finally:
        world.db.close()
    assert answer["model_limit"] == {
        "limited": True,
        "models": [{"provider": OPENROUTER, "provider_label": "OpenRouter", "model_id": IN, "display_name": IN}],
        "default": {"provider": OPENROUTER, "model_id": IN, "inside": True},
    }
    assert "can_change" not in answer["model_limit"]


def test_the_models_list_declares_show_limit_as_a_boolean_it_never_requires():
    from modules.tools.discovery.actions_tools_llms import register_tools_llms_actions

    made = []
    register_tools_llms_actions(NS(register=made.append))
    (llms,) = [action for action in made if action.name == "platform_list_llms"]
    assert llms.parameters["properties"]["show_limit"]["type"] == "boolean"
    assert "show_limit" not in llms.parameters.get("required", [])


# ── the kitchen: a Marketplace skill switched on and held, an owned one, another workspace's ──


def _seed(new_session, ws, other, tag):
    s = new_session()
    skills = {"plating": catalogue_skill(s, f"plating-{tag}"), "spare": catalogue_skill(s, f"spare-{tag}"),
              "own": own_skill(s, ws, f"menu-{tag}"), "theirs": catalogue_skill(s, f"theirs-{tag}")}
    baker = add_agent(s, ws, f"Baker {tag}")
    elsewhere = add_agent(s, other, f"Elsewhere {tag}")
    switch_on(s, ws, skill_id=skills["plating"])
    switch_on(s, ws, skill_id=skills["own"])
    switch_on(s, other, skill_id=skills["plating"])
    switch_on(s, other, skill_id=skills["theirs"])
    for agent, skill in ((baker, skills["plating"]), (elsewhere, skills["plating"])):
        s.execute(text("INSERT INTO agent_skills (agent_id, skill_id) VALUES (:a, :s)"), {"a": agent, "s": skill})
    s.commit()
    s.close()
    return skills, {"baker": baker, "elsewhere": elsewhere}


@pytest.fixture
def shop(new_session, monkeypatch):
    quiet(monkeypatch)
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-w4-skills"), make_workspace(new_session, "prd299-w4-skills-o")
    skills, agents = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"]
            for scopes in (WRITE, MARKET_READ, WORKSPACE_READ)}
    yield NS(ws=ws, other=other, tag=tag, skills=skills, agents=agents, keys=keys, new_session=new_session,
             client=route_client(monkeypatch))
    drop_catalogue(new_session, (ws, other), tag)


def _reply(shop, scopes, action, params=None):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": action, "params": params or {}})


def _on(shop, ws, skill):
    return count(shop.new_session, SWITCHED_ON, w=ws, s=skill)


def _handler(shop, params, on_a_keys_turn):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_skill_uninstall import uninstall_skill

    s = shop.new_session()
    try:
        if not on_a_keys_turn:
            return asyncio.run(uninstall_skill(s, UUID(shop.ws), params))
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            return asyncio.run(uninstall_skill(s, UUID(shop.ws), params))
    finally:
        s.close()


# ── platform_list_workspace_skills ────────────────────────────────────────────


def test_a_key_lists_the_skills_page_list(shop):
    from services.workspace_skill_listing import workspace_skills

    reply = _reply(shop, WORKSPACE_READ, LIST_SKILLS)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    by_id = {line["id"]: line for line in answer["skills"]}
    assert set(by_id) == {shop.skills["own"], shop.skills["plating"]} and answer["count"] == 2
    assert all(set(line) == LINE_FIELDS for line in answer["skills"])
    own, plating = by_id[shop.skills["own"]], by_id[shop.skills["plating"]]
    assert (own["origin"], plating["origin"]) == ("workspace", "marketplace")
    assert (own["assigned_agent_count"], plating["assigned_agent_count"]) == (0, 1)
    s = shop.new_session()
    try:
        page = workspace_skills(s, UUID(shop.ws))
    finally:
        s.close()
    assert answer["marketplace_total"] == page["marketplace_total"] >= 3
    assert [line["id"] for line in answer["skills"]] == [item["skill_id"] for item in page["items"]]
    assert f"theirs-{shop.tag}" not in tool_text(reply)


# ── platform_uninstall_skill: the key's call waits for a person ──────────────


def test_a_keys_uninstall_waits_for_a_person_and_switches_nothing_off(shop):
    plating = shop.skills["plating"]
    reply = _reply(shop, WRITE, UNINSTALL, {"skill_id": plating})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["action"]) == (True, UNINSTALL)
    assert grants(shop.new_session, shop.ws) == 1
    (reason,) = grant_reasons(shop.new_session, shop.ws)
    assert f"'plating-{shop.tag}' (Marketplace skill #{plating}), 1 agent holds it and loses it" in reason
    assert _on(shop, shop.ws, plating) == 1
    assert count(shop.new_session, HELD, a=shop.agents["baker"], s=plating) == 1


def test_an_uninstall_the_rule_refuses_is_answered_in_its_sentence_and_nobody_is_asked(shop):
    skills = shop.skills
    cases = ((OWNED.format(skill_id=skills["own"]), {"skill_id": skills["own"]}),
             (NOT_ON, {"skill_id": skills["spare"]}),
             (NOT_ON, {"skill_id": skills["theirs"]}),
             (NOT_ON, {"skill_id": 2_147_480_000}),
             (NAME_THE_SKILL, {"skill_id": f"{skills['plating']}.0"}),
             (NAME_THE_SKILL, {"skill_id": None}))
    for sentence, params in cases:
        reply = _reply(shop, WRITE, UNINSTALL, params)
        assert (reply["isError"], tool_text(reply)) == (True, sentence), params
    assert grants(shop.new_session, shop.ws) == 0
    assert _on(shop, shop.ws, skills["plating"]) == 1 and _on(shop, shop.ws, skills["own"]) == 1


# ── platform_uninstall_skill: the granted run, on the key's turn ─────────────


def test_the_granted_run_switches_the_skill_off_and_takes_it_from_the_workspaces_agents_only(shop):
    plating = shop.skills["plating"]
    answer = _handler(shop, {"skill_id": plating}, on_a_keys_turn=True)
    assert answer == {"success": True, "skill_id": plating, "agents_unassigned": 1}
    assert _on(shop, shop.ws, plating) == 0
    assert count(shop.new_session, HELD, a=shop.agents["baker"], s=plating) == 0
    assert _on(shop, shop.other, plating) == 1
    assert count(shop.new_session, HELD, a=shop.agents["elsewhere"], s=plating) == 1


def test_the_granted_run_holds_the_rule_again(shop):
    own, spare = shop.skills["own"], shop.skills["spare"]
    assert _handler(shop, {"skill_id": own}, on_a_keys_turn=True) == {
        "success": False, "error": OWNED.format(skill_id=own)}
    assert _handler(shop, {"skill_id": spare}, on_a_keys_turn=True) == {"success": False, "error": NOT_ON}
    assert _on(shop, shop.ws, own) == 1


# ── platform_uninstall_skill: off a key's turn ───────────────────────────────


def test_off_a_keys_turn_the_uninstall_switches_off_what_the_route_does(shop):
    own = shop.skills["own"]
    assert _handler(shop, {"skill_id": shop.skills["spare"]}, on_a_keys_turn=False) == {
        "success": False, "error": NOT_ENABLED}
    assert _handler(shop, {"skill_id": own}, on_a_keys_turn=False) == {
        "success": True, "skill_id": own, "agents_unassigned": 0}
    assert _on(shop, shop.ws, own) == 0


def test_the_uninstall_is_destructive_and_asks_for_confirmation():
    from modules.tools.discovery.actions_skill_uninstall import register_skill_uninstall_actions

    made = []
    register_skill_uninstall_actions(NS(register=made.append))
    (uninstall,) = made
    assert (uninstall.name, uninstall.category, uninstall.permission_level) == (UNINSTALL, "marketplace",
                                                                               "destructive")
    assert uninstall.requires_confirmation is True and uninstall.parameters["required"] == ["skill_id"]


def test_a_key_without_the_scope_is_refused_the_uninstall(shop):
    reply = _reply(shop, MARKET_READ, UNINSTALL, {"skill_id": shop.skills["plating"]})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert grants(shop.new_session, shop.ws) == 0 and _on(shop, shop.ws, shop.skills["plating"]) == 1
