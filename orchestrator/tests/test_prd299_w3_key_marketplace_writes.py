"""PRD-299 wave 3 (marketplace): what a server key browses, installs and gives an agent from the Marketplace.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- marketplace:read: platform_browse_marketplace_agents lists a key only the listings the Marketplace approved;
  called off a key's turn, the handler lists as before;
- marketplace:write: platform_install_skill waits for a person, its card naming the stored skill, and switches
  nothing on; a name is refused by name, and a workspace's own skill, another workspace's, an inactive one and
  one a pending plugin brought answer as one that is not there, and nobody is asked; one already switched on is
  answered so. Granted, it switches the skill on, and a skill retired since the ask is refused;
- platform_install_plugin and platform_install_marketplace_agent wait for a person: the call makes one approval
  whose card names the plugin or the listing, and installs nothing. A call the key's rule refuses makes no
  approval: a malformed id, a pending plugin or listing, a listing named by name, an Automatos Cloud item. A
  plugin already switched on is answered so, and nobody is asked. Entered on a key's turn as the granted run
  enters it, the handler installs, records the agent it makes as the key's, and still refuses a Cloud item;
- agents:write: platform_assign_plugin_to_agent waits for a person, its card naming the plugin and the agent;
  it is refused before the ask for a plugin the workspace has not switched on and for Auto; granted, it gives
  the agent the plugin;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import marketplace_key_writes as said
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import add_agent, count
from tests.helpers_prd299_w3_catalogue_writes import (
    catalogue_skill, drop_catalogue, from_the_cloud, grant_reasons, grants, listing, own_skill, plugin, quiet,
    switch_on,
)

READ = ("mcp:connect", "marketplace:read")
WRITE = ("mcp:connect", "marketplace:write")
AGENTS = ("mcp:connect", "agents:write")
INSTALL_PLUGIN, INSTALL_AGENT = "platform_install_plugin", "platform_install_marketplace_agent"
INSTALL_SKILL, ASSIGN = "platform_install_skill", "platform_assign_plugin_to_agent"
PLUGINS_ON = "SELECT count(*) FROM workspace_enabled_plugins WHERE workspace_id = CAST(:w AS uuid)"
SKILLS_ON = "SELECT count(*) FROM workspace_enabled_skills WHERE workspace_id = CAST(:w AS uuid)"
AGENTS_IN = "SELECT count(*) FROM agents WHERE workspace_id = CAST(:w AS uuid)"
ASSIGNED = "SELECT count(*) FROM agent_assigned_plugins WHERE agent_id = :a"
MADE_BY = "SELECT created_by FROM agents WHERE workspace_id = CAST(:w AS uuid) AND cloned_from_id = :l"
A_KEY = "sdk:00000000-0000-4000-8000-000000000299"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, tag):
    s = new_session()
    plugins = {name: plugin(s, tag, name) for name in ("on", "already", "cloud")}
    plugins["pending"] = plugin(s, tag, "pending", approval="pending")
    listings = {"listed": listing(s, tag, "listed"), "pending": listing(s, tag, "pending", approved=False),
                "cloud": listing(s, tag, "cloud")}
    skills = {"free": catalogue_skill(s, f"plating-{tag}"), "dead": catalogue_skill(s, f"retired-{tag}", active=False),
              "held": catalogue_skill(s, f"held-{tag}", package=f"prd299w3b-{tag}-pending"),
              "own": own_skill(s, ws, f"own-{tag}"), "theirs": own_skill(s, other, f"theirs-{tag}")}
    from_the_cloud(s, plugin_id=plugins["cloud"])
    from_the_cloud(s, agent_id=listings["cloud"])
    switch_on(s, ws, plugin_id=plugins["already"])
    agents = {"baker": add_agent(s, ws, f"Baker {tag}"),
              "auto": add_agent(s, ws, f"Auto {tag}", system=True, agent_type="system")}
    s.commit()
    s.close()
    return plugins, listings, skills, agents


@pytest.fixture
def shop(new_session, monkeypatch):
    from config import config

    quiet(monkeypatch)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")  # no plan's agent limit
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-w3b-market"), make_workspace(new_session, "prd299-w3b-other")
    plugins, listings, skills, agents = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes) for scopes in (READ, WRITE, AGENTS)}
    yield NS(ws=ws, other=other, tag=tag, plugins=plugins, listings=listings, skills=skills, agents=agents,
             keys={scopes: made["key"] for scopes, made in keys.items()}, new_session=new_session,
             principal=f"sdk:{keys[WRITE]['id']}", client=route_client(monkeypatch))
    drop_catalogue(new_session, (ws, other), tag)


def _run(shop, scopes, action, params):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": action, "params": params})


def _done(shop, scopes, action, params):
    reply = _run(shop, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(shop, scopes, action, params):
    """The sentence a refused call reads; nothing was asked about it."""
    reply = _run(shop, scopes, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert grants(shop.new_session, shop.ws) == 0
    return tool_text(reply)


def _waits(shop, scopes, action, params):
    answer = _done(shop, scopes, action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    assert grants(shop.new_session, shop.ws) == 1
    (reason,) = grant_reasons(shop.new_session, shop.ws)
    return reason


def _on_a_keys_turn(shop, handler, params, scopes=WRITE):
    """The handler, entered on a server key's turn as the granted run enters it, on a session of its own."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = shop.new_session()
    try:
        with turn_surface(SERVER_KEY, scopes, key=A_KEY):
            answer = asyncio.run(handler(s, UUID(shop.ws), params))
        s.commit()
        return answer
    finally:
        s.close()


def test_a_key_browses_only_the_listings_the_marketplace_approved(shop):
    from modules.tools.discovery.handlers_marketplace import browse_marketplace_agents

    answer = _done(shop, READ, "platform_browse_marketplace_agents", {"search": shop.tag})
    listed = {row["id"] for row in answer["agents"]}
    assert listed == {shop.listings["listed"], shop.listings["cloud"]} and answer["count"] == 2
    s = shop.new_session()
    try:
        as_before = asyncio.run(browse_marketplace_agents(s, UUID(shop.ws), {"search": shop.tag}))
    finally:
        s.close()
    assert shop.listings["pending"] in {row["id"] for row in as_before["agents"]}  # off a key's turn, unchanged


def test_a_skills_install_waits_for_a_person_and_its_card_names_the_stored_skill(shop):
    free = shop.skills["free"]
    reason = _waits(shop, WRITE, INSTALL_SKILL, {"skill_id": free})
    assert f"'plating-{shop.tag}' (Marketplace skill #{free})" in reason
    assert count(shop.new_session, SKILLS_ON, w=shop.ws) == 0  # nothing switched on before a person's yes


def test_a_skill_named_by_name_is_refused_by_name_and_nobody_is_asked(shop):
    assert _refused(shop, WRITE, INSTALL_SKILL, {"skill_name": f"plating-{shop.tag}"}) == said.NAME_THE_SKILL
    assert count(shop.new_session, SKILLS_ON, w=shop.ws) == 0


@pytest.mark.parametrize("which", ["own", "theirs", "dead", "held"])
def test_a_skill_no_key_may_switch_on_answers_as_one_that_is_not_there_and_nobody_is_asked(shop, which):
    reply = _refused(shop, WRITE, INSTALL_SKILL, {"skill_id": shop.skills[which]})
    missing = _refused(shop, WRITE, INSTALL_SKILL, {"skill_id": 2_147_480_000})
    assert reply == missing == said.SKILL_NOT_FOUND
    assert count(shop.new_session, SKILLS_ON, w=shop.ws) == 0


def test_a_skill_already_switched_on_is_answered_so_and_nobody_is_asked(shop):
    free = shop.skills["free"]
    s = shop.new_session()
    switch_on(s, shop.ws, skill_id=free)
    s.commit()
    s.close()
    answer = _done(shop, WRITE, INSTALL_SKILL, {"skill_id": free})
    assert (answer["already_enabled"], answer["skill"]["id"]) == (True, free)
    assert grants(shop.new_session, shop.ws) == 0 and count(shop.new_session, SKILLS_ON, w=shop.ws) == 1


def test_the_granted_skill_install_switches_it_on_and_checks_the_skill_again(shop):
    from sqlalchemy import text

    from modules.tools.discovery.handlers_marketplace import install_skill

    free, retired = shop.skills["free"], _new_catalogue_skill(shop, f"soon-retired-{shop.tag}")
    _waits(shop, WRITE, INSTALL_SKILL, {"skill_id": retired})
    s = shop.new_session()
    s.execute(text("UPDATE skills SET is_active = false WHERE id = :s"), {"s": retired})
    s.commit()
    s.close()
    refused = _on_a_keys_turn(shop, install_skill, {"skill_id": retired})
    assert (refused["success"], refused["error"]) == (False, said.SKILL_NOT_FOUND)
    assert count(shop.new_session, SKILLS_ON, w=shop.ws) == 0
    done = _on_a_keys_turn(shop, install_skill, {"skill_id": free})
    assert (done["success"], done["skill"]["id"]) == (True, free)
    assert count(shop.new_session, SKILLS_ON, w=shop.ws) == 1


def _new_catalogue_skill(shop, name):
    """A global skill made for one test, removed with the rest by ``drop_catalogue`` (its name carries the tag)."""
    s = shop.new_session()
    try:
        made = catalogue_skill(s, name)
        s.commit()
        return made
    finally:
        s.close()


def test_a_plugins_install_waits_for_a_person_and_its_card_names_the_plugin(shop):
    reason = _waits(shop, WRITE, INSTALL_PLUGIN, {"plugin_slug": f"prd299w3b-{shop.tag}-on"})
    assert f"'Kitchen on {shop.tag}' (Marketplace plugin prd299w3b-{shop.tag}-on)" in reason
    assert count(shop.new_session, PLUGINS_ON, w=shop.ws) == 1  # only the one switched on before


@pytest.mark.parametrize("which", ["malformed", "pending", "unnamed"])
def test_a_plugin_no_key_may_install_is_refused_and_nobody_is_asked(shop, which):
    params = {"malformed": {"plugin_id": "not-an-id"}, "pending": {"plugin_slug": f"prd299w3b-{shop.tag}-pending"},
              "unnamed": {}}[which]
    assert _refused(shop, WRITE, INSTALL_PLUGIN, params) == said.PLUGIN_NOT_FOUND
    assert count(shop.new_session, PLUGINS_ON, w=shop.ws) == 1


def test_a_plugin_already_switched_on_is_answered_so_and_nobody_is_asked(shop):
    answer = _done(shop, WRITE, INSTALL_PLUGIN, {"plugin_id": shop.plugins["already"]})
    assert answer["already_enabled"] is True and answer["plugin"]["id"] == shop.plugins["already"]
    assert grants(shop.new_session, shop.ws) == 0


def test_an_automatos_cloud_item_is_refused_before_anybody_is_asked(shop):
    assert _refused(shop, WRITE, INSTALL_PLUGIN, {"plugin_id": shop.plugins["cloud"]}) == said.FROM_THE_CLOUD
    assert _refused(shop, WRITE, INSTALL_AGENT, {"agent_id": shop.listings["cloud"]}) == said.FROM_THE_CLOUD
    assert count(shop.new_session, PLUGINS_ON, w=shop.ws) == 1 and count(shop.new_session, AGENTS_IN, w=shop.ws) == 2


def test_the_granted_plugin_install_switches_it_on_and_never_a_cloud_item(shop):
    from modules.tools.discovery.handlers_marketplace import install_plugin

    done = _on_a_keys_turn(shop, install_plugin, {"plugin_id": shop.plugins["on"]})
    assert done["success"] is True and count(shop.new_session, PLUGINS_ON, w=shop.ws) == 2
    cloud = _on_a_keys_turn(shop, install_plugin, {"plugin_id": shop.plugins["cloud"]})
    assert (cloud["success"], cloud["error"]) == (False, said.FROM_THE_CLOUD)
    assert count(shop.new_session, PLUGINS_ON, w=shop.ws) == 2


def test_a_listings_install_waits_for_a_person_and_its_card_names_the_listing(shop):
    listed = shop.listings["listed"]
    reason = _waits(shop, WRITE, INSTALL_AGENT, {"agent_id": listed})
    assert f"'Pass Runner listed {shop.tag}' (Marketplace listing #{listed})" in reason
    assert count(shop.new_session, AGENTS_IN, w=shop.ws) == 2  # Baker and Auto only: nothing was installed


def test_a_listing_no_key_may_install_is_refused_and_nobody_is_asked(shop):
    pending = _refused(shop, WRITE, INSTALL_AGENT, {"agent_id": shop.listings["pending"]})
    workspaces_own = _refused(shop, WRITE, INSTALL_AGENT, {"agent_id": shop.agents["baker"]})
    assert pending == workspaces_own == said.LISTING_NOT_FOUND
    by_name = _refused(shop, WRITE, INSTALL_AGENT, {"agent_name": f"Pass Runner listed {shop.tag}"})
    assert by_name == said.NAME_THE_LISTING


def test_the_granted_listing_install_makes_an_agent_recorded_as_the_keys(shop):
    from modules.tools.discovery.handlers_packages import install_marketplace_agent_tool

    listed = shop.listings["listed"]
    done = _on_a_keys_turn(shop, install_marketplace_agent_tool, {"agent_id": listed})
    assert done["success"] is True, done
    s = shop.new_session()
    try:
        from sqlalchemy import text

        (made_by,) = [row[0] for row in s.execute(text(MADE_BY), {"w": shop.ws, "l": listed}).all()]
    finally:
        s.close()
    assert made_by == A_KEY
    cloud = _on_a_keys_turn(shop, install_marketplace_agent_tool, {"agent_id": shop.listings["cloud"]})
    assert (cloud["success"], cloud["error"]) == (False, said.FROM_THE_CLOUD)
    assert count(shop.new_session, AGENTS_IN, w=shop.ws) == 3


def test_a_plugins_assignment_waits_for_a_person_and_its_card_names_the_plugin_and_the_agent(shop):
    baker = shop.agents["baker"]
    reason = _waits(shop, AGENTS, ASSIGN, {"agent_id": baker, "plugin_slug": f"prd299w3b-{shop.tag}-already"})
    assert f"'Baker {shop.tag}' (agent #{baker})" in reason
    assert f"'Kitchen already {shop.tag}' (Marketplace plugin prd299w3b-{shop.tag}-already)" in reason
    assert count(shop.new_session, ASSIGNED, a=baker) == 0


def test_a_plugin_not_switched_on_or_auto_is_refused_before_anybody_is_asked(shop):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON

    baker, auto = shop.agents["baker"], shop.agents["auto"]
    for slug in ("on", "pending"):
        params = {"agent_id": baker, "plugin_slug": f"prd299w3b-{shop.tag}-{slug}"}
        assert _refused(shop, AGENTS, ASSIGN, params) == PLUGIN_NOT_ON, slug
    params = {"agent_id": auto, "plugin_slug": f"prd299w3b-{shop.tag}-already"}
    assert _refused(shop, AGENTS, ASSIGN, params) == PROTECTED_REFUSAL
    assert count(shop.new_session, ASSIGNED, a=baker) == count(shop.new_session, ASSIGNED, a=auto) == 0


def test_the_granted_assignment_gives_the_agent_the_plugin(shop):
    from modules.tools.discovery.handlers_assignments import assign_plugin_to_agent

    baker = shop.agents["baker"]
    params = {"agent_id": baker, "plugin_id": shop.plugins["already"]}
    done = _on_a_keys_turn(shop, assign_plugin_to_agent, params, scopes=AGENTS)
    assert done["success"] is True and count(shop.new_session, ASSIGNED, a=baker) == 1


@pytest.mark.parametrize(("scopes", "action", "params"), [
    (READ, INSTALL_SKILL, {"skill_id": 1}),
    (READ, INSTALL_PLUGIN, {"plugin_slug": "x"}),
    (READ, INSTALL_AGENT, {"agent_id": 1}),
    (WRITE, "platform_browse_marketplace_agents", {}),
    (WRITE, ASSIGN, {"agent_id": 1, "plugin_slug": "x"}),
])
def test_a_key_without_the_scope_is_refused_in_the_gates_words(shop, scopes, action, params):
    for reply in (call_tool(shop.client, shop.keys[scopes], action, params), _run(shop, scopes, action, params)):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert grants(shop.new_session, shop.ws) == 0
