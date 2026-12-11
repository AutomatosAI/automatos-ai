"""PRD-299 US-301 (marketplace, skills): a server key reads the marketplace's catalogue and its workspace's skills.

Through POST /api/v1/mcp, with real keys, the real handlers and the real database:

- marketplace:read: platform_browse_marketplace_plugins lists approved, active plugins only, each marked
  enabled by the key's own workspace's switch; platform_browse_marketplace_skills lists active marketplace
  skills only, never a workspace's own skill; platform_search_packages ranks the curated packages and stamps
  nothing on the workspace's onboarding record (a key's read may only read);
- skills:read: platform_get_skill_content reads a skill the workspace owns or a marketplace skill it switched
  on, by id or by name; never another workspace's own skill, and not a marketplace skill it has not switched on;
- a scope opens its own category and nothing of the other's: a key without the scope is listed none of its
  actions and is refused each, by its own name and through run_action, in the gate's words.

The patterns are tests/test_prd299_w1_key_reads_tasks.py and tests/test_prd299_w1_key_reads_agents.py.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import (
    call_tool,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)
from tests.helpers_prd299_w3_catalogue import sweep

MARKETPLACE = ("mcp:connect", "marketplace:read")
SKILLS = ("mcp:connect", "skills:read")
MARKETPLACE_READS = ("platform_browse_marketplace_plugins", "platform_browse_marketplace_skills",
                     "platform_search_packages")
SKILL_READS = ("platform_get_skill_content",)
TABLES = ("tool_execution_logs", "workspace_enabled_skills", "workspace_enabled_plugins", "skills", "sdk_api_keys")
OWN_TEXT = "Greet each guest by the name on the booking."
THEIR_TEXT = "Quote the trade price list to regulars only."
CATALOGUE_TEXT = "Open with the day's specials, then take the order."
NOT_FOUND = "Skill not found or not accessible to this workspace"  # handlers_skills.get_skill_content


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _plugin(s, tag, suffix, approval, active):
    plugin_id = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO marketplace_plugins (id, slug, name, version, description, approval_status, is_active) "
        "VALUES (CAST(:id AS uuid), :slug, :name, '1.0.0', 'Reviews for the kiosk.', :approval, :active)"),
        {"id": plugin_id, "slug": f"prd299-{tag}-{suffix}", "name": f"Kiosk {tag} {suffix}", "approval": approval,
         "active": active})
    return plugin_id


def _skill(s, name, ws=None, active=True, body=CATALOGUE_TEXT):
    return s.execute(text(
        "INSERT INTO skills (name, skill_type, workspace_id, is_active, description, prompt_template) "
        "VALUES (:n, 'cognitive', CAST(:w AS uuid), :a, :n, :p) RETURNING id"),
        {"n": name, "w": ws, "a": active, "p": body}).scalar()


def _switch_on(s, ws, table, column, row_id):
    cast = "CAST(:r AS uuid)" if column == "plugin_id" else ":r"
    s.execute(text(f"INSERT INTO {table} (workspace_id, {column}) VALUES (CAST(:w AS uuid), {cast})"),  # noqa: S608
              {"w": ws, "r": row_id})


def _package(s, tag):
    manifest = {"questions": [f"How many kiosks run {tag}?"], "guide_steps": ["Connect the till"],
                "required_connects": []}
    s.execute(text(
        "INSERT INTO marketplace_packages (id, slug, name, description, vertical_tags, matching, members, "
        "setup_manifest, showcase) VALUES (CAST(:id AS uuid), :slug, :name, 'A kiosk team.', CAST('[]' AS jsonb), "
        "CAST(:m AS jsonb), CAST(:members AS jsonb), CAST(:sm AS jsonb), false)"),
        {"id": str(uuid.uuid4()), "slug": f"prd299-{tag}-pack", "name": f"Kiosk {tag} pack",
         "m": json.dumps({"platforms": [f"kiosk{tag}"]}), "members": json.dumps([{"type": "skill", "ref": "x"}]),
         "sm": json.dumps(manifest)})


def _seed(new_session, ws, other, tag):
    """The catalogue (plugins of each state, marketplace skills of each state, a package) and each workspace's
    own skill and switches: ``ws`` switched on one plugin and one marketplace skill, ``other`` the others."""
    s = new_session()
    plugins = {"on": _plugin(s, tag, "on", "approved", True), "theirs": _plugin(s, tag, "theirs", "approved", True),
               "pending": _plugin(s, tag, "pending", "pending", True), "off": _plugin(s, tag, "off", "approved", False)}
    skills = {"on": _skill(s, f"kiosk-{tag}-greeting"), "theirs_on": _skill(s, f"kiosk-{tag}-upsell"),
              "dead": _skill(s, f"kiosk-{tag}-retired", active=False),
              "own": _skill(s, f"kiosk-{tag}-own", ws=ws, body=OWN_TEXT),
              "theirs": _skill(s, f"kiosk-{tag}-theirs", ws=other, body=THEIR_TEXT)}
    _switch_on(s, ws, "workspace_enabled_plugins", "plugin_id", plugins["on"])
    _switch_on(s, other, "workspace_enabled_plugins", "plugin_id", plugins["theirs"])
    _switch_on(s, ws, "workspace_enabled_skills", "skill_id", skills["on"])
    _switch_on(s, other, "workspace_enabled_skills", "skill_id", skills["theirs_on"])
    _package(s, tag)
    s.commit()
    s.close()
    return plugins, skills


@pytest.fixture
def shop(new_session, monkeypatch):
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-market"), make_workspace(new_session, "prd299-market-other")
    plugins, skills = _seed(new_session, ws, other, tag)
    keys = {"market": mint_server_key(new_session, ws, MARKETPLACE)["key"],
            "skills": mint_server_key(new_session, ws, SKILLS)["key"]}
    yield SimpleNamespace(ws=ws, tag=tag, plugins=plugins, skills=skills, keys=keys, new_session=new_session,
                          client=route_client(monkeypatch))
    pattern = {"p": f"prd299-{tag}-%"}
    sweep(new_session, (ws, other), TABLES, (
        ("DELETE FROM skills WHERE workspace_id IS NULL AND name LIKE :n", {"n": f"kiosk-{tag}-%"}),
        ("DELETE FROM marketplace_plugins WHERE slug LIKE :p", pattern),
        ("DELETE FROM marketplace_packages WHERE slug LIKE :p", pattern),
    ))


def _call(shop, key, name, arguments=None):
    reply = call_tool(shop.client, shop.keys[key], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(shop, key, name, arguments):
    reply = call_tool(shop.client, shop.keys[key], name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def test_a_key_lists_approved_active_plugins_marked_by_its_own_workspaces_switch(shop):
    listed = {tool["name"] for tool in list_tools(shop.client, shop.keys["market"], list_all=True)}
    assert set(MARKETPLACE_READS) <= listed
    answer = _call(shop, "market", "platform_browse_marketplace_plugins", {"search": shop.tag})
    enabled = {row["slug"]: row["is_enabled"] for row in answer["plugins"]}
    assert enabled == {f"prd299-{shop.tag}-on": True, f"prd299-{shop.tag}-theirs": False}
    assert answer["count"] == 2
    assert "pending" not in str(answer) and f"prd299-{shop.tag}-off" not in str(answer)


def test_a_key_lists_active_marketplace_skills_never_a_workspaces_own(shop):
    answer = _call(shop, "market", "run_action",
                   {"action": "platform_browse_marketplace_skills", "params": {"search": shop.tag}})
    enabled = {row["name"]: row["is_enabled"] for row in answer["skills"]}
    assert enabled == {f"kiosk-{shop.tag}-greeting": True, f"kiosk-{shop.tag}-upsell": False}
    assert {row["id"] for row in answer["skills"]} == {shop.skills["on"], shop.skills["theirs_on"]}
    for name in ("own", "theirs", "retired"):
        assert f"kiosk-{shop.tag}-{name}" not in str(answer)


def test_a_keys_package_search_ranks_the_catalogue_and_stamps_nothing(shop):
    answer = _call(shop, "market", "platform_search_packages", {"platforms": [f"kiosk{shop.tag}"]})
    assert answer["count"] == 1 and answer["searched"] == "packages"
    (match,) = answer["matches"]
    assert match["slug"] == f"prd299-{shop.tag}-pack" and match["reasons"] == [f"platform:kiosk{shop.tag}"]
    assert match["questions"] == [f"How many kiosks run {shop.tag}?"] and match["contents"] == {"skill": 1}
    s = shop.new_session()
    try:
        onboarding = s.execute(text("SELECT onboarding FROM workspaces WHERE id = CAST(:w AS uuid)"),
                               {"w": shop.ws}).scalar()
    finally:
        s.close()
    assert "funnel" not in (onboarding or {})  # a new workspace is onboarding: only a read leaves no offer


def test_a_key_reads_its_own_skill_and_a_marketplace_skill_it_switched_on(shop):
    listed = {tool["name"] for tool in list_tools(shop.client, shop.keys["skills"], list_all=True)}
    assert set(SKILL_READS) <= listed
    own = _call(shop, "skills", "platform_get_skill_content", {"skill_id": shop.skills["own"]})
    assert (own["content"], own["origin"], own["editable"]) == (OWN_TEXT, "workspace", True)
    by_name = _call(shop, "skills", "run_action", {"action": "platform_get_skill_content",
                                                   "params": {"skill_name": f"kiosk-{shop.tag}-own"}})
    assert by_name["skill_id"] == shop.skills["own"]
    catalogue = _call(shop, "skills", "platform_get_skill_content", {"skill_name": f"kiosk-{shop.tag}-greeting"})
    assert (catalogue["skill_id"], catalogue["content"], catalogue["origin"]) == (
        shop.skills["on"], CATALOGUE_TEXT, "marketplace")


def test_a_key_never_reads_another_workspaces_skill_or_one_not_switched_on(shop):
    for arguments in ({"skill_id": shop.skills["theirs"]}, {"skill_name": f"kiosk-{shop.tag}-theirs"}):
        said = _refused(shop, "skills", "platform_get_skill_content", arguments)
        assert said.startswith(NOT_FOUND) and THEIR_TEXT not in said
    not_on = _refused(shop, "skills", "platform_get_skill_content", {"skill_id": shop.skills["theirs_on"]})
    assert "is not enabled for this workspace" in not_on and CATALOGUE_TEXT not in not_on
    retired = _refused(shop, "skills", "platform_get_skill_content", {"skill_id": shop.skills["dead"]})
    assert retired.startswith(NOT_FOUND)


@pytest.mark.parametrize(("key", "names", "arguments"), [
    ("skills", MARKETPLACE_READS, {}),
    ("market", SKILL_READS, {"skill_name": "kiosk"}),
])
def test_a_key_without_the_scope_is_listed_none_and_refused_each(shop, key, names, arguments):
    listed = {tool["name"] for tool in list_tools(shop.client, shop.keys[key], list_all=True)}
    assert listed and listed.isdisjoint(names)
    for name in names:
        by_name = call_tool(shop.client, shop.keys[key], name, arguments)
        via_run = call_tool(shop.client, shop.keys[key], "run_action", {"action": name, "params": arguments})
        for reply in (by_name, via_run):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
