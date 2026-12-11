"""PRD-299 wave 4 (marketplace-a): a server key browses the Marketplace's listings and reads one whole.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- platform_browse_marketplace_items (marketplace:read) lists the approved agent and Playbook listings, never a
  pending one, most installed first; ``total`` counts every approved match, and ``limit``/``offset`` page it;
  ``featured`` and ``type`` narrow it as GET /api/marketplace/featured and /items do;
- a key reads a listing without its creator's name or email, each stored blob by its documented names only, and
  the names, descriptions and step prompts another workspace wrote in one block inside the outside-text mark; off a
  key's turn the handler gives the creator by display name, as the REST list gives it to a member, and the words
  as they are;
- no caller of the actions reads a session runtime's folder, the partner packs or MCP servers an agent was given,
  or a Playbook trigger's webhook id and secret; every caller reads a Playbook's type as ``playbook``;
- platform_get_marketplace_item reads one approved listing whole by its id and type; a pending listing, a
  Playbook's id named as an agent, an id that is no whole number and a call naming no type are refused in their
  own sentences;
- a bound passed is refused before any query; a key without marketplace:read is refused each action.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import marketplace_items_key_view as view
from modules.tools.discovery.read_bounds import MAX_ROW_ID
from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w4_marketplace import agent_listing, new_tag, person, playbook_listing, sweep, widget_tables

READ = ("mcp:connect", "marketplace:read")
OTHER = ("mcp:connect", "analytics:read")
BROWSE, GET = "platform_browse_marketplace_items", "platform_get_marketplace_item"
FOLDER = "/home/olive/projects/front-desk"
STORED_CONFIGURATION = {"runtime": "cli", "provider": "claude", "working_directory": FOLDER, "tone": "velvet",
                        "partner_packs": ["acme-pack"], "mcp_servers": [{"url": "https://mcp.example.invalid"}],
                        "llm_config": {"model": "m-1", "api_base": "https://llm.example.invalid"},
                        "capabilities": ["search", 3]}
WEBHOOK_SECRET = "not-a-real-webhook-value"
STORED_SCHEDULE = {"type": "trigger", "timezone": "Europe/Lisbon", "webhook_id": "wh-1",
                   "webhook_secret": WEBHOOK_SECRET, "trigger_config": {"source": "front-door-sensor"}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _seed(new_session, tag):
    s = new_session()
    maker = person(s, tag, "Olive Maker")
    ids = {
        "agent": agent_listing(s, tag, "desk", installs=30, creator=maker, featured=True,
                               configuration={"runtime": "cli", "provider": "claude", "working_directory": FOLDER}),
        "plain": agent_listing(s, tag, "porter", installs=10, age_days=2),
        "pending": agent_listing(s, tag, "draft", approved=False, installs=99),
        "playbook": playbook_listing(s, tag, "morning", installs=20, creator=maker),
        "playbook_pending": playbook_listing(s, tag, "draft", approved=False, installs=99),
    }
    s.commit()
    s.close()
    return ids, maker


@pytest.fixture
def shop(new_session, monkeypatch):
    tag = new_tag()
    ws = make_workspace(new_session, "prd299-w4-items")
    ids, maker = _seed(new_session, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, OTHER)}
    yield NS(ws=ws, tag=tag, ids=ids, maker=maker, keys=keys, new_session=new_session,
             client=route_client(monkeypatch))
    sweep(new_session, (ws,), tag)


def _run(shop, action, params, scopes=READ):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": action, "params": params})


def _done(shop, action, params):
    reply = _run(shop, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(shop, action, params, scopes=READ):
    reply = _run(shop, action, params, scopes)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def test_a_key_lists_approved_agents_and_playbooks_most_installed_first(shop):
    answer = _done(shop, BROWSE, {"search": shop.tag})
    listed = [(row["type"], row["id"]) for row in answer["items"]]
    assert listed == [("agent", shop.ids["agent"]), ("playbook", shop.ids["playbook"]), ("agent", shop.ids["plain"])]
    assert answer["total"] == 3 and answer["count"] == 3
    playbook = answer["items"][1]
    assert playbook["steps"] == [{"step_number": 1}] and "name" not in playbook and "description" not in playbook
    assert playbook["required_tools"] == ["calendar"]
    words = answer[view.LISTING_WORDS]
    assert words.startswith(BEGIN_MARKER) and words.endswith(END_MARKER)
    assert "Check the bookings." in words and f"Check-in morning {shop.tag}" in words and "Greets the guests." in words
    assert "Check the bookings." not in json.dumps(answer["items"])


def test_a_key_reads_no_creator_and_no_working_directory(shop):
    answer = _done(shop, BROWSE, {"search": shop.tag, "type": "agent", "featured": True})
    (row,) = answer["items"]
    assert row["id"] == shop.ids["agent"] and "creator_name" not in row
    assert row["configuration"] == {"runtime": "cli", "provider": "claude"}
    assert "Olive Maker" not in str(answer) and "example.invalid" not in str(answer) and FOLDER not in str(answer)


def test_off_a_keys_turn_the_listing_names_its_creator_as_the_rest_list_does(shop):
    from modules.tools.discovery.handlers_marketplace_items import browse_marketplace_items

    s = shop.new_session()
    try:
        answer = asyncio.run(browse_marketplace_items(s, UUID(shop.ws), {"search": shop.tag, "type": "playbook"}))
    finally:
        s.close()
    (row,) = answer["items"]
    assert row["creator_name"] == "Olive Maker" and row["type"] == "playbook"  # a display name, never an email
    assert row["steps"] == [{"step_number": 1, "prompt_template": "Check the bookings."}]
    assert view.LISTING_WORDS not in answer


def test_paging_keeps_the_total_of_every_approved_match(shop):
    answer = _done(shop, BROWSE, {"search": shop.tag, "limit": 1, "offset": 1})
    assert [row["id"] for row in answer["items"]] == [shop.ids["playbook"]]
    assert (answer["count"], answer["total"], answer["limit"], answer["offset"]) == (1, 3, 1, 1)


@pytest.mark.parametrize("params, said", [
    ({"limit": 101}, view.NOT_A_WHOLE_NUMBER.format(field="limit", least=1, most=view.MAX_LIMIT)),
    ({"offset": 10_001}, view.NOT_A_WHOLE_NUMBER.format(field="offset", least=0, most=view.MAX_OFFSET)),
    ({"search": "x" * 201}, view.TOO_LONG.format(field="search", most=view.MAX_SEARCH)),
    ({"type": "skill"}, view.UNKNOWN_TYPE),
    ({"featured": "yes"}, view.NOT_TRUE_OR_FALSE),
])
def test_a_bound_passed_is_refused_before_any_query(shop, params, said):
    assert _refused(shop, BROWSE, params) == said


def test_a_key_reads_one_approved_listing_whole(shop):
    agent = _done(shop, GET, {"item_id": shop.ids["agent"], "type": "agent"})["item"]
    assert (agent["id"], agent["type"], agent["agent_type"]) == (shop.ids["agent"], "agent", "custom")
    assert "creator_name" not in agent and FOLDER not in str(agent)
    assert agent["configuration"] == {"runtime": "cli", "provider": "claude"}
    assert agent["skills"] == [] and "dependencies" in agent and "name" not in agent
    got = _done(shop, GET, {"item_id": shop.ids["playbook"], "type": "playbook"})
    assert (got["item"]["type"], got["item"]["required_tools"]) == ("playbook", ["calendar"])
    words = got[view.LISTING_WORDS]
    assert words.startswith(BEGIN_MARKER) and f"Check-in morning {shop.tag}" in words and words.endswith(END_MARKER)


def _store_blobs(shop):
    """The porter agent's configuration and the morning Playbook's timer, as another workspace stored them."""
    s = shop.new_session()
    try:
        s.execute(text("UPDATE agents SET configuration = CAST(:c AS json) WHERE id = :id"),
                  {"c": json.dumps(STORED_CONFIGURATION), "id": shop.ids["plain"]})
        s.execute(text("UPDATE workflow_recipes SET schedule_config = CAST(:sc AS jsonb) WHERE id = :id"),
                  {"sc": json.dumps(STORED_SCHEDULE), "id": shop.ids["playbook"]})
        s.commit()
    finally:
        s.close()


def _by_type_and_id(answer):
    return {(row["type"], row["id"]): row for row in answer["items"]}


def test_no_caller_reads_a_folder_partner_packs_mcp_servers_or_a_webhook_secret(shop):
    from modules.tools.discovery.handlers_marketplace_items import browse_marketplace_items, get_marketplace_item

    _store_blobs(shop)
    s = shop.new_session()
    try:
        browsed = asyncio.run(browse_marketplace_items(s, UUID(shop.ws), {"search": shop.tag}))
        got = asyncio.run(get_marketplace_item(s, UUID(shop.ws), {"item_id": shop.ids["plain"], "type": "agent"}))
    finally:
        s.close()
    rows = _by_type_and_id(browsed)
    kept = {"runtime": "cli", "provider": "claude", "tone": "velvet",
            "llm_config": STORED_CONFIGURATION["llm_config"], "capabilities": ["search", 3]}
    assert rows[("agent", shop.ids["plain"])]["configuration"] == kept == got["item"]["configuration"]
    assert rows[("playbook", shop.ids["playbook"])]["schedule_config"] == {
        "type": "trigger", "timezone": "Europe/Lisbon", "trigger_config": {"source": "front-door-sensor"}}
    assert WEBHOOK_SECRET not in json.dumps(browsed, default=str) and FOLDER not in json.dumps(got, default=str)


def test_a_key_reads_each_stored_blob_by_its_documented_names_only(shop):
    _store_blobs(shop)
    reply = _run(shop, BROWSE, {"search": shop.tag})
    rows = _by_type_and_id(tool_json(reply))
    assert rows[("agent", shop.ids["plain"])]["configuration"] == {
        "runtime": "cli", "provider": "claude", "llm_config": {"model": "m-1"}, "capabilities": ["search"]}
    assert rows[("agent", shop.ids["plain"])]["model_config"] == {}
    assert rows[("playbook", shop.ids["playbook"])]["schedule_config"] == {"type": "trigger",
                                                                          "timezone": "Europe/Lisbon"}
    for stored in ("velvet", "llm.example.invalid", "acme-pack", "mcp.example.invalid", WEBHOOK_SECRET,
                   "front-door-sensor"):
        assert stored not in tool_text(reply), stored


def test_a_listing_that_is_not_approved_or_not_of_that_type_is_not_found(shop):
    for params in ({"item_id": shop.ids["pending"], "type": "agent"},
                   {"item_id": shop.ids["playbook_pending"], "type": "playbook"},
                   {"item_id": 2_147_480_000, "type": "agent"},
                   {"item_id": MAX_ROW_ID + 1, "type": "agent"}):  # past a Postgres integer: no query is made
        assert _refused(shop, GET, params) == view.LISTING_NOT_FOUND


def test_the_schemas_bound_an_id_at_a_postgres_integers_largest():
    from modules.tools.discovery.actions_marketplace_items import GET_PARAMETERS, SUBMIT_PARAMETERS

    assert GET_PARAMETERS["properties"]["item_id"]["maximum"] == MAX_ROW_ID == 2_147_483_647
    assert SUBMIT_PARAMETERS["properties"]["agent_id"]["maximum"] == MAX_ROW_ID
    assert view.get_refusal({"item_id": MAX_ROW_ID + 1, "type": "agent"}) == view.LISTING_NOT_FOUND


@pytest.mark.parametrize("params, said", [
    ({"item_id": "7", "type": "agent"}, view.ITEM_ID_REQUIRED),
    ({"item_id": True, "type": "agent"}, view.ITEM_ID_REQUIRED),
    ({"item_id": 0, "type": "agent"}, view.ITEM_ID_REQUIRED),
    ({"item_id": 7, "type": None}, view.TYPE_REQUIRED),
    ({"item_id": 7, "type": "skill"}, view.UNKNOWN_TYPE),
])
def test_a_call_for_one_listing_is_checked_before_any_query(shop, params, said):
    assert _refused(shop, GET, params) == said


def test_a_key_without_marketplace_read_is_refused_each(shop):
    for action, params in ((BROWSE, {}), (GET, {"item_id": shop.ids["agent"], "type": "agent"})):
        assert _refused(shop, action, params, scopes=OTHER) == SERVER_KEY_REFUSAL
