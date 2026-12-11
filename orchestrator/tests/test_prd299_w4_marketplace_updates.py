"""PRD-299 wave 4 (marketplace-a): a server key lists its workspace's Automatos Cloud items that moved on.

Through POST /api/v1/mcp with real keys, the real handler and the real database:

- platform_list_marketplace_updates (marketplace:read) lists this workspace's copies of a Cloud agent with a newer
  Cloud version, from the function GET /api/marketplace/cloud-sync/updates answers with; another workspace's copy
  and a copy already at the Cloud's version are not listed;
- a key reads each installed copy by its id and version, and its name only when it also holds agents:read (R2);
  off a key's turn the copies are named, as on REST;
- on the hosted edition the answer is an empty list and a note saying why, never a failure;
- a key without marketplace:read is refused.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.marketplace_bundles.updates import HOSTED_NO_CLOUD_ITEMS
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_catalogue_writes import from_the_cloud
from tests.helpers_prd299_w4_marketplace import agent_listing, new_tag, sweep, widget_tables

READ = ("mcp:connect", "marketplace:read")
NAMES = ("mcp:connect", "marketplace:read", "agents:read")
OTHER = ("mcp:connect", "analytics:read")
UPDATES = "platform_list_marketplace_updates"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _copy(s, ws, listing, name, version):
    """The workspace's copy of a Cloud listing, at ``version``; its id."""
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, owner_type, cloned_from_id, version, "
        "configuration) VALUES (:n, 'custom', CAST(:w AS uuid), 'active', 'workspace', :l, :v, "
        "CAST('{}' AS json)) RETURNING id"), {"n": name, "w": ws, "l": listing, "v": version}).scalar()


def _seed(new_session, ws, other, tag):
    s = new_session()
    moved, current = agent_listing(s, tag, "moved"), agent_listing(s, tag, "current")
    for listing in (moved, current):
        from_the_cloud(s, agent_id=listing)
    copies = {"old": _copy(s, ws, moved, f"Front desk {tag}", "0.9.0"),
              "current": _copy(s, ws, current, f"Night desk {tag}", "1.0.0"),
              "theirs": _copy(s, other, current, f"Their desk {tag}", "0.1.0")}
    s.commit()
    s.close()
    return {"moved": moved, "current": current}, copies


@pytest.fixture
def shop(new_session, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    tag = new_tag()
    ws, other = make_workspace(new_session, "prd299-w4-updates"), make_workspace(new_session, "prd299-w4-upd-x")
    listings, copies = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, NAMES, OTHER)}
    yield NS(ws=ws, tag=tag, listings=listings, copies=copies, keys=keys, new_session=new_session,
             client=route_client(monkeypatch))
    sweep(new_session, (ws, other), tag)


def _run(shop, scopes=READ):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": UPDATES, "params": {}})


def _done(shop, scopes=READ):
    reply = _run(shop, scopes)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _mine(shop, answer):
    return [update for update in answer["updates"] if update["kind"] == "agent"
            and update["cloudId"] in shop.listings.values()]


def test_a_key_lists_its_copies_with_a_newer_cloud_version_by_id_and_version(shop):
    (update,) = _mine(shop, _done(shop))
    assert (update["cloudId"], update["name"]) == (shop.listings["moved"], f"Concierge moved {shop.tag}")
    assert update["installed"] == [{"id": shop.copies["old"], "version": "0.9.0"}]
    assert update["available"]["version"] == "1.0.0"


def test_a_key_holding_agents_read_reads_each_copys_name(shop):
    (update,) = _mine(shop, _done(shop, NAMES))
    assert update["installed"] == [{"id": shop.copies["old"], "name": f"Front desk {shop.tag}", "version": "0.9.0"}]


def test_off_a_keys_turn_the_copies_are_named_as_on_rest(shop):
    from modules.tools.discovery.handlers_marketplace_catalogue import list_marketplace_updates
    from services.marketplace_bundles.updates import updates

    s = shop.new_session()
    try:
        answer = asyncio.run(list_marketplace_updates(s, UUID(shop.ws), {}))
        route_answer = updates(s, UUID(shop.ws))
    finally:
        s.close()
    assert answer["updates"] == route_answer["updates"]
    (update,) = _mine(shop, answer)
    assert update["installed"][0]["name"] == f"Front desk {shop.tag}"


def test_the_hosted_edition_answers_an_empty_list_and_why(shop, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    assert _done(shop) == {"updates": [], "count": 0, "note": HOSTED_NO_CLOUD_ITEMS}


def test_a_key_without_marketplace_read_is_refused(shop):
    reply = _run(shop, OTHER)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
