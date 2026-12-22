"""PRD-299 wave 4 (marketplace-a): a server key asks a person to send a workspace agent to the Marketplace.

Through POST /api/v1/mcp with real keys, the real handlers and the real database, and the handler entered on a
key's turn as the run after a person's yes enters it:

- platform_submit_marketplace_agent (marketplace:write) waits for a person: the call makes exactly one approval,
  its card naming the agent by its stored name and id and saying the copy goes to the review queue, and no
  listing is made before the yes;
- the rule refuses, before anybody is asked, a call naming no agent or naming it by anything but a whole number,
  Auto, another workspace's agent, a session agent, an icon past its bound, and a workspace that already has
  ``MOST_WAITING`` listings submitted for no person waiting for review: each in its own sentence, no approval made;
- the granted run, on the key's turn, copies the agent into a listing of no workspace that waits for review,
  names no creator (a person the call says it is made for is not read on a key's turn) and keeps the category
  and icon; it still refuses a session agent and Auto, making nothing;
- off a key's turn the submission is made for the person the executor stamps: a trusted person's is published
  at once, and with no person it waits for review; a session agent is refused on every turn;
- the action is in the executor's lists (who a call is made for, the hierarchy check) and its rule is the one
  key_pre_ask puts a key's call to; a key without marketplace:write is refused.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import marketplace_submit_key_rule as said
from modules.tools.discovery.handlers_marketplace_items import IN_REVIEW, PUBLISHED, submit_marketplace_agent
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import add_agent, count
from tests.helpers_prd299_w3_catalogue_writes import grant_reasons, grants, quiet
from tests.helpers_prd299_w4_marketplace import agent_listing, new_tag, person, sweep, widget_tables

WRITE = ("mcp:connect", "marketplace:write")
READ = ("mcp:connect", "marketplace:read")
SUBMIT = "platform_submit_marketplace_agent"
A_KEY = "sdk:00000000-0000-4000-8000-000000000404"
LISTINGS_OF = ("SELECT count(*) FROM agents WHERE owner_type = 'marketplace' AND workspace_id IS NULL "
               "AND cloned_from_id = :a")
LISTING = ("SELECT is_approved, original_creator_id, created_by, workspace_id, marketplace_category, "
           "marketplace_icon, name, configuration FROM agents WHERE id = :id")
SESSION = {"runtime": "cli", "provider": "claude", "working_directory": "/home/olive/front-desk"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, tag):
    s = new_session()
    agents = {"baker": add_agent(s, ws, f"Baker {tag}", configuration={"modules": {"grants": ["x"]}}),
              "auto": add_agent(s, ws, f"Auto {tag}", system=True, agent_type="system"),
              "writer": add_agent(s, ws, f"Writer {tag}", configuration=SESSION),
              "theirs": add_agent(s, other, f"Theirs {tag}")}
    trusted = person(s, tag, "Tess Trusted")
    for index in range(5):  # five approved listings make a person trusted
        agent_listing(s, tag, f"approved-{index}", creator=trusted)
    s.commit()
    s.close()
    return agents, trusted


@pytest.fixture
def shop(new_session, monkeypatch):
    quiet(monkeypatch)
    tag = new_tag()
    ws, other = make_workspace(new_session, "prd299-w4-submit"), make_workspace(new_session, "prd299-w4-submit-x")
    agents, trusted = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (WRITE, READ)}
    yield NS(ws=ws, other=other, tag=tag, agents=agents, trusted=trusted, keys=keys, new_session=new_session,
             client=route_client(monkeypatch))
    sweep(new_session, (ws, other), tag)


def _run(shop, params, scopes=WRITE):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": SUBMIT, "params": params})


def _refused(shop, params, scopes=WRITE):
    reply = _run(shop, params, scopes)
    assert reply["isError"] is True, tool_text(reply)
    assert grants(shop.new_session, shop.ws) == 0
    return tool_text(reply)


def _listings_of(shop, agent):
    return count(shop.new_session, LISTINGS_OF, a=shop.agents[agent])


def _handler(shop, params, *, a_keys):
    """The handler on a session of its own: on a key's turn, as the granted run enters it, or off it."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = shop.new_session()
    try:
        if not a_keys:
            return asyncio.run(submit_marketplace_agent(s, UUID(shop.ws), params))
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            return asyncio.run(submit_marketplace_agent(s, UUID(shop.ws), params))
    finally:
        s.close()


def _listing(shop, item_id):
    s = shop.new_session()
    try:
        return s.execute(text(LISTING), {"id": item_id}).first()
    finally:
        s.close()


def test_a_keys_submission_waits_for_a_person_and_its_card_names_the_agent(shop):
    reply = _run(shop, {"agent_id": shop.agents["baker"]})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", SUBMIT)
    assert grants(shop.new_session, shop.ws) == 1
    (reason,) = grant_reasons(shop.new_session, shop.ws)
    assert f"'Baker {shop.tag}' (agent #{shop.agents['baker']})" in reason
    assert "Marketplace's review queue" in reason
    assert _listings_of(shop, "baker") == 0  # nothing is copied before a person's yes


@pytest.mark.parametrize("which, params, sentence", [
    ("no agent", {"agent_id": None}, said.NAME_THE_AGENT),
    ("a number written as text", {"agent_id": "12"}, said.NAME_THE_AGENT),
    ("a fraction", {"agent_id": 12.5}, said.NAME_THE_AGENT),
    ("an icon past its bound", {"icon": "x" * 17}, said.TOO_LONG.format(field="icon", most=said.MAX_ICON)),
    ("an id past a Postgres integer", {"agent_id": 2_147_483_648}, said.AGENT_NOT_FOUND),
])
def test_a_call_the_rule_refuses_asks_nobody(shop, which, params, sentence):
    sent = {"agent_id": shop.agents["baker"], **params}
    assert _refused(shop, sent) == sentence, which
    assert _listings_of(shop, "baker") == 0


@pytest.mark.parametrize("agent, sentence", [
    ("auto", said.AGENT_NOT_FOUND), ("theirs", said.AGENT_NOT_FOUND), ("writer", said.SESSION_AGENT)])
def test_an_agent_no_key_may_submit_is_refused_and_nobody_is_asked(shop, agent, sentence):
    assert _refused(shop, {"agent_id": shop.agents[agent]}) == sentence
    assert _listings_of(shop, agent) == 0


def test_a_workspace_with_its_most_waiting_submissions_is_refused(shop):
    s = shop.new_session()
    for index in range(said.MOST_WAITING):
        agent_listing(s, shop.tag, f"waiting-{index}", approved=False, cloned_from=shop.agents["baker"])
    s.commit()
    s.close()
    assert _refused(shop, {"agent_id": shop.agents["baker"]}) == said.TOO_MANY_WAITING.format(
        count=said.MOST_WAITING, most=said.MOST_WAITING)


def test_the_granted_run_copies_the_agent_into_a_listing_that_waits_and_names_no_creator(shop):
    answer = _handler(shop, {"agent_id": shop.agents["baker"], "category": "front desk", "icon": "*",
                             "_driving_user_id": shop.trusted}, a_keys=True)
    assert (answer["success"], answer["auto_approved"], answer["message"]) == (True, False, IN_REVIEW)
    row = _listing(shop, answer["item_id"])
    assert (row.is_approved, row.original_creator_id, row.created_by, row.workspace_id) == (False, None, None, None)
    assert (row.marketplace_category, row.marketplace_icon, row.name) == ("front desk", "*", f"Baker {shop.tag}")
    configuration = row.configuration if isinstance(row.configuration, dict) else json.loads(row.configuration)
    assert "modules" not in configuration  # the workspace's module grants stay with the workspace


def test_the_granted_run_still_refuses_a_session_agent_and_auto(shop):
    for agent, sentence in (("writer", said.SESSION_AGENT), ("auto", said.AGENT_NOT_FOUND)):
        answer = _handler(shop, {"agent_id": shop.agents[agent]}, a_keys=True)
        assert answer == {"success": False, "error": sentence}
        assert _listings_of(shop, agent) == 0


def test_off_a_keys_turn_a_trusted_persons_submission_is_published_at_once(shop):
    answer = _handler(shop, {"agent_id": shop.agents["baker"], "_driving_user_id": shop.trusted}, a_keys=False)
    assert (answer["auto_approved"], answer["message"]) == (True, PUBLISHED)
    row = _listing(shop, answer["item_id"])
    assert (row.is_approved, row.original_creator_id) == (True, shop.trusted)


def test_off_a_keys_turn_with_no_person_the_submission_waits_and_a_session_agent_is_refused(shop):
    answer = _handler(shop, {"agent_id": shop.agents["baker"]}, a_keys=False)
    assert (answer["auto_approved"], _listing(shop, answer["item_id"]).is_approved) == (False, False)
    refused = _handler(shop, {"agent_id": shop.agents["writer"]}, a_keys=False)
    assert refused == {"success": False, "error": said.SESSION_AGENT}


def test_the_action_is_in_the_executors_lists_and_its_rule_is_the_key_pre_asks():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS, _HIERARCHY_TARGETS
    from modules.tools.execution.key_pre_ask import RULE_HOMES

    assert SUBMIT in _DRIVER_AWARE_ACTIONS and _HIERARCHY_TARGETS[SUBMIT][1] == "agent_id"
    assert RULE_HOMES[SUBMIT] == "modules.tools.discovery.marketplace_submit_key_rule"


def test_a_key_without_marketplace_write_is_refused(shop):
    assert _refused(shop, {"agent_id": shop.agents["baker"]}, scopes=READ) == SERVER_KEY_REFUSAL
