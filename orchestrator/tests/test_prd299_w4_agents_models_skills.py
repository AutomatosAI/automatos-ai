"""PRD-299 wave 4 (agents, part a): ``platform_list_agents`` answers ``GET /api/models/agents/cannot-run``.

- ``model_state`` 'cannot_run' keeps only the agents whose model stops them, 'by_fallback' those a fallback
  provider serves, and 'any' (the default) every one; a kept listing counts what it kept and says the filter;
- the listing says whether the owner limits the workspace to chosen models (``model_limit_on``);
- a filter that cannot be judged (the judgement unread, a visitor's view) is refused in
  ``MODEL_STATE_UNREAD_NOTE``, and a value that is not one of the three is refused before anything is read;
- on a server key's turn the fix's words offer no key card, and ``key_card`` stays in the answer;
- through POST /api/v1/mcp a key holding agents:read lists only the agents that cannot run.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w4_moves``), and the route
on the real database with the judgement stood in for.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

from config import config
from core.security.surface import SERVER_KEY, WIDGET, turn_surface
from modules.tools.discovery import agent_model_state
from modules.tools.discovery.agent_model_state import (
    BAD_MODEL_STATE, MODEL_LIMIT_ON, MODEL_STATE_UNREAD_NOTE, says_if_its_model_runs,
)
from services.agent_availability import MODEL_CANNOT_RUN
from tests.helpers_prd287_w3_read import install_key
from tests.helpers_prd287_w4_limit import switch_on
from tests.helpers_prd287_w4_moves import ANTHROPIC, GPT, OPENAI, OPENROUTER, OTHER, add_agent, moves_world
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import READ, add_agent as add_row_agent
from tests.helpers_prd299_w4_agents_a import drop_kitchen, engine_for_tests

STOPPED = {"code": "not_callable", "reason": "No key.", "fix": "Add one.", "key_card": None}


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _team(world):
    """Writer cannot run (no OpenAI key), Fine runs on its own Anthropic key."""
    from tests.helpers_prd287_w3_read import own_key

    own_key(world.db, world.workspace, ANTHROPIC)
    return {"Writer": add_agent(world.db, world.workspace, "Writer", OPENAI, GPT),
            "Fine": add_agent(world.db, world.workspace, "Fine", ANTHROPIC, OTHER)}


def _listed(world, agents, params):
    async def listing(_db, _workspace, _params):
        return {"success": True, "agents": [{"id": agent.id, "name": agent.name} for agent in agents],
                "count": len(agents)}

    return asyncio.run(says_if_its_model_runs(listing)(world.db, world.workspace, params))


def test_cannot_run_keeps_only_the_agents_whose_model_stops_them(world):
    team = _team(world)
    every = _listed(world, team.values(), {})
    assert {agent["name"] for agent in every["agents"]} == {"Writer", "Fine"} and every[MODEL_LIMIT_ON] is False

    stopped = _listed(world, team.values(), {"model_state": "cannot_run"})
    assert [agent["name"] for agent in stopped["agents"]] == ["Writer"]
    assert (stopped["count"], stopped["model_state"]) == (1, "cannot_run")
    assert MODEL_CANNOT_RUN in stopped["agents"][0]


def test_by_fallback_keeps_the_agents_a_fallback_serves(world, monkeypatch):
    install_key(monkeypatch, OPENROUTER)
    team = _team(world)
    served = _listed(world, team.values(), {"model_state": "by_fallback"})
    assert [agent["name"] for agent in served["agents"]] == ["Writer"]
    assert served["agents"][0]["served_by"] == OPENROUTER


def test_the_listing_says_the_owner_limits_the_models(world):
    team = _team(world)
    switch_on(world.db, world.workspace)
    assert _listed(world, team.values(), {})[MODEL_LIMIT_ON] is True


def test_a_filter_that_cannot_be_judged_is_refused(world, monkeypatch):
    team = _team(world)

    def unreadable(*_args):
        raise RuntimeError("the read failed")

    with turn_surface(WIDGET, ("chat", "agents:read")):
        assert _listed(world, team.values(), {"model_state": "cannot_run"}) == {
            "success": False, "error": MODEL_STATE_UNREAD_NOTE}
    monkeypatch.setattr(agent_model_state, "read_model_states", unreadable)
    assert _listed(world, team.values(), {"model_state": "by_fallback"}) == {
        "success": False, "error": MODEL_STATE_UNREAD_NOTE}
    assert _listed(world, team.values(), {})["model_state_unread"] is True
    assert _listed(world, team.values(), {"model_state": "broken"}) == {"success": False, "error": BAD_MODEL_STATE}


def test_on_a_keys_turn_the_fix_offers_no_key_card(world):
    writer = _team(world)["Writer"]
    with turn_surface(SERVER_KEY, ("mcp:connect", "agents:read"), key="sdk:prd299-w4"):
        stopped = _listed(world, [writer], {})["agents"][0][MODEL_CANNOT_RUN]
    assert stopped["key_card"] == OPENAI and "platform_show_key_card" not in stopped["fix"]
    person = _listed(world, [writer], {})["agents"][0][MODEL_CANNOT_RUN]
    assert "platform_show_key_card" in person["fix"]


def test_where_the_install_keeps_keys_the_listing_still_filters(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    team = _team(world)
    # the workspace's own Anthropic key is not read here, so Fine cannot run either
    stopped = _listed(world, team.values(), {"model_state": "cannot_run"})
    assert [a["name"] for a in stopped["agents"]] == ["Writer", "Fine"]
    install_key(monkeypatch, ANTHROPIC)  # the install's own key serves Fine
    assert [a["name"] for a in _listed(world, team.values(), {"model_state": "cannot_run"})["agents"]] == ["Writer"]


# ── through the route ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    eng = engine_for_tests()
    yield eng
    eng.dispose()


@pytest.fixture
def kitchen(new_session, monkeypatch):
    tag = uuid.uuid4().hex[:10]
    ws = make_workspace(new_session, "prd299-w4-models")
    s = new_session()
    agents = {"stopped": add_row_agent(s, ws, f"Stopped {tag}"), "fine": add_row_agent(s, ws, f"Fine {tag}")}
    s.commit()
    s.close()
    told = []

    def judged(_db, _ws, *on_a_keys_turn):
        told.append(on_a_keys_turn)
        return {agents["stopped"]: {MODEL_CANNOT_RUN: dict(STOPPED)}}

    monkeypatch.setattr(agent_model_state, "read_model_states", judged)
    key = mint_server_key(new_session, ws, READ)["key"]
    yield NS(ws=ws, agents=agents, key=key, told=told, client=route_client(monkeypatch))
    drop_kitchen(new_session, (ws,), tag)


def test_a_key_lists_only_the_agents_that_cannot_run(kitchen):
    reply = call_tool(kitchen.client, kitchen.key, "platform_list_agents", {"model_state": "cannot_run"})
    assert reply["isError"] is False, tool_text(reply)
    listed = tool_json(reply)
    assert [agent["id"] for agent in listed["agents"]] == [kitchen.agents["stopped"]]
    assert listed["count"] == 1 and listed[MODEL_LIMIT_ON] is False
    assert kitchen.told == [(True,)]  # read as a key's turn: no key card offered in the words
