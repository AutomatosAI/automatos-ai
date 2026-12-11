"""PRD-299 wave 4 (agents, part a): what a server key sets of an agent (its persona, model and plugins), and
what platform_get_agent adds with ``include``.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- platform_set_agent_persona gives an agent of the workspace a global persona or one of the workspace's own;
  another workspace's persona answers as one that is not there, and Auto, an agent only a role sees and a row
  of another workspace are refused before anything changes. Off a key's turn the bounds hold, and Auto's own row
  is changed only on a person's turn;
- platform_set_agent_model_config lays the fields sent over the stored model config (every other key kept),
  stores what the route's checks give back, holds max_tokens to the model's own output limit, and is refused
  for a session agent and for Auto on a key's turn;
- platform_set_agent_plugins runs on the call when it adds no plugin the agent lacks; one that adds a plugin
  waits for a person, its card naming each plugin added and taken away by name and slug and the skills it
  switches on, and changes nothing. A plugin the workspace has not switched on, and Auto, are refused before
  anybody is asked; a plugin the agent holds already is not judged, so a reorder keeps one withdrawn since.
  Granted, the agent holds the new list;
- platform_get_agent with include ['persona', 'plugins'] adds the agent's persona and its plugins; a persona of
  another workspace is not read into it, a visitor's view gets neither, and an unknown choice is refused;
- a key without agents:write is refused each, in the gate's words.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import agent_config_fields as bounds
from modules.tools.discovery import handlers_agent_config as said
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import READ, WRITE, count, seed
from tests.helpers_prd299_w3_catalogue_writes import grant_reasons, grants, plugin, quiet, switch_on
from tests.helpers_prd299_w4_agents_a import (
    drop_kitchen, engine_for_tests, give_persona, hold_plugin, off_a_keys_turn, on_a_keys_turn, persona,
)

SET_PERSONA, MODEL, PLUGINS = ("platform_set_agent_persona", "platform_set_agent_model_config",
                               "platform_set_agent_plugins")
HELD = "SELECT count(*) FROM agent_assigned_plugins WHERE agent_id = :a"
HOLDS = "SELECT count(*) FROM agent_assigned_plugins WHERE agent_id = :a AND plugin_id = CAST(:p AS uuid)"
HAS_PERSONA = "SELECT count(*) FROM agents WHERE id = :a AND persona_id = CAST(:p AS uuid)"
MODEL_IS = "SELECT count(*) FROM agents WHERE id = :a AND model_config->>'model_id' = :m"
PROMPT_IS = "SELECT count(*) FROM agents WHERE id = :a AND custom_persona_prompt = :p"
KEPT = "SELECT count(*) FROM agents WHERE id = :a AND model_config->>'source' = :s AND model_config->>'top_k' = '5'"
GPT = "openai/gpt-4.1-mini"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    eng = engine_for_tests()
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, tag):
    agents = seed(new_session, ws, prefix=f"{tag} ")
    s = new_session()
    personas = {"global": persona(s, tag, "Platform Chef"), "own": persona(s, tag, "House Voice", ws=ws),
                "theirs": persona(s, tag, "Their Voice", ws=other)}
    plugins = {name: plugin(s, tag, name) for name in ("held", "also", "off")}
    for name in ("held", "also"):
        switch_on(s, ws, plugin_id=plugins[name])
    hold_plugin(s, agents["baker"], plugins["held"])
    give_persona(s, agents["baker"], personas["own"])
    s.commit()
    s.close()
    return agents, personas, plugins


@pytest.fixture
def kitchen(new_session, monkeypatch):
    quiet(monkeypatch)
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-w4-config"), make_workspace(new_session, "prd299-w4-other")
    agents, personas, plugins = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, WRITE)}
    yield NS(ws=ws, other=other, tag=tag, agents=agents, personas=personas, plugins=plugins, keys=keys,
             new_session=new_session, client=route_client(monkeypatch))
    drop_kitchen(new_session, (ws, other), tag)


def _run(kitchen, scopes, action, params):
    return call_tool(kitchen.client, kitchen.keys[scopes], "run_action", {"action": action, "params": params})


def _done(kitchen, scopes, action, params):
    reply = _run(kitchen, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(kitchen, scopes, action, params):
    """The sentence a refused call reads; nothing was asked about it."""
    reply = _run(kitchen, scopes, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert grants(kitchen.new_session, kitchen.ws) == 0
    return tool_text(reply)


def _passes_the_routes_checks(monkeypatch, most=4096):
    """The route's model checks pass the call as sent, on the 'openrouter' route; the model writes ``most``."""
    import api.agent_model_config as checks
    import api.llm_marketplace as catalogue

    monkeypatch.setattr(checks, "checked_model_config", lambda _db, _ws, _agent, sent: {**sent,
                                                                                         "provider": "openrouter"})
    monkeypatch.setattr(catalogue, "route_for_workspace",
                        lambda _db, _model, _provider, _ws: NS(max_output_tokens=most))


# ── platform_set_agent_persona ──────────────────────────────────────────────


def test_a_key_gives_an_agent_a_persona_it_may_have(kitchen):
    baker, chef = kitchen.agents["baker"], kitchen.personas["global"]
    done = _done(kitchen, WRITE, SET_PERSONA, {"agent_id": baker, "persona_id": chef})
    assert done["persona"]["persona_name"] == f"Platform Chef {kitchen.tag}"
    assert count(kitchen.new_session, HAS_PERSONA, a=baker, p=chef) == 1

    theirs = {"agent_id": baker, "persona_id": kitchen.personas["theirs"]}
    assert _refused(kitchen, WRITE, SET_PERSONA, theirs) == said.PERSONA_NOT_FOUND
    assert count(kitchen.new_session, HAS_PERSONA, a=baker, p=chef) == 1


def test_a_key_never_sets_the_persona_of_auto_or_an_agent_only_a_role_sees(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    for who in ("auto", "admins"):
        params = {"agent_id": kitchen.agents[who], "custom_prompt": "Be mine.", "use_custom": True}
        # the executor's agent gate answers first, its sentence after the action's name and reason
        assert PROTECTED_REFUSAL in _refused(kitchen, WRITE, SET_PERSONA, params), who
        assert count(kitchen.new_session, PROMPT_IS, a=kitchen.agents[who], p="Be mine.") == 0, who


def test_the_persona_bounds_hold_on_every_turn(kitchen):
    baker = kitchen.agents["baker"]
    too_long = {"agent_id": baker, "custom_prompt": "p" * 20001}
    assert _refused(kitchen, WRITE, SET_PERSONA, too_long) == bounds.PROMPT_TOO_LONG.format(length=20001)
    off = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_persona,
                          {"agent_id": baker, "persona_id": "house"})
    assert off == {"success": False, "error": bounds.NOT_A_PERSONA_ID}
    elsewhere = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_persona, {"agent_id": 10**9})
    assert elsewhere["error"] == said.NOT_HERE.format(id=10**9)


def test_autos_own_row_is_changed_only_on_a_persons_turn(kitchen):
    auto = kitchen.agents["auto"]
    params = {"agent_id": auto, "custom_prompt": "Plain words.", "use_custom": True}
    refused = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_persona, params)
    assert refused == {"success": False, "error": said.AUTOS_SOUL}
    done = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_persona,
                           {**params, "_driving_user_id": 1})
    assert done["success"] is True and done["persona"]["custom_persona_prompt"] == "Plain words."


def test_the_executor_tells_the_persona_handler_who_the_call_is_made_for():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert SET_PERSONA in _DRIVER_AWARE_ACTIONS  # a model-sent _driving_user_id is stripped, the server's stamped


# ── platform_set_agent_model_config ─────────────────────────────────────────


def test_a_key_sets_an_agents_model_within_what_the_model_writes(kitchen, monkeypatch):
    _passes_the_routes_checks(monkeypatch)
    baker = kitchen.agents["baker"]
    done = _done(kitchen, WRITE, MODEL, {"agent_id": baker, "provider": "openai", "model_id": GPT,
                                         "temperature": 0.4, "max_tokens": 2000})
    assert (done["model_config"]["model_id"], done["model_config"]["provider"]) == (GPT, "openrouter")
    assert count(kitchen.new_session, MODEL_IS, a=baker, m=GPT) == 1

    over = _refused(kitchen, WRITE, MODEL, {"agent_id": baker, "provider": "openai", "model_id": "other/model",
                                            "max_tokens": 5000})
    assert over == said.OVER_THE_LIMIT.format(asked=5000, model="other/model", most=4096)
    assert count(kitchen.new_session, MODEL_IS, a=baker, m="other/model") == 0


def test_a_keys_model_change_keeps_every_stored_key_it_does_not_send(kitchen, monkeypatch):
    from sqlalchemy import text

    _passes_the_routes_checks(monkeypatch)
    baker = kitchen.agents["baker"]
    s = kitchen.new_session()
    s.execute(text("UPDATE agents SET model_config = CAST(:m AS json) WHERE id = :a"),
              {"a": baker, "m": '{"provider": "openrouter", "model_id": "openai/gpt-4o-mini", "temperature": 0.3, '
                                '"source": "platform_default", "top_k": 5}'})
    s.commit()
    s.close()
    done = _done(kitchen, WRITE, MODEL, {"agent_id": baker, "provider": "openai", "model_id": GPT})
    kept = done["model_config"]
    assert (kept["model_id"], kept["temperature"], kept["source"], kept["top_k"]) == (GPT, 0.3, "platform_default", 5)
    assert count(kitchen.new_session, KEPT, a=baker, s="platform_default") == 1


def test_the_routes_own_refusal_is_the_answer(kitchen, monkeypatch):
    from fastapi import HTTPException

    import api.agent_model_config as checks

    def refused(*_args):
        raise HTTPException(status_code=422, detail="Pick a model this workspace can call.")

    _passes_the_routes_checks(monkeypatch)
    monkeypatch.setattr(checks, "checked_model_config", refused)
    params = {"agent_id": kitchen.agents["baker"], "provider": "openai", "model_id": GPT}
    assert _refused(kitchen, WRITE, MODEL, params) == "Pick a model this workspace can call."


def test_a_key_never_sets_the_model_of_a_session_agent_or_auto(kitchen, monkeypatch):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from modules.tools.discovery.agent_key_writes import SESSION_REFUSAL

    _passes_the_routes_checks(monkeypatch)
    params = {"provider": "openai", "model_id": GPT}
    assert _refused(kitchen, WRITE, MODEL, {"agent_id": kitchen.agents["writer"], **params}) == SESSION_REFUSAL
    # the executor's agent gate answers first, its sentence after the action's name and reason
    assert PROTECTED_REFUSAL in _refused(kitchen, WRITE, MODEL, {"agent_id": kitchen.agents["auto"], **params})
    for who in ("writer", "auto"):
        assert count(kitchen.new_session, MODEL_IS, a=kitchen.agents[who], m=GPT) == 0, who


def test_the_model_bounds_hold_on_every_turn(kitchen):
    baker = kitchen.agents["baker"]
    for params, sentence in (
        ({"provider": "openai", "model_id": GPT, "temperature": 3},
         bounds.NUMBER_BOUND.format(field="temperature", low=0.0, high=2.0)),
        ({"provider": "openai", "model_id": GPT, "max_tokens": 0}, bounds.MAX_TOKENS_BOUND),
        ({"provider": "", "model_id": GPT}, bounds.TEXT_BOUND.format(field="provider", most=50)),
    ):
        answer = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_model_config,
                                 {"agent_id": baker, **params})
        assert answer == {"success": False, "error": sentence}


# ── platform_set_agent_plugins ──────────────────────────────────────────────


def test_a_plugin_set_that_adds_none_runs_on_the_call(kitchen):
    baker, held = kitchen.agents["baker"], kitchen.plugins["held"]
    done = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": [held]})
    assert done["plugin_ids"] == [held] and grants(kitchen.new_session, kitchen.ws) == 0
    emptied = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": []})
    assert emptied["plugin_ids"] == [] and count(kitchen.new_session, HELD, a=baker) == 0


def test_a_key_keeping_a_plugin_withdrawn_since_is_not_refused_and_waits_for_a_person(kitchen):
    from sqlalchemy import text

    from modules.tools.discovery.agent_config_key_writes import KEPT_OFF

    baker, also, held, tag = kitchen.agents["baker"], kitchen.plugins["also"], kitchen.plugins["held"], kitchen.tag
    s = kitchen.new_session()
    hold_plugin(s, baker, also, priority=1)
    s.execute(text("UPDATE marketplace_plugins SET is_active = false WHERE id = CAST(:p AS uuid)"), {"p": held})
    s.commit()
    s.close()
    answer = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": [also, held]})
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", PLUGINS)
    (reason,) = grant_reasons(kitchen.new_session, kitchen.ws)
    assert f"'Kitchen held {tag}' (Marketplace plugin prd299w3b-{tag}-held, {KEPT_OFF})" in reason
    assert count(kitchen.new_session, HELD, a=baker) == 2  # nothing changes while it waits


def test_a_key_reorders_plugins_that_are_still_on_and_drops_a_withdrawn_one_on_the_call(kitchen):
    from sqlalchemy import text

    baker, also, held = kitchen.agents["baker"], kitchen.plugins["also"], kitchen.plugins["held"]
    s = kitchen.new_session()
    hold_plugin(s, baker, also, priority=1)
    s.commit()
    s.close()
    done = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": [also, held]})
    assert done["plugin_ids"] == [also, held] and grants(kitchen.new_session, kitchen.ws) == 0
    s = kitchen.new_session()
    s.execute(text("UPDATE marketplace_plugins SET is_active = false WHERE id = CAST(:p AS uuid)"), {"p": held})
    s.commit()
    s.close()
    dropped = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": [also]})
    assert dropped["plugin_ids"] == [also] and grants(kitchen.new_session, kitchen.ws) == 0
    assert count(kitchen.new_session, HELD, a=baker) == 1


def test_a_plugin_set_that_adds_one_waits_and_its_card_names_what_changes(kitchen):
    baker, tag = kitchen.agents["baker"], kitchen.tag
    answer = _done(kitchen, WRITE, PLUGINS, {"agent_id": baker, "plugin_ids": [kitchen.plugins["also"]]})
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", PLUGINS)
    (reason,) = grant_reasons(kitchen.new_session, kitchen.ws)
    assert f"(agent #{baker})" in reason
    assert f"'Kitchen also {tag}' (Marketplace plugin prd299w3b-{tag}-also, added)" in reason
    assert f"'Kitchen held {tag}' (Marketplace plugin prd299w3b-{tag}-held, taken away)" in reason
    assert "switches on no skill" in reason
    assert count(kitchen.new_session, HOLDS, a=baker, p=kitchen.plugins["held"]) == 1
    assert count(kitchen.new_session, HOLDS, a=baker, p=kitchen.plugins["also"]) == 0


def test_a_plugin_not_switched_on_or_auto_is_refused_before_anybody_is_asked(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON

    baker, auto = kitchen.agents["baker"], kitchen.agents["auto"]
    off = {"agent_id": baker, "plugin_ids": [kitchen.plugins["held"], kitchen.plugins["off"]]}
    assert _refused(kitchen, WRITE, PLUGINS, off) == PLUGIN_NOT_ON
    assert _refused(kitchen, WRITE, PLUGINS, {"agent_id": auto, "plugin_ids": []}) == PROTECTED_REFUSAL
    twice = {"agent_id": baker, "plugin_ids": [kitchen.plugins["held"]] * 2}
    assert _refused(kitchen, WRITE, PLUGINS, twice) == bounds.PLUGIN_TWICE.format(said=kitchen.plugins["held"])
    assert count(kitchen.new_session, HELD, a=baker) == 1


def test_the_granted_plugin_set_gives_the_agent_the_new_list(kitchen):
    baker, also, held = kitchen.agents["baker"], kitchen.plugins["also"], kitchen.plugins["held"]
    done = on_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_plugins,
                          {"agent_id": baker, "plugin_ids": [also, held]}, WRITE)
    assert done["success"] is True and done["plugin_ids"] == [also, held]
    assert count(kitchen.new_session, HOLDS, a=baker, p=also) == count(kitchen.new_session, HOLDS, a=baker, p=held) == 1


def test_off_a_keys_turn_a_plugin_not_switched_on_is_refused_by_the_routes_check(kitchen):
    baker, off = kitchen.agents["baker"], kitchen.plugins["off"]
    answer = off_a_keys_turn(kitchen.new_session, kitchen.ws, said.set_agent_plugins,
                             {"agent_id": baker, "plugin_ids": [off]})
    assert answer == {"success": False, "error": said.PLUGINS_NOT_ON.format(ids=off)}
    assert count(kitchen.new_session, HELD, a=baker) == 1


# ── platform_get_agent include ──────────────────────────────────────────────


def test_get_agent_includes_its_persona_and_plugins_when_asked(kitchen):
    baker, tag = kitchen.agents["baker"], kitchen.tag
    agent = _done(kitchen, READ, "platform_get_agent", {"agent_id": baker, "include": ["persona", "plugins"]})["agent"]
    assert agent["persona"]["persona_name"] == f"House Voice {tag}"
    assert agent["persona"]["system_prompt"] == "Speak as House Voice."
    assert [row["slug"] for row in agent["assigned_plugins"]] == [f"prd299w3b-{tag}-held"]

    plain = _done(kitchen, READ, "platform_get_agent", {"agent_id": baker})["agent"]
    assert "persona" not in plain and "assigned_plugins" not in plain


def test_another_workspaces_persona_is_not_read_into_the_agent(kitchen):
    baker = kitchen.agents["baker"]
    s = kitchen.new_session()
    give_persona(s, baker, kitchen.personas["theirs"])
    s.commit()
    s.close()
    agent = _done(kitchen, READ, "platform_get_agent", {"agent_id": baker, "include": ["persona"]})["agent"]
    assert agent["persona"]["persona_id"] == kitchen.personas["theirs"]
    assert agent["persona"]["persona_name"] is None and agent["persona"]["system_prompt"] is None


def test_include_takes_only_its_two_choices_and_adds_nothing_on_a_visitors_view(kitchen):
    from core.security.surface import WIDGET, turn_surface
    from modules.tools.discovery.agent_detail_view import BAD_INCLUDE, with_include

    baker = kitchen.agents["baker"]

    async def found(_db, _ws, _params):
        return {"success": True, "agent": {"id": baker, "name": "Baker"}}

    s = kitchen.new_session()
    try:
        refused = asyncio.run(with_include(found)(s, kitchen.ws, {"include": ["skills"]}))
        assert refused == {"success": False, "error": BAD_INCLUDE}
        with turn_surface(WIDGET, ("chat", "agents:read")):
            seen = asyncio.run(with_include(found)(s, kitchen.ws, {"include": ["persona"]}))
        assert seen["agent"] == {"id": baker, "name": "Baker"}
    finally:
        s.close()


@pytest.mark.parametrize(("action", "params"), [
    (SET_PERSONA, {"agent_id": 1}),
    (MODEL, {"agent_id": 1, "provider": "openai", "model_id": GPT}),
    (PLUGINS, {"agent_id": 1, "plugin_ids": []}),
])
def test_a_key_without_agents_write_is_refused_in_the_gates_words(kitchen, action, params):
    for reply in (call_tool(kitchen.client, kitchen.keys[READ], action, params),
                  _run(kitchen, READ, action, params)):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert grants(kitchen.new_session, kitchen.ws) == 0

