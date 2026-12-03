"""PRD-287 US-501 (4): ``platform_list_agents`` and ``platform_get_agent`` say when an agent's model stops it.

- An agent that cannot run carries ``model_cannot_run``: the code and the sentence of the Agents page's
  judgement (``services.agents_cannot_run``), the fix in words, and the key card's provider where a key the
  person could add would open it. ``can_run`` is False and ``why`` is that sentence; a credit or host
  reason still comes first.
- The fix names the model it moves the agent to (``services.agent_model_fix``); outside the owner's limit
  no key card is offered.
- An agent the fallback serves can run, and names the provider serving it (``served_by``) and R6's words.
- One judgement for the whole answer: the same statements for one agent as for four.
- A session agent gets nothing; a public widget turn gets nothing; where the install keeps keys to itself
  no key card is offered.
- Both tools are wrapped.

In-memory SQLite over the real tables and the real callable rule (``helpers_prd287_w4_moves``); the
handler under the wrapper is a stand-in that lists the agents by id, as the tools do.
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core.cli_runtime import CONFIG_RUNTIME_KEY, RUNTIME_CLI
from core.llm.no_key import no_key_sentence
from modules.tools.discovery import handlers_agents
from modules.tools.discovery.agent_model_state import OUTSIDE_LIMIT_FIX, says_if_its_model_runs
from services import agent_availability, model_limit
from services.agent_availability import CREDIT_OUT, MODEL_CANNOT_RUN
from tests.helpers_prd287_w3_read import add_row, install_key, own_key, statements
from tests.helpers_prd287_w4_limit import switch_on
from tests.helpers_prd287_w4_moves import ANTHROPIC, GPT, OPENAI, OPENROUTER, OTHER, SUGGESTED, add_agent, moves_world

SESSION = {CONFIG_RUNTIME_KEY: RUNTIME_CLI}


@pytest.fixture
def world(monkeypatch):
    built = moves_world(monkeypatch)
    yield built
    built.db.close()


def _listed(world, *agents):
    async def listing(_db, _workspace, _params):
        return {"success": True, "agents": [{"id": agent.id, "name": agent.name} for agent in agents]}

    answer = asyncio.run(says_if_its_model_runs(listing)(world.db, world.workspace, {}))
    return {agent["name"]: agent for agent in answer["agents"]}


def _got(world, agent):
    async def getting(_db, _workspace, _params):
        return {"success": True, "agent": {"id": agent.id, "name": agent.name}}

    return asyncio.run(says_if_its_model_runs(getting)(world.db, world.workspace, {}))["agent"]


def test_an_agent_with_no_key_says_why_and_offers_the_key_card(world):
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    stopped = _got(world, writer)[MODEL_CANNOT_RUN]

    assert (stopped["code"], stopped["reason"], stopped["key_card"]) == ("not_callable", no_key_sentence(OPENAI, GPT),
                                                                         OPENAI)
    assert f"platform_show_key_card with provider 'openai' and agent_id {writer.id}" in stopped["fix"]


def test_the_fix_names_the_model_it_moves_the_agent_to(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    fix = _listed(world, writer)["Writer"][MODEL_CANNOT_RUN]["fix"]

    assert fix.startswith(f"Offer to move it to {SUGGESTED} on Anthropic (model id '{SUGGESTED}'). ")
    assert "only after the person says yes" in fix and "Move it to" not in fix


def test_outside_the_owners_limit_the_fix_is_the_list_and_no_key_card(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    add_row(world.db, world.workspace, world.other)  # the list: OTHER only
    switch_on(world.db, world.workspace)
    wide = add_agent(world.db, world.workspace, "Wide", ANTHROPIC, SUGGESTED)

    stopped = _got(world, wide)[MODEL_CANNOT_RUN]

    assert (stopped["code"], stopped["reason"]) == ("outside_limit",
                                                    model_limit.outside_limit_sentence(ANTHROPIC, SUGGESTED))
    assert (stopped["fix"], stopped["key_card"]) == (OUTSIDE_LIMIT_FIX, None)


def test_an_agent_the_fallback_serves_names_the_provider_serving_it(world, monkeypatch):
    install_key(monkeypatch, OPENROUTER)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    got = _got(world, writer)

    assert MODEL_CANNOT_RUN not in got
    assert (got["served_by"], got["running_through"]) == (OPENROUTER, "running through OpenRouter (no OpenAI key)")


def test_an_agent_that_runs_and_a_session_agent_get_nothing(world):
    own_key(world.db, world.workspace, ANTHROPIC)
    fine = add_agent(world.db, world.workspace, "Fine", ANTHROPIC, OTHER)
    session = add_agent(world.db, world.workspace, "Session", OPENAI, GPT, configuration=SESSION)

    listed = _listed(world, fine, session)

    assert listed["Fine"] == {"id": fine.id, "name": "Fine"}
    assert listed["Session"] == {"id": session.id, "name": "Session"}


def test_where_the_install_keeps_keys_no_key_card_is_offered(world, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    stopped = _got(world, writer)[MODEL_CANNOT_RUN]

    assert stopped["key_card"] is None and "platform_show_key_card" not in stopped["fix"]


def test_a_widget_turn_gets_nothing(world):
    from core.security.surface import WIDGET, turn_surface

    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    with turn_surface(WIDGET, ("chat", "agents:read")):
        assert _got(world, writer) == {"id": writer.id, "name": "Writer"}


def test_one_judgement_for_the_whole_answer(world):
    first = add_agent(world.db, world.workspace, "A1", OPENAI, GPT)
    seen = statements(world.sessions)
    _listed(world, first)
    one = len(seen)
    more = [add_agent(world.db, world.workspace, name, OPENAI, GPT) for name in ("A2", "A3", "A4")]
    del seen[:]

    listed = _listed(world, first, *more)

    assert len(listed) == 4 and all(MODEL_CANNOT_RUN in agent for agent in listed.values())
    assert len(seen) == one


def test_can_run_reads_the_models_reason_after_credit_and_host(monkeypatch):
    monkeypatch.setattr("services.agent_last_run.read_last_runs", lambda _db, _ws, _ids: {})
    stopped = {"code": "not_callable", "reason": "No API key for OpenAI gpt-x.", "fix": "…", "key_card": OPENAI}
    agents = [{"id": 1, MODEL_CANNOT_RUN: stopped}, {"id": 2, MODEL_CANNOT_RUN: stopped}, {"id": 3}]
    monkeypatch.setattr(agent_availability, "_reasons", lambda _db, _ws, _agents: {2: CREDIT_OUT})

    told = {agent["id"]: agent for agent in agent_availability._can_run(None, None, agents)}

    assert (told[1]["can_run"], told[1]["why"]) == (False, stopped["reason"])
    assert (told[2]["can_run"], told[2]["why"]) == (False, CREDIT_OUT)
    assert told[3]["can_run"] is True and "why" not in told[3]


@pytest.mark.parametrize("tool", [handlers_agents.list_agents, handlers_agents.get_agent])
def test_both_tools_are_wrapped(tool):
    wrapper_code = says_if_its_model_runs(lambda *_args: None).__code__
    inner = tool.__wrapped__  # the handler says_who_can_run wraps
    assert inner.__code__ is wrapper_code


def test_a_judgement_that_could_not_be_made_is_said_for_a_list_and_for_one_agent(world, monkeypatch, caplog):
    from modules.tools.discovery import agent_model_state
    from modules.tools.discovery.agent_model_state import MODEL_STATE_UNREAD, MODEL_STATE_UNREAD_NOTE

    def unreadable(_db, _workspace):
        raise RuntimeError("the read failed")

    monkeypatch.setattr(agent_model_state, "read_model_states", unreadable)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    async def listing(_db, _workspace, _params):
        return {"success": True, "agents": [{"id": writer.id, "name": "Writer"}]}

    async def getting(_db, _workspace, _params):
        return {"success": True, "agent": {"id": writer.id, "name": "Writer"}}

    for handler in (listing, getting):
        answer = asyncio.run(says_if_its_model_runs(handler)(world.db, world.workspace, {}))
        assert answer[MODEL_STATE_UNREAD] is True and answer["model_state_unread_note"] == MODEL_STATE_UNREAD_NOTE
        assert MODEL_CANNOT_RUN not in (answer.get("agents") or [answer["agent"]])[0]
    assert "could not judge which agents' models run" in caplog.text


def test_a_judgement_that_was_made_carries_no_unread_flag(world):
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)

    async def getting(_db, _workspace, _params):
        return {"success": True, "agent": {"id": writer.id, "name": "Writer"}}

    assert "model_state_unread" not in asyncio.run(says_if_its_model_runs(getting)(world.db, world.workspace, {}))


def test_the_model_state_read_runs_off_the_event_loop(world, monkeypatch):
    from modules.tools.discovery import agent_model_state

    ran = []

    async def threaded(function, *args, **kwargs):
        ran.append(function.__name__)
        return function(*args, **kwargs)

    monkeypatch.setattr(agent_model_state, "run_in_threadpool", threaded)
    writer = add_agent(world.db, world.workspace, "Writer", OPENAI, GPT)
    _got(world, writer)
    assert ran == ["read_model_states"]
