"""PRD-300 — a turn sent from the Dashboards page answers on the workspace's model for dashboards.

* The request side (``api.chat_dashboards_model``, ``api.chat_dispatch.on_the_dashboards_model``): the turn names the
  model when Auto answers it, its sanitised page context says the Dashboards page, the person driving it is an owner
  or admin, and one is stored. A member, ordinary chat, an agent chosen by the person and nothing stored all leave
  the turn on Auto's model. A setting that cannot be read is logged and leaves it there too.
* The route hands the lane's model to the streaming service (``_turn_chunks``).
* The turn side (``consumers.chatbot.spoken_model.TurnAgents``): through ``runtime_on``, held to Auto's seat, keeping
  Auto's thinking level; a spoken turn keeps the spoken model, a lean request's model keeps its precedence, and a
  model the policy blocks leaves the turn on Auto's with one info line. The factory's agent is never changed.

DB-free: no database, model or socket.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import core.auth.workspace_permission as permission_mod
from api import chat_dashboards_model as turn_model
from api.chat_dispatch import TurnLane, on_the_dashboards_model
from config import config
from consumers.chatbot import spoken_model as sm
from consumers.chatbot.lean_request import TurnModel
from core.auth.dependencies import RequestContext, UserContext
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.key_resolver import ResolvedKey
from core.llm.manager import LLMManager
from modules.agents.factory.agent_factory import AgentFactory, AgentLifecycle, AgentMetadata, AgentRuntime
from services.module_host.visible import SERVER_KEY_LANE
from services.page_context import sanitize_page_context
from tests.test_p2w2_workspace_permission_gate import _ctx as gate_ctx

WS = uuid.uuid4()
AUTO = 337
OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
ANTHROPIC = "anthropic"
LEVEL = "high"
DASHBOARDS = TurnModel(provider=ANTHROPIC, model=SONNET)
STORED = {"orchestrator": {"dashboards_model": {"provider": ANTHROPIC, "model_id": SONNET}}}
ON_DASHBOARDS = sanitize_page_context({"page": "dashboards", "route": "/dashboards"})
ON_A_DASHBOARD = sanitize_page_context({"route": "/dashboards/d-1", "selected": {"type": "dashboard", "id": "d-1"}})
IN_CHAT = sanitize_page_context({"page": "chat", "route": "/chat"})
LOGGER = "consumers.chatbot.spoken_model"


# --------------------------------------------------------------------------- the request side


class _DB:
    """Answers ``db.query(Workspace).get(id)``; a membership read (``execute``) fails the test."""

    def __init__(self, settings):
        self.workspace = NS(id=WS, settings=settings)

    def query(self, _model):
        return NS(get=lambda ident: self.workspace if ident == WS else None)

    def execute(self, *args, **kwargs):
        raise AssertionError("this lane must not read a membership")


def _ctx():
    return RequestContext(workspace_id=WS, user=UserContext(id="person-1", clerk_user_id="clerk_person",
                                                            system_role="user"), auth_type="clerk")


@pytest.fixture
def role(monkeypatch):
    """The driving person's workspace role, owner unless a test says otherwise; dashboards switched on."""
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    held = NS(role="owner")
    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda _db, _ctx: held.role)
    return held


def _named(page_context, settings=STORED, agent_id=None):
    return turn_model.dashboards_turn_model(_DB(settings), _ctx(), NS(agentId=agent_id), page_context)


@pytest.mark.parametrize("held", ["owner", "admin"])
@pytest.mark.parametrize("context", [ON_DASHBOARDS, ON_A_DASHBOARD], ids=["the page", "an open dashboard"])
def test_an_owner_or_admin_on_the_dashboards_page_names_the_model(role, held, context):
    role.role = held

    assert _named(context) == DASHBOARDS


@pytest.mark.parametrize("held", ["editor", "viewer", None])
def test_a_member_stays_on_autos_model(role, held):
    role.role = held

    assert _named(ON_DASHBOARDS) is None


@pytest.mark.parametrize("context", [IN_CHAT, {}], ids=["ordinary chat", "no page"])
def test_ordinary_chat_stays_on_autos_model(role, context):
    assert _named(context) is None


def test_nothing_stored_stays_on_autos_model(role):
    assert _named(ON_DASHBOARDS, settings={"orchestrator": {}}) is None


def test_an_agent_the_person_chose_keeps_its_own_model(role):
    assert _named(ON_DASHBOARDS, agent_id=12) is None


def test_with_dashboards_switched_off_there_is_no_dashboards_page_to_send_from(role, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)

    assert _named(ON_DASHBOARDS) is None


# Who may move a turn, by the real gate (``workspace_permission_granted``), with the contexts its own tests build
# (tests/test_p2w2_workspace_permission_gate.py): a key is never a person who may change dashboards.
_SERVICE = NS(id="sdk:1", email=None, role="service", system_role="service", clerk_user_id=None)
_NOBODY = NS(id=None, email=None, role="user", system_role="user", clerk_user_id=None)
KEYS = {
    "server key (sdk_key)": gate_ctx(auth_type=SERVER_KEY_LANE, user=_SERVICE, workspace_id=WS),
    "api_key": gate_ctx(auth_type="api_key", clerk_user_id=None, workspace_id=WS),
    "api_key, admin system role": gate_ctx(auth_type="api_key", system_role="admin", clerk_user_id=None, workspace_id=WS),
}
MAY_CHANGE = {
    "super admin": gate_ctx(system_role="super_admin", clerk_user_id="clerk_su", workspace_id=WS),
    "local edition's anonymous owner": gate_ctx(auth_type="anonymous", user=_NOBODY, workspace_id=WS),
}


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


def _named_for(ctx):
    return turn_model.dashboards_turn_model(_DB(STORED), ctx, NS(agentId=None), ON_DASHBOARDS)


@pytest.mark.parametrize("ctx", list(KEYS.values()), ids=list(KEYS))
def test_a_key_stays_on_autos_model(switched_on, ctx):
    assert _named_for(ctx) is None


@pytest.mark.parametrize("ctx", list(MAY_CHANGE.values()), ids=list(MAY_CHANGE))
def test_a_super_admin_and_the_local_editions_anonymous_owner_get_the_model(switched_on, ctx):
    assert _named_for(ctx) == DASHBOARDS


def test_the_page_key_is_the_manifests():
    from core.page_manifest import get_page

    assert get_page(turn_model.DASHBOARDS_PAGE) is not None


def test_the_lane_carries_the_model_and_is_a_new_one(role):
    lane = TurnLane(agent_id=AUTO)

    moved = on_the_dashboards_model(_DB(STORED), _ctx(), NS(agentId=None), ON_DASHBOARDS, lane)

    assert moved.dashboards_model == DASHBOARDS and moved.agent_id == AUTO
    assert lane.dashboards_model is None
    assert on_the_dashboards_model(_DB(STORED), _ctx(), NS(agentId=None), IN_CHAT, lane) is lane


def test_a_setting_that_cannot_be_read_leaves_the_lane_and_is_logged(role, monkeypatch, caplog):
    def _down(*args, **kwargs):
        raise RuntimeError("database unreachable")

    monkeypatch.setattr(turn_model, "dashboards_turn_model", _down)
    lane = TurnLane(agent_id=AUTO)

    assert on_the_dashboards_model(_DB(STORED), _ctx(), NS(agentId=None), ON_DASHBOARDS, lane) is lane
    assert any(r.levelno == logging.ERROR and r.exc_info for r in caplog.records)


def test_the_route_hands_the_lanes_model_to_the_service(monkeypatch):
    from api import chat as route
    from api.chat_models import ChatMessageRequest, MessagePart

    sent = []

    class _Service:
        async def stream_response_with_agent(self, **kwargs):
            sent.append(kwargs)
            yield "0:\"hi\"\n"

    async def _no_apps(*args, **kwargs):
        return False

    async def _through(reply, *args):
        async for chunk in reply:
            yield chunk

    monkeypatch.setattr(route, "apps_skipped", _no_apps)
    monkeypatch.setattr(route, "answered_by", _through)
    turn = route._Turn(workspace_id=WS, chat_id="chat-1", user_id=7,
                       message=ChatMessageRequest(parts=[MessagePart(type="text", text="Make it weekly")]),
                       message_id=1, lane=TurnLane(agent_id=AUTO, dashboards_model=DASHBOARDS),
                       message_text="Make it weekly", mission_mode=False, plan_mode=False, is_super_admin=False,
                       page_context=ON_DASHBOARDS, spoken_mode=False)

    async def run():
        return [chunk async for chunk in route._turn_chunks(_Service(), None, turn, [])]

    asyncio.run(run())

    assert sent[0]["dashboards_model"] == DASHBOARDS


# --------------------------------------------------------------------------- the turn side


@pytest.fixture(autouse=True)
def _spoken_model_on(monkeypatch):
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", HAIKU)
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", ANTHROPIC)


def _runtime():
    """Auto on claude-opus-5-5 at a thinking level, as the factory activates it."""
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.ANTHROPIC, model=OPUS, max_tokens=8000,
                                          api_key="agent-key", temperature=0.7, reasoning_effort=LEVEL),
                         workspace_id=WS, agent_id=AUTO, is_byok=False)
    return AgentRuntime(agent_id=AUTO, metadata=AgentMetadata(name="Auto", agent_type="orchestrator", persona="Auto"),
                        llm_manager=manager, lifecycle_state=AgentLifecycle.ACTIVE, created_at=datetime.now(),
                        tools=[], is_byok=False, resolved_provider=ANTHROPIC)


def _factory(monkeypatch, *, allowed=True):
    """An AgentFactory with the platform's key, a ceiling, the policy given, and the levels asked for recorded."""
    factory = AgentFactory(db_session=MagicMock())
    asked = NS(policy=[], levels=[])
    key = ResolvedKey(api_key="platform-key", source="env", is_byok=False, provider=ANTHROPIC)

    async def _resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return key

    def _policy(db, workspace_id, model_id, *, orchestrator_seat, provider=None):
        asked.policy.append((model_id, orchestrator_seat))
        return (True, "allowed") if allowed else (False, f"model '{model_id}' is quarantined in this workspace")

    async def _level(llm_config, level):
        asked.levels.append((llm_config.model, level))
        return llm_config

    monkeypatch.setattr(factory, "_platform_unfunded", lambda ws: None)
    monkeypatch.setattr(factory, "_resolve_api_key", _resolve)
    monkeypatch.setattr(factory, "_model_ceiling", lambda model_id, *_route: 64_000)
    monkeypatch.setattr("core.llm.model_policy.check_model_for_agent", _policy)
    monkeypatch.setattr("core.llm.reasoning_request.with_thinking_level_async", _level)
    return factory, asked


def _turn(monkeypatch, factory, runtime, *, dashboards, spoken=False, lean=None):
    """One turn through the wrapper; the stand-in turn activates the agent and yields the model it answers on."""
    async def _activate(agent_id, **kwargs):
        return runtime

    monkeypatch.setattr(factory, "activate_agent", _activate)

    async def turn(chat, chat_id, messages, agent_id, user_id, **kwargs):
        answering = await chat.agent_factory.activate_agent(agent_id, workspace_id=WS)
        yield sm.model_of(answering)

    chat = NS(agent_factory=factory, _dashboards_model=dashboards,
              _lean_actions=("granted",) if lean else None, _lean_request=NS(model=lean))

    async def run():
        wrapped = sm.answers_on_the_turns_model(turn)
        return [chunk async for chunk in wrapped(chat, "chat-1", [], AUTO, 7, spoken_mode=spoken)]

    return asyncio.run(run()), chat


def test_a_dashboards_turn_answers_on_the_model_for_dashboards_in_autos_seat_at_autos_level(monkeypatch):
    factory, asked = _factory(monkeypatch)
    runtime = _runtime()

    models, chat = _turn(monkeypatch, factory, runtime, dashboards=DASHBOARDS)

    assert models == [SONNET]
    assert asked.policy == [(SONNET, True)]                               # held to Auto's seat
    assert asked.levels == [(SONNET, LEVEL)]                              # Auto's thinking level kept
    assert sm.model_of(runtime) == OPUS and chat.agent_factory is factory  # nothing on the factory changes


def test_nothing_stored_keeps_autos_model(monkeypatch):
    factory, asked = _factory(monkeypatch)

    models, _ = _turn(monkeypatch, factory, _runtime(), dashboards=None)

    assert models == [OPUS] and asked.policy == []


def test_a_spoken_turn_keeps_the_spoken_model(monkeypatch):
    factory, asked = _factory(monkeypatch)

    models, _ = _turn(monkeypatch, factory, _runtime(), dashboards=DASHBOARDS, spoken=True)

    assert models == [HAIKU] and asked.policy == [(HAIKU, True)]


def test_a_lean_requests_model_keeps_its_precedence(monkeypatch):
    factory, asked = _factory(monkeypatch)
    requested = TurnModel(provider=ANTHROPIC, model=HAIKU)

    models, _ = _turn(monkeypatch, factory, _runtime(), dashboards=DASHBOARDS, lean=requested)

    assert models == [HAIKU] and asked.policy == [(HAIKU, False)]


def test_a_model_the_policy_blocks_leaves_the_turn_on_autos_and_says_so_once(monkeypatch, caplog):
    factory, _ = _factory(monkeypatch, allowed=False)
    caplog.set_level(logging.INFO, logger=LOGGER)

    models, _ = _turn(monkeypatch, factory, _runtime(), dashboards=DASHBOARDS)

    assert models == [OPUS]
    said = [r for r in caplog.records if r.name == LOGGER and r.getMessage().startswith("[dashboards]")]
    assert len(said) == 1 and said[0].levelno == logging.INFO
    assert SONNET in said[0].getMessage() and OPUS in said[0].getMessage()


def test_every_dashboards_turn_logs_the_model_it_answers_on(monkeypatch, caplog):
    factory, _ = _factory(monkeypatch)
    caplog.set_level(logging.INFO, logger=LOGGER)

    _turn(monkeypatch, factory, _runtime(), dashboards=DASHBOARDS)

    assert f"[chat] turn model={SONNET} spoken=false" in [r.getMessage() for r in caplog.records if r.name == LOGGER]
