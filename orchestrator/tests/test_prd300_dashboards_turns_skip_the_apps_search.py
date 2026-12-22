"""PRD-300 (14 Dec 2026): a typed turn from the Dashboards page skips the connected-apps search and the classifier.

On a self-hosted install a dashboard turn spent about 32 s before its first model call: the connected-apps search hit
its 20 s lookup bound, broadened to every app and resolved no tool, and the classifier's model call took about 7 s.
A dashboard turn needs neither: Auto answers it with its platform tools and finds sources with
``platform_list_dashboard_sources``, from the action cache.

* The rule (``api.chat_dashboards_model.dashboards_page_turn``): dashboards on, no ``agentId``, not spoken, and the
  sanitised page context says the Dashboards page, by its key or by an open dashboard's route. Ordinary chat, a
  chosen agent, dashboards off and a spoken turn are not such turns.
* The lane (``api.chat_dispatch.auto_lane``): such a turn runs only the classifier's tiers that cost no model call
  (``SpokenAutoBrain``, with no switch), its lane says so and skips the apps search (``TurnLane.skip_composio``),
  with one info line. A tier that matches still decides (a named teammate's ticket).
* Through the real route (``_turn_lane``, ``_turn_chunks``, ``apps_skipped``): such a turn reaches the streaming
  service with ``skip_composio=True``; ordinary chat, a chosen agent, dashboards off and a spoken turn reach it as
  before.

DB-free: no database, model, decision engine, cache server or socket.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest

from api import chat, chat_dashboards_model, chat_dispatch
from api.chat_models import ChatRequest
from config import config
from consumers.chatbot import auto as auto_mod
from consumers.chatbot.auto import Action, AutoBrain, Complexity, ComplexityAssessment
from consumers.chatbot.spoken_lane import SpokenAutoBrain
from consumers.chatbot.streaming import StreamingHandler
from core.llm.decisions import MODE_OFF

WS = "6a0f3c1e-2b4d-4e8f-9a1b-d30000000001"
CHAT_ID = "6a0f3c1e-2b4d-4e8f-9a1b-d3000000c4a7"
USER_PK = 7
AUTO = 11
BOB = 22
CHOSEN = 23
ROSTER = [NS(id=AUTO, name="Auto", status="active", is_system_agent=True), NS(id=BOB, name="Bob", status="active")]
ASKED = "What's a good subject line for a welcome email?"  # no tier below the model reads it
NAMED_HAND_OFF = "ask Bob to draft the newsletter"
ON_THE_PAGE = {"page": "dashboards", "route": "/dashboards"}
ON_A_DASHBOARD = {"route": "/dashboards/d-1", "selected": {"type": "dashboard", "id": "d-1"}}
IN_CHAT = {"page": "chat", "route": "/chat"}
DISPATCH_LOGGER = "api.chat_dispatch"
SKIPPED_LINE = ("[Auto] turn from the Dashboards page: no classifier model call and no connected-apps search "
                "(Auto finds sources with platform_list_dashboard_sources)")


@pytest.fixture(autouse=True)
def model(monkeypatch):
    """The LLM manager's factory: every call is kept in ``model.asked``, and none succeeds."""
    import core.llm as llm

    state = NS(asked=[])

    def _create(*args, **kwargs):
        state.asked.append(kwargs.get("service_name"))
        raise AssertionError("the classifier's model was asked")

    monkeypatch.setattr(llm, "create_llm_manager", _create)
    return state


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    """The decision engine, off; nothing it is asked answers."""
    async def _decide(**kwargs):
        return None

    monkeypatch.setattr(auto_mod, "get_decision_engine", lambda: NS(
        dials=lambda: NS(classifier_mode=MODE_OFF, min_confidence=0.8), decide=_decide,
        record_shadow=lambda row: None))


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    """Dashboards on; both spoken switches off, so nothing here is the spoken rule's doing."""
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "SPOKEN_MODE_SKIP_CLASSIFIER", False)
    monkeypatch.setattr(config, "SPOKEN_MODE_SKIP_COMPOSIO", False)


class _NoDatabase:
    """What a brain reads from the database and Redis, given by the test instead."""

    def __init__(self, db, workspace_id):
        self._db, self._workspace_id, self._redis = db, workspace_id, None

    def _active_agents(self):
        return list(ROSTER)

    def _onboarding_active(self):
        return False


class _Spoken(_NoDatabase, SpokenAutoBrain):
    """The real brain of the tiers that cost no model call."""


class _Typed(_NoDatabase, AutoBrain):
    """The real AutoBrain with Tier 3's model call answered: a verdict that keeps the apps."""

    asked: list = []

    async def _llm_classify(self, message, conversation_length):
        type(self).asked.append(message)
        return ComplexityAssessment(complexity=Complexity.MOLECULE, action=Action.RESPOND, reasoning="tier three",
                                    tool_hints=["email"])


class _NeverBuilt:
    def __init__(self, *args, **kwargs):
        raise AssertionError("this brain must not be built for this turn")


def _brains(monkeypatch, *, page: bool):
    """``auto_lane`` builds the spoken brain for a turn from the page and the full one otherwise, and no other."""
    typed = type("Typed", (_Typed,), {"asked": []})
    monkeypatch.setattr(chat_dispatch, "SpokenAutoBrain", _Spoken if page else _NeverBuilt)
    monkeypatch.setattr(chat_dispatch, "AutoBrain", _NeverBuilt if page else typed)
    return typed


def _request(context=None, **over):
    return NS(**{"agentId": None, "spokenMode": False, "context": context, **over})


# --------------------------------------------------------------------------- the rule


@pytest.mark.parametrize("context", [ON_THE_PAGE, ON_A_DASHBOARD], ids=["the page", "an open dashboard"])
def test_a_typed_turn_auto_answers_from_the_dashboards_page_is_one(context):
    assert chat_dashboards_model.dashboards_page_turn(_request(context)) is True


@pytest.mark.parametrize("request_", [
    _request(IN_CHAT), _request(None), _request({}), _request(ON_THE_PAGE, agentId=CHOSEN),
    _request(ON_THE_PAGE, spokenMode=True), NS(agentId=None),
], ids=["ordinary chat", "no context", "empty context", "a chosen agent", "spoken", "a request with no fields"])
def test_any_other_turn_is_not_one(request_):
    assert chat_dashboards_model.dashboards_page_turn(request_) is False


def test_with_dashboards_switched_off_no_turn_is_one(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)

    assert chat_dashboards_model.dashboards_page_turn(_request(ON_THE_PAGE)) is False


def test_the_page_is_the_manifests_one_constant():
    from core.page_manifest import get_page

    assert get_page(chat_dashboards_model.DASHBOARDS_PAGE) is not None


# --------------------------------------------------------------------------- the lane


def _lane(message=ASKED, *, page: bool):
    return asyncio.run(chat_dispatch.auto_lane(None, WS, auto_agent_id=AUTO, message_text=message,
                                               history_length=1, dashboards_page=page))


def test_a_turn_from_the_page_asks_no_model_and_skips_the_apps_search(monkeypatch, model, caplog):
    _brains(monkeypatch, page=True)

    with caplog.at_level(logging.INFO, logger=DISPATCH_LOGGER):
        lane = _lane(page=True)

    assert (lane.agent_id, lane.assessment, lane.dashboards_page) == (AUTO, None, True)
    assert lane.skip_composio is True and lane.suggest_mission is False
    assert model.asked == []
    said = [r.getMessage() for r in caplog.records if r.name == DISPATCH_LOGGER]
    assert said.count(SKIPPED_LINE) == 1
    assert ASKED not in " ".join(said)


def test_a_tier_that_matches_still_decides_and_the_lane_still_skips_the_apps(monkeypatch, model):
    _brains(monkeypatch, page=True)

    lane = _lane(NAMED_HAND_OFF, page=True)

    assert lane.assessment.action == Action.ASSIGN and lane.assessment.target_agent_id == BOB
    assert lane.skip_composio is True and model.asked == []


def test_ordinary_chat_is_classified_and_keeps_the_verdicts_apps(monkeypatch):
    typed = _brains(monkeypatch, page=False)

    lane = _lane(page=False)

    assert typed.asked == [ASKED] and lane.dashboards_page is False
    assert lane.skip_composio is False


def test_a_lane_built_by_hand_does_not_skip_for_the_page():
    assert chat_dispatch.TurnLane(agent_id=AUTO).skip_composio is False
    assert chat_dispatch.TurnLane(agent_id=AUTO, dashboards_page=True).skip_composio is True


# --------------------------------------------------------------------------- through the route


@pytest.fixture
def route(monkeypatch):
    """``POST /api/chat`` with its collaborators patched (the fixture of
    ``test_spoken_turns_skip_the_classifier.py``), with the real ``_turn_lane`` and ``apps_skipped``; the
    streaming service keeps the kwargs it was asked with. The model for dashboards is never stored here."""
    asked = []
    handler = StreamingHandler()

    class _ChatService:
        def __init__(self, db):
            self.db = db

        def save_message(self, **kwargs):
            return None

    class _StreamingService:
        def __init__(self, db, workspace_id=None):
            self.streaming_handler = handler

        async def stream_response_with_agent(self, **kwargs):
            asked.append(kwargs)
            yield handler.format_aisdk_text("Drafted.")
            yield handler.format_aisdk_finish()

    class _Queue:
        @asynccontextmanager
        async def acquire(self, key):
            yield

    async def _inline(*, chat_id, produce, on_complete=None):
        async for chunk in produce():
            yield chunk

    monkeypatch.setattr(chat, "ChatService", _ChatService)
    monkeypatch.setattr(chat, "StreamingChatService", _StreamingService)
    monkeypatch.setattr(chat, "SessionLocal", lambda: NS(close=lambda: None))
    monkeypatch.setattr(chat, "get_session_queue", lambda: _Queue())
    monkeypatch.setattr(chat, "get_user_id", lambda db, ctx=None: USER_PK)
    monkeypatch.setattr(chat, "_open_chat", lambda *args, **kwargs: CHAT_ID)
    monkeypatch.setattr(chat, "turn_history", lambda *args, **kwargs: [])
    monkeypatch.setattr(chat, "get_default_agent_id", lambda db, workspace_id: AUTO)
    monkeypatch.setattr(chat, "run_detached_turn", _inline)
    monkeypatch.setattr(chat_dashboards_model, "dashboards_turn_model", lambda *args, **kwargs: None)
    return NS(asked=asked)


def _ask(body: dict) -> None:
    ctx = NS(workspace_id=WS, user=NS(id="owner@d3.test", system_role="user"))

    async def _run() -> list:
        response = await chat.stream_chat(request=ChatRequest(**body), ctx=ctx, db=NS(rollback=lambda: None))
        return [chunk async for chunk in response.body_iterator]

    asyncio.run(_run())


def _body(**over) -> dict:
    return {"message": {"role": "user", "parts": [{"type": "text", "text": ASKED}]}, **over}


@pytest.mark.parametrize("context", [ON_THE_PAGE, ON_A_DASHBOARD], ids=["the page", "an open dashboard"])
def test_a_turn_from_the_page_reaches_the_service_skipping_the_apps_search(route, monkeypatch, model, context):
    _brains(monkeypatch, page=True)

    _ask(_body(context=context))

    (kwargs,) = route.asked
    assert (kwargs["agent_id"], kwargs["skip_composio"], kwargs["complexity_assessment"]) == (AUTO, True, None)
    assert model.asked == []


def test_ordinary_chat_reaches_the_service_as_before(route, monkeypatch):
    typed = _brains(monkeypatch, page=False)

    _ask(_body(context=IN_CHAT))

    (kwargs,) = route.asked
    assert typed.asked == [ASKED] and kwargs["skip_composio"] is False


def test_with_dashboards_switched_off_a_turn_from_the_page_reaches_the_service_as_before(route, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", False)
    typed = _brains(monkeypatch, page=False)

    _ask(_body(context=ON_THE_PAGE))

    (kwargs,) = route.asked
    assert typed.asked == [ASKED] and kwargs["skip_composio"] is False


def test_a_spoken_turn_from_the_page_keeps_the_spoken_rules(route, monkeypatch):
    typed = _brains(monkeypatch, page=False)   # the spoken classifier switch is off: the full brain, as before

    _ask(_body(context=ON_THE_PAGE, spokenMode=True))

    (kwargs,) = route.asked
    assert typed.asked == [ASKED] and kwargs["skip_composio"] is False and kwargs["spoken_mode"] is True


def test_an_agent_chosen_from_the_page_is_not_skipped_for_the_page(route, monkeypatch):
    import services.cli_ticket_lane as cli

    monkeypatch.setattr(chat, "_explicitly_chosen_agent", lambda db, workspace_id, agent_id: agent_id)
    monkeypatch.setattr(cli, "is_cli_agent", lambda db, agent_id: False)
    monkeypatch.setattr(chat_dispatch, "SpokenAutoBrain", _NeverBuilt)
    monkeypatch.setattr(chat_dispatch, "AutoBrain", _NeverBuilt)

    _ask(_body(context=ON_THE_PAGE, agentId=CHOSEN))

    (kwargs,) = route.asked
    assert (kwargs["agent_id"], kwargs["skip_composio"]) == (CHOSEN, False)
