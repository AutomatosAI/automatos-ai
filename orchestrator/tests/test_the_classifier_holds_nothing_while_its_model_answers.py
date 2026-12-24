"""What AutoBrain costs a turn beside its model call.

* The wait for the classifier's model (or the live decision engine) holds no database connection: the
  roster is read first, as plain values, and the connection goes back to the pool.
* The roster is one read for one message, and nothing of it is read again after the connection went back.
* The plain values still tell two agents of one name apart by their team, or by their type.
* Its reads run off the event loop.
* A verdict is never kept for the next conversation: the same words ask the model again. "Do it" means
  something else there, and a failed call's verdict is no answer to keep.
* The platform phrases are compiled once and still name the tool they named.

DB-free: no database, model, decision engine or Redis.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from types import SimpleNamespace as NS

import pytest

import core.llm as llm
from consumers.chatbot import auto as auto_mod
from consumers.chatbot.auto import (
    _PLATFORM_KEYWORDS, _PLATFORM_PATTERNS, Action, AutoBrain, Complexity, ComplexityAssessment,
)
from consumers.chatbot.handoffs import the_lane
from core.llm.decisions import MODE_OFF

WS = "6a0f3c1e-2b4d-4e8f-9a1b-c1a551f10001"
GENERAL = "What's a good subject line for a welcome email?"  # no tier below the model reads it
HAND_OFF = {"complexity": "molecule", "action": "assign", "target_agent": "Bob"}
PROMETHEUS_TOOL = "platform_query_prometheus"


class _Row:
    """An agent's row. Read after the connection went back, it would be loaded again, so that is an error."""

    def __init__(self, seen, **fields):
        self._seen, self._fields, self._released = seen, fields, seen.steps.count("released")

    def __getattr__(self, name):
        if name not in self._fields:
            raise AttributeError(name)
        assert self._seen.steps.count("released") == self._released, f"{name} was read after the connection went back"
        return self._fields[name]


class _Db:
    """The session: every read of the roster is kept with the thread it ran on."""

    def __init__(self, seen):
        self._seen = seen

    def query(self, model):
        return self

    def filter(self, *criteria):
        return self

    def limit(self, count):
        return self

    def all(self):
        self._seen.steps.append("roster")
        self._seen.threads.append(threading.get_ident())
        return [_Row(self._seen, id=22, name="Bob", role="writer", description="Drafts", configuration={})]


@pytest.fixture
def seen(monkeypatch):
    """A classifier whose model answers ``seen.reply``; what happened, in order, is in ``seen.steps``."""
    state = NS(steps=[], threads=[], reply=HAND_OFF)

    class _Model:
        async def generate_response(self, messages):
            state.steps.append("model")
            if isinstance(state.reply, Exception):
                raise state.reply
            return NS(content=json.dumps(state.reply))

    async def decide(**kwargs):
        state.steps.append("engine")
        return None

    monkeypatch.setattr(llm, "create_llm_manager", lambda **kwargs: _Model())
    monkeypatch.setattr(auto_mod, "release_if_read_only", lambda db: state.steps.append("released"))
    monkeypatch.setattr(auto_mod, "get_decision_engine", lambda: NS(
        dials=lambda: NS(classifier_mode=MODE_OFF, min_confidence=0.8), decide=decide, record_shadow=lambda row: None))
    monkeypatch.setattr(AutoBrain, "_onboarding_active", lambda self: False)
    return state


def _classified(seen, message=GENERAL):
    return asyncio.run(AutoBrain(_Db(seen), WS)._llm_classify(message, 3))


# --------------------------------------------------------------------------- the connection and the roster


def test_the_connection_goes_back_before_the_model_is_asked(seen):
    _classified(seen)

    assert seen.steps == ["roster", "released", "model"]


def test_the_named_agent_is_found_without_a_second_read(seen):
    verdict = _classified(seen, "Get Bob to draft the newsletter")

    assert (verdict.action, verdict.target_agent_id, verdict.target_agent_name) == (Action.ASSIGN, 22, "Bob")
    assert seen.steps.count("roster") == 1


def test_the_live_decision_engine_is_waited_for_without_a_connection_too(seen):
    asyncio.run(AutoBrain(_Db(seen), WS)._decision_ask(GENERAL, 3))

    assert seen.steps == ["roster", "released", "engine"]


def test_the_roster_is_read_off_the_event_loop(seen):
    async def scenario():
        await AutoBrain(_Db(seen), WS)._llm_classify(GENERAL, 3)
        return threading.get_ident()

    assert asyncio.run(scenario()) not in seen.threads


def test_a_roster_that_could_not_be_read_is_tried_again(seen):
    class _DownOnce(_Db):
        down = True

        def all(self):
            if self.down:
                self.down = False
                raise RuntimeError("the database went away")
            return super().all()

    brain = AutoBrain(_DownOnce(seen), WS)

    assert list(brain._active_agents()) == []
    assert [agent.name for agent in brain._active_agents()] == ["Bob"]


# --------------------------------------------------------------------------- two agents of one name


class _TwoCalledOps(_Db):
    """Neither has a job title: one has a team, the other only its type."""

    def all(self):
        return [_Row(self._seen, id=267, name="OPS", agent_type="custom", team="Operations"),
                _Row(self._seen, id=284, name="OPS", agent_type="specialized", team=None)]


def _lane_of(seen, said):
    tiers = ComplexityAssessment(complexity=Complexity.MOLECULE, action=Action.RESPOND, reasoning="tiers")
    return the_lane(AutoBrain(_TwoCalledOps(seen), WS), said, tiers)


def test_an_agent_picked_by_its_id_and_team_is_found(seen):
    verdict = _lane_of(seen, "267, the operations one")

    assert (verdict.action, verdict.target_agent_id) == (Action.ASSIGN, 267)


def test_which_one_is_asked_with_what_tells_them_apart(seen):
    verdict = _lane_of(seen, "Get OPS to check the stock")

    assert (verdict.action, verdict.target_agent_id) == (Action.ASSIGN, None)
    assert "267 · OPS · Operations; 284 · OPS · specialized" in verdict.context_directive


# --------------------------------------------------------------------------- nothing is kept


@pytest.mark.parametrize("reply", [{"complexity": "cell", "action": "respond"}, RuntimeError("the provider is down")])
def test_the_same_words_ask_the_model_again(seen, monkeypatch, reply):
    import core.redis.client as redis_client

    held = {}
    monkeypatch.setattr(redis_client, "get_redis_client", lambda *args, **kwargs: NS(
        get=held.get, setex=lambda key, ttl, value: held.update({key: value})))
    seen.reply = reply

    for _ in range(2):
        asyncio.run(AutoBrain(_Db(seen), WS).assess(GENERAL, 1))

    assert seen.steps.count("model") == 2
    assert held == {}


# --------------------------------------------------------------------------- the platform phrases


def _phrase_by_phrase(message, with_prometheus):
    """The tool the table names for ``message``: the first tool with a phrase in it, as whole words."""
    for tool, phrases in _PHRASES:
        if tool == PROMETHEUS_TOOL and not with_prometheus:
            continue
        if any(phrase.search(message) for phrase in phrases):
            return tool
    return None


_PHRASES = [(tool, [re.compile(r"\b" + re.escape(phrase) + r"\b") for phrase in phrases])
            for tool, phrases in _PLATFORM_KEYWORDS.items()]


@pytest.mark.parametrize("with_prometheus", [True, False])
def test_every_phrase_names_the_tool_it_named(monkeypatch, with_prometheus):
    from modules.tools.discovery import handlers_monitoring

    monkeypatch.setattr(handlers_monitoring, "prometheus_available", lambda: with_prometheus)
    expected = {phrase: _phrase_by_phrase(phrase, with_prometheus)
                for phrases in _PLATFORM_KEYWORDS.values() for phrase in phrases}
    named = {phrase: tool for phrase, tool in expected.items() if tool is not None}

    assert len(named) > len(_PLATFORM_KEYWORDS)
    assert {phrase: AutoBrain._match_platform_query(phrase) for phrase in named} == named


def test_a_phrase_inside_a_longer_word_names_nothing():
    assert AutoBrain._match_platform_query("blacklist my agentsmith") is None


def test_each_tool_has_one_pattern_ready_before_any_message():
    assert [tool for tool, _ in _PLATFORM_PATTERNS] == list(_PLATFORM_KEYWORDS)
    assert all(isinstance(pattern, re.Pattern) for _, pattern in _PLATFORM_PATTERNS)
    assert all(_PLATFORM_KEYWORDS.values()), "a tool with no phrase would match every message"
