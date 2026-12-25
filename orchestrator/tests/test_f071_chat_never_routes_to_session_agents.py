"""F071 — a session agent that reaches chat gets the true reason; Tier 3 of the router picks an agent.

A session agent (runtime: cli) is never activated in the LLM runtime by design (PRD-234 S1a — its
work is a board ticket its CLI host claims), so chat raised "Failed to activate agent N" and told
the owner to check a provider key that was fine. Chat names its own agent and never asks the
router; the router serves webhooks, triggers and channels.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS
from uuid import uuid4

from core.cli_runtime import RuntimeMismatchError
from core.models.routing import ChannelSource, RequestEnvelope
from core.routing import engine
from core.routing.engine import UniversalRouter

API, CLI = 11, 22
ROSTER = {
    API: NS(id=API, name="WRITER-API", configuration={"runtime": "api"}, description="writes"),
    CLI: NS(id=CLI, name="NEWSROOM", configuration={"runtime": "cli"}, description="news"),
}


class _Query:
    def __init__(self, db, what):
        self.db, self.what, self.wanted = db, what, None

    def filter(self, *conds):
        for cond in conds:                       # Agent.id == N  ->  capture N
            right = getattr(cond, "right", None)
            value = getattr(right, "value", None)
            if isinstance(value, int):
                self.wanted = value
        return self

    def first(self):
        agent = ROSTER.get(self.wanted)
        if agent is None:
            return None
        return (agent.configuration, agent.name)

    def all(self):                                # Tier 3's roster read
        return list(ROSTER.values())


class _Db:
    def query(self, *what):
        return _Query(self, what)

    def add(self, *_a):
        pass

    def commit(self):
        pass

    def rollback(self):
        pass


def _envelope():
    return RequestEnvelope(source=ChannelSource.TELEGRAM, content="what's on the roast schedule?", workspace_id=uuid4())


def _router():
    return UniversalRouter(_Db(), cache=None)


# ── Tier 3 ───────────────────────────────────────────────────────────────────

def _run_tier3(monkeypatch, llm_reply):
    class _Llm:
        async def generate_response(self, _messages):
            return NS(content=llm_reply)

    class _Ctx:
        def __init__(self, _db):
            pass

        async def build_context(self, **_kw):
            return NS(system_prompt="route this")

    monkeypatch.setattr(engine, "create_llm_manager", lambda **_kw: _Llm())
    monkeypatch.setattr(engine, "ContextService", _Ctx)
    router = _router()
    monkeypatch.setattr(router, "_build_agent_descriptions",
                        lambda agents: [{"agent_id": a.id, "name": a.name, "apps": [],
                                         "description": a.description} for a in agents])
    monkeypatch.setattr(router, "_build_classification_prompt", lambda *_a, **_k: "classify")
    return asyncio.run(router._classify_with_llm(_envelope(), None))


def test_tier3_routes_to_the_agent_the_model_picks(monkeypatch):
    decision = _run_tier3(monkeypatch, f'{{"agent_id": {API}, "confidence": 0.95}}')
    assert decision.route_type == "agent" and decision.agent_id == API


def test_tier3_does_not_write_the_roster_to_the_log_on_every_decision(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=engine.logger.name):
        _run_tier3(monkeypatch, f'{{"agent_id": {API}, "confidence": 0.95}}')

    logged = [record.getMessage() for record in caplog.records]
    assert any("LLM response" in line for line in logged)
    assert not any(ROSTER[API].name in line for line in logged)


def test_tier3_builds_its_prompt_with_the_manager_that_calls_the_model(monkeypatch):
    """PRD-285 §5.4: the router's prompt is sized by the route of the manager that then answers."""
    made, built = [], []

    class _Llm:
        async def generate_response(self, _messages):
            return NS(content=f'{{"agent_id": {API}, "confidence": 0.95}}')

    class _Ctx:
        def __init__(self, _db):
            pass

        async def build_context(self, **kw):
            built.append(kw)
            return NS(system_prompt="route this")

    def _manager(**_kw):
        made.append(_Llm())
        return made[-1]

    monkeypatch.setattr(engine, "create_llm_manager", _manager)
    monkeypatch.setattr(engine, "ContextService", _Ctx)
    router = _router()
    monkeypatch.setattr(router, "_build_agent_descriptions",
                        lambda agents: [{"agent_id": a.id, "name": a.name, "apps": [],
                                         "description": a.description} for a in agents])
    monkeypatch.setattr(router, "_build_classification_prompt", lambda *_a, **_k: "classify")
    asyncio.run(router._classify_with_llm(_envelope(), None))
    assert len(made) == 1 and built[0]["llm_manager"] is made[0]


# ── the error the owner reads ────────────────────────────────────────────────

def test_a_session_agent_that_reaches_chat_gets_the_true_reason_not_the_key_advice():
    from consumers.chatbot.service import _session_agent_mismatch
    from consumers.chatbot.turn_errors import describe_turn_error

    exc = _session_agent_mismatch(_Db(), CLI)
    assert isinstance(exc, RuntimeMismatchError)
    message = describe_turn_error(exc, agent_name="NEWSROOM").message
    assert "session" in message.lower() and "ticket" in message.lower()
    assert "provider key" not in message.lower()


def test_an_api_agent_that_fails_to_activate_keeps_the_generic_path():
    from consumers.chatbot.service import _session_agent_mismatch

    assert _session_agent_mismatch(_Db(), API) is None
