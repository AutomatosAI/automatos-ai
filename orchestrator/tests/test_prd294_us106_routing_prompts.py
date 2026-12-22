"""PRD-294 Wave 1 (US-106): the router and the assessor send the stored prompt's live version.

* ``routing-classifier``: Tier 3 of the router sends the live version, with ``message``,
  ``available_routes`` and ``semantic_hint`` filled in, a JSON example in it sent with its braces as
  written, and the answer format the parser reads appended last; the model's answer is still parsed
  into the route.
* ``complexity-analyzer``: AutoBrain's Tier 3 sends the live version, with ``message``,
  ``conversation_turn`` and ``platform_context`` filled in and ``_ASSESSMENT_OUTPUT`` appended last;
  the verdict is still read.
* With the store read failing, each sends exactly the text built from the contract's default.
* Each reads the store in a worker thread, never on the event loop.

PURE: the store read is replaced (the registry tests' seam); no database, no model.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from consumers.chatbot.auto import _ASSESSMENT_OUTPUT, Action, AutoBrain, Complexity
from core.models.routing import ChannelSource, RequestEnvelope
from core.routing import engine
from core.routing.engine import _ROUTING_ANSWER_FORMAT, UniversalRouter
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import fill_prompt, get_contract
from core.services.prompt_registry import PromptRegistry

SAVED_ROUTING = (
    'Route this request: "{message}"\n'
    "Agents:\n{available_routes}\n"
    "{semantic_hint}"
    'Answer like {"agent_id": 7, "confidence": 0.9} and nothing else.\n'
)
SAVED_ASSESSOR = (
    'Classify "{message}" (turn {conversation_turn}).\n'
    "{platform_context}\n"
    'A greeting is {"complexity": "atom", "action": "respond"}.\n'
)
JIM = NS(id=7, name="Jim", configuration={"runtime": "api"}, description="Ships releases")
OPS = NS(id=267, name="OPS", job_title="Operations Manager")
ROUTE_REQUEST = 'Deploy {"env": "prod"} today'
GET_OPS = "Get OPS to reorder the green stock."


@pytest.fixture
def store(monkeypatch):
    """The store answers ``texts[slug]`` as version 3 (or fails when ``texts`` holds an error).

    Each read records the thread it ran on. A fresh process registry, so no other test's read is cached.
    """
    state = {"texts": {}, "threads": []}

    def _load(slug):
        state["threads"].append(threading.get_ident())
        texts = state["texts"]
        if isinstance(texts, Exception):
            raise texts
        return (texts[slug], 3) if slug in texts else None

    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    return state


def _store_down():
    return OperationalError("SELECT 1", {}, Exception("connection refused"))


# ── routing-classifier ────────────────────────────────────────────────────────

class _RouterDb:
    def query(self, *_what):
        return self

    def filter(self, *_conds):
        return self

    def all(self):
        return [JIM]


def _route(monkeypatch, reply='{"agent_id": 7, "confidence": 0.95}'):
    """Tier 3 over a one-agent roster with a semantic hint; returns (decision, messages sent)."""
    sent = []

    class _Llm:
        async def generate_response(self, messages):
            sent.append(messages)
            return NS(content=reply)

    class _Ctx:
        def __init__(self, _db):
            pass

        async def build_context(self, **_kw):
            return NS(system_prompt="router system prompt")

    monkeypatch.setattr(engine, "create_llm_manager", lambda **_kw: _Llm())
    monkeypatch.setattr(engine, "ContextService", _Ctx)
    router = UniversalRouter(_RouterDb(), cache=None)
    monkeypatch.setattr(router, "_build_agent_descriptions", lambda agents: [
        {"agent_id": a.id, "name": a.name, "description": a.description, "apps": [], "tags": []}
        for a in agents])
    envelope = RequestEnvelope(source=ChannelSource.CHATBOT, content=ROUTE_REQUEST, workspace_id=uuid4())
    decision = asyncio.run(router._classify_with_llm(envelope, [JIM]))
    return decision, sent[0]


AGENT_LINE = "  - ID: 7, Name: Jim, Description: Ships releases, Apps: [none]"
HINT = ("\nSemantic analysis suggests: 'Jim' (ID 7). Consider these first, but use your judgment "
        "based on the full agent list.\n")


def test_the_router_sends_a_saved_version_with_its_json_braces_as_written_and_its_names_filled(
        monkeypatch, store):
    store["texts"] = {"routing-classifier": SAVED_ROUTING}

    decision, messages = _route(monkeypatch)

    assert messages[1]["content"] == (
        'Route this request: "Deploy {"env": "prod"} today"\n'
        f"Agents:\n{AGENT_LINE}\n"
        f"{HINT}"
        'Answer like {"agent_id": 7, "confidence": 0.9} and nothing else.\n'
        + _ROUTING_ANSWER_FORMAT
    )
    assert (decision.route_type, decision.agent_id, decision.confidence) == ("agent", 7, 0.95)


def test_the_router_appends_its_answer_format_last_after_a_saved_version_without_it(monkeypatch, store):
    store["texts"] = {"routing-classifier": "Pick one for {message}.{available_routes}{semantic_hint}"}

    _, messages = _route(monkeypatch)

    sent = messages[1]["content"]
    assert sent.endswith(_ROUTING_ANSWER_FORMAT)
    assert sent.startswith(f"Pick one for {ROUTE_REQUEST}.{AGENT_LINE}{HINT}")


def test_the_router_sends_the_default_when_the_store_cannot_be_read(monkeypatch, store):
    store["texts"] = _store_down()

    decision, messages = _route(monkeypatch)

    assert messages[1]["content"] == fill_prompt(
        "routing-classifier", get_contract("routing-classifier").default,
        message=ROUTE_REQUEST, available_routes=AGENT_LINE, semantic_hint=HINT,
    ) + _ROUTING_ANSWER_FORMAT
    assert decision.agent_id == 7


def test_the_router_reads_the_store_off_the_event_loop(monkeypatch, store):
    _route(monkeypatch)

    assert store["threads"] and threading.get_ident() not in store["threads"]


# ── complexity-analyzer ───────────────────────────────────────────────────────

def _brain():
    db = MagicMock()
    db.query.return_value.filter.return_value.limit.return_value.all.return_value = [OPS]
    brain = AutoBrain(db=db, workspace_id="ws-us106")
    brain._redis = None
    return brain


def _assess(reply=None):
    """AutoBrain's Tier 3 over GET_OPS at turn 2; returns (verdict, prompt sent, roster block)."""
    brain = _brain()
    sent = []
    answer = reply or {"complexity": "molecule", "action": "assign", "target_agent": "OPS",
                       "tool_hints": [], "reasoning": "a named agent's work"}

    class _Classifier:
        async def generate_response(self, messages):
            sent.append(messages[-1]["content"])
            return NS(content=json.dumps(answer))

    with patch("core.llm.create_llm_manager", return_value=_Classifier()):
        verdict = asyncio.run(brain._llm_classify(GET_OPS, 2))
    roster_block = asyncio.run(brain._planning_context_block(GET_OPS, [OPS]))
    return verdict, sent[0], roster_block


def test_the_assessor_sends_a_saved_version_with_its_names_filled_and_its_output_last(store):
    store["texts"] = {"complexity-analyzer": SAVED_ASSESSOR}

    verdict, sent, roster_block = _assess()

    assert roster_block and "OPS" in roster_block
    assert sent == (
        f'Classify "{GET_OPS}" (turn 2).\n'
        f"{roster_block}\n"
        'A greeting is {"complexity": "atom", "action": "respond"}.\n'
        + _ASSESSMENT_OUTPUT
    )
    assert (verdict.action, verdict.target_agent_id) == (Action.ASSIGN, 267)


def test_the_assessor_sends_the_default_when_the_store_cannot_be_read(store):
    store["texts"] = _store_down()

    verdict, sent, roster_block = _assess({"complexity": "atom", "action": "respond", "tool_hints": []})

    assert sent == fill_prompt(
        "complexity-analyzer", get_contract("complexity-analyzer").default,
        message=GET_OPS, conversation_turn=2, platform_context=roster_block,
    ) + _ASSESSMENT_OUTPUT
    assert (verdict.complexity, verdict.action) == (Complexity.ATOM, Action.RESPOND)


def test_the_assessor_reads_the_store_off_the_event_loop(store):
    _assess()

    assert store["threads"] and threading.get_ident() not in store["threads"]
