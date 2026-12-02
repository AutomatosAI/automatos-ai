"""PRD-285 US-202 (§5.11): the decision engine on your own model server.

``decision_engine.provider`` took ``openrouter`` and ``typesafe`` (the TypeSafe client), ``llm``
(the System LLM) and, from PRD-284, ``bedrock``. The engine asks its typed questions as a plain
prompt and reads a JSON block out of the reply (``llm_adapter``): no structured-output feature of
the server is used, so ``own_server`` runs through the LLM manager as ``bedrock`` does, on the model
``decision_engine.model`` names. Pinned here:

- ``own_server`` is read from the settings, not replaced by the default route;
- with a model it builds the adapter on ``own_server`` and that model, and the adapter asks the
  manager for exactly them; with no model the engine idles;
- under a lock that is not your own server's, the route is refused (the engine idles);
- the default route is unchanged: ``openrouter`` on ``typesafe/jev-1.13``, every mode off.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from config import config
from core.llm import manager as llm_manager
from core.llm.decisions import engine as decisions
from core.llm.decisions.engine import DecisionEngine, Dials
from core.llm.decisions.llm_adapter import LLMDecisionAdapter
from core.llm.decisions.questions import Noul

OWN = "own_server"
MODEL = "gpt-oss-20b"
NOVA = "amazon.nova-lite-v1:0"


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")


@pytest.fixture
def bedrock_lock(monkeypatch):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", NOVA)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")


def _reader(rows):
    return lambda _category, key, _default: rows.get(key)


def test_own_server_is_an_accepted_provider_setting(unlocked):
    dials = DecisionEngine(settings_reader=_reader({"provider": "Own_Server", "model": MODEL})).dials()
    assert (dials.provider, dials.model) == (OWN, MODEL)


def test_own_server_with_a_model_builds_the_adapter_on_it(unlocked):
    backend = DecisionEngine()._build_backend(Dials(provider=OWN, model=MODEL))
    assert isinstance(backend, LLMDecisionAdapter)
    assert (backend.provider, backend.model) == (OWN, MODEL)
    assert (decisions.route_kind(Dials(provider=OWN, model=MODEL)),
            decisions.route_model(Dials(provider=OWN, model=MODEL))) == (decisions.ROUTE_MANAGER, MODEL)


def test_own_server_with_no_model_leaves_the_engine_idle(unlocked):
    assert DecisionEngine()._build_backend(Dials(provider=OWN, model="")) is None


def test_the_adapter_asks_the_manager_for_own_server_and_its_model(unlocked, monkeypatch):
    asked = []

    class _Manager:
        async def generate_response(self, messages):
            return SimpleNamespace(content="{}", usage={})

    monkeypatch.setattr(llm_manager, "create_llm_manager", lambda **kw: asked.append(kw) or _Manager())
    backend = DecisionEngine()._build_backend(Dials(provider=OWN, model=MODEL))

    asyncio.run(backend.decide(state={}, questions={"q1": Noul(instructions="Is the task done?")},
                               workspace_id=uuid4()))

    assert len(asked) == 1
    assert (asked[0]["service_name"], asked[0]["provider"], asked[0]["model"]) == ("decision_adapter", OWN, MODEL)


def test_under_a_lock_that_is_not_its_own_own_server_is_refused(bedrock_lock):
    assert decisions.route_kind(Dials(provider=OWN, model=NOVA), _policy()) == decisions.ROUTE_REFUSED
    assert DecisionEngine()._build_backend(Dials(provider=OWN, model=NOVA)) is None
    # Bedrock keeps its own route under its lock, as before.
    backend = DecisionEngine()._build_backend(Dials(provider="bedrock", model=NOVA))
    assert (backend.provider, backend.model) == ("bedrock", NOVA)


def _policy():
    from core.llm.model_policy_install import current_install_policy

    return current_install_policy()


def test_the_default_route_is_unchanged(unlocked):
    # The values on main before this change (core/llm/decisions): provider openrouter, its pinned
    # model typesafe/jev-1.13, every mode off.
    dials = DecisionEngine(settings_reader=_reader({})).dials()
    assert dials.provider == "openrouter" and dials.model == "" and not dials.any_on
    assert decisions.route_kind(dials) == decisions.ROUTE_CLIENT
    assert decisions.route_model(dials) == "typesafe/jev-1.13"
    assert decisions.route_kind(Dials(provider="llm")) == decisions.ROUTE_SYSTEM_LLM
    assert decisions.route_model(Dials(provider="llm")) == ""
