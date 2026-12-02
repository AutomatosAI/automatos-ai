"""PRD-285 US-202 (§5.11): the orchestrator and system tiers on your own model server.

The two settings tiers take any registered provider, so a tier set to ``own_server`` needs no
code of its own. Wave 1 pinned that such a tier keeps its model name (``vendor_fit.fitted``) and is
not moved to OpenRouter for want of a key (``keyless_via_openrouter``). Pinned here, to the end:
the manager every tier service builds (Auto, the heartbeat, the System LLM's services) names
``own_server`` and its model, and the client it builds is the OpenAI-compatible one at the
install's address (``OWN_MODEL_BASE_URL``), with the no-key placeholder when the install set no
key, while OpenRouter holds a key.

No network: the SDK constructor is replaced by a recorder.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from config import config
from core.llm import create_llm_manager, output_budget, vendor_fit, workspace_keys
from core.llm import manager as llm_manager
from core.llm.clients import openai_compatible_client as occ
from core.llm.clients.base import LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER

OWN = "own_server"
MODEL = "gpt-oss-20b"   # starts "gpt-": the mismatch rule would send it to OpenAI
INSTALL_ADDRESS = "http://install-server:8000/v1"
INSTALL_KEY = "install-" + "example"
OWN_TIERS = {
    ("orchestrator_llm", "provider"): OWN, ("orchestrator_llm", "model"): MODEL,
    ("system_llm", "provider"): OWN, ("system_llm", "model"): MODEL,
}
TIER_SERVICES = ["orchestrator", "heartbeat", "planner", "chatbot", "memory_integration", "decision_adapter"]


@pytest.fixture
def tiers_on_own_server(monkeypatch):
    """Both tiers on ``own_server``; only OpenRouter holds a key; the install's server has an address."""
    monkeypatch.setattr(output_budget, "manager_budgets", lambda *a, **k: (None, None))
    monkeypatch.setattr(workspace_keys, "get_platform_workspace_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: OWN_TIERS.get((c, k), d))
    monkeypatch.setattr(llm_manager, "get_credential_data",
                        lambda provider, environment=None, service_name="orchestrator":
                        {"api_key": "or-" + "example"} if provider == "openrouter" else {})
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    vendor_fit._warn_once.cache_clear()


def _client_kwargs(monkeypatch, llm_config) -> dict:
    """What the SDK client for ``llm_config`` is built with."""
    sent = []
    monkeypatch.setattr(occ, "OpenAI", lambda **kw: sent.append(kw) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))
    provider = LLMManager._create_provider(llm_config)
    assert isinstance(provider, occ.OpenAICompatibleProvider)
    assert len(sent) == 1
    return sent[0]


@pytest.mark.parametrize("service", TIER_SERVICES)
def test_a_tier_set_to_own_server_is_built_on_the_installs_server(tiers_on_own_server, monkeypatch, service):
    built = create_llm_manager(service_name=service).config

    assert (built.provider, built.model) == (LLMProvider.OWN_SERVER, MODEL)   # never OpenRouter, never OpenAI
    sent = _client_kwargs(monkeypatch, built)
    assert sent["base_url"] == INSTALL_ADDRESS
    assert sent["api_key"] == NO_KEY_PLACEHOLDER


def test_the_installs_key_goes_with_the_installs_server(tiers_on_own_server, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)

    built = create_llm_manager(service_name="planner").config

    assert built.provider is LLMProvider.OWN_SERVER and built.api_key == INSTALL_KEY
    sent = _client_kwargs(monkeypatch, built)
    assert (sent["base_url"], sent["api_key"]) == (INSTALL_ADDRESS, INSTALL_KEY)


def test_a_model_handed_to_an_own_server_tier_service_stays_on_it(tiers_on_own_server):
    # A caller naming its own model on the system tier (the verifier, the planner): fitted keeps it.
    built = create_llm_manager(service_name="verifier", model="openai/gpt-4o-mini").config
    assert (built.provider, built.model) == (LLMProvider.OWN_SERVER, "openai/gpt-4o-mini")


def test_with_no_address_the_tier_builds_no_client_and_sends_nowhere_else(tiers_on_own_server, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    built = create_llm_manager(service_name="orchestrator").config
    assert built.provider is LLMProvider.OWN_SERVER

    sent = []
    monkeypatch.setattr(occ, "OpenAI", lambda **kw: sent.append(kw))
    provider = LLMManager._create_provider(built)
    assert provider.client is None and sent == []   # the SDK's default address would leave the network
