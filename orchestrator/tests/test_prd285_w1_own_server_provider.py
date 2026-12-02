"""PRD-285 US-101 — the provider "Your own model server", and its calls stay on it.

A model server an organisation runs (vLLM, Ollama, LM Studio, llama.cpp's server, TGI) answers the
OpenAI protocol at an address it chooses. It is one registry entry (``own_server``) served by the
existing OpenAI-compatible client. What is pinned here:

- the spec and the ``LLMProvider`` member agree, and the new fields are off for every other entry;
- the model field is the server's own name (``names_as_given``): ``gpt-oss-20b`` is never moved to
  OpenAI, ``meta-llama/Llama-3.3-70B`` never to OpenRouter, on the agent paths and the settings
  tiers alike;
- with no usable credential the call is refused with a sentence that names your own model server,
  and no OpenRouter key is looked up and no client is built, with or without an OpenRouter key
  (PRD-285 §5.6);
- one behaviour change outside ``own_server``: an Azure model field with a slash in it now stays
  on Azure (it went to OpenRouter before).

Pure tests: the factory's key lookups and the settings rows are faked, as in
``test_1678_a_chat_with_no_key_names_auto_s_model.py`` and
``test_prd256_fix_model_provider_consistency.py``.
"""
from __future__ import annotations

import asyncio
import logging
from unittest.mock import MagicMock

import pytest

import modules.agents.factory.agent_factory as factory_mod
from core.llm import create_llm_manager, output_budget, vendor_fit
from core.llm import manager as llm_manager
from core.llm import providers as registry
from core.llm import workspace_keys
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.key_resolver import ResolvedKey
from modules.agents.factory.agent_factory import AgentFactory, ModelConfiguration

OWN = "own_server"
BARE_VENDOR_LIKE = "gpt-oss-20b"            # starts "gpt-": the mismatch rule would send it to OpenAI
SLASHED = "meta-llama/Llama-3.3-70B"        # a slash: the slash rule would send it to OpenRouter
OPENROUTER_KEY = ResolvedKey(api_key="or-" + "example", source="platform", is_byok=False, provider="openrouter")
OWN_KEY = ResolvedKey(api_key=registry.NO_KEY_PLACEHOLDER, source="byok", is_byok=True, provider=OWN)


# ── the registry ────────────────────────────────────────────────────────────


def test_the_spec_is_a_free_byok_only_openai_compatible_entry_with_an_enum_member():
    spec = registry.get_spec(OWN)
    assert (spec.label, spec.kind, spec.adapter) == (
        "Your own model server", registry.KIND_OWN, registry.ADAPTER_OPENAI_COMPATIBLE)
    assert registry.enum_for(OWN) is LLMProvider.OWN_SERVER and LLMProvider("own_server") is LLMProvider.OWN_SERVER
    assert (spec.env_key, spec.base_url_key, spec.install_endpoint_key) == (
        "OWN_MODEL_API_KEY", "OWN_MODEL_BASE_URL", "OWN_MODEL_BASE_URL")
    assert spec.byok_only and spec.free and spec.price_multiplier == 0.0
    assert spec.validation == registry.VALIDATION_MODELS_LIST
    assert spec.names_as_given and spec.key_optional and spec.no_fallback
    assert spec.endpoint_placeholder == "http://model-server:8000/v1" and spec.setup_note and spec.key_placeholder
    # Wave 4 (§5.12): a workspace may save its own server on every edition; where the edition guards it, the
    # example is a public https:// address.
    assert spec.public_endpoint_placeholder == "https://models.example.com/v1"
    assert spec.endpoint_form == registry.ENDPOINT_AS_GIVEN
    # Each of these sends something a plain server may refuse, or means something it does not.
    assert not (spec.hosts_vendor_models or spec.reports_cost or spec.prompt_cache_control
                or spec.attribution_headers or spec.web_search_tool)


def test_only_azure_and_own_server_take_names_as_given_and_only_own_server_is_never_rerouted():
    named = {s.slug for s in registry.REGISTRY.values() if s.names_as_given}
    assert named == {"azure", OWN}
    assert {s.slug for s in registry.REGISTRY.values() if s.no_fallback} == {OWN}
    assert {s.slug for s in registry.REGISTRY.values() if s.key_optional} == {OWN}
    assert registry.get_spec("azure").endpoint_form == registry.ENDPOINT_AZURE_V1
    assert registry.get_spec("azure").install_endpoint_key == "AZURE_OPENAI_ENDPOINT"
    assert registry.model_is_deployment_name("azure") and registry.model_is_deployment_name(OWN)
    assert not registry.model_is_deployment_name("openai") and not registry.model_is_deployment_name("nvidia")
    assert registry.never_rerouted(OWN) and not registry.never_rerouted("nvidia")


def test_the_install_can_call_its_own_server_with_an_address_and_no_key(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    assert registry.install_endpoint(OWN) is None and not registry.install_can_call(OWN)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://model-server:8000/v1")
    assert registry.install_endpoint(OWN) == "http://model-server:8000/v1" and registry.install_can_call(OWN)
    # A provider whose key is not optional still needs one, whatever address it has.
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", None)
    assert not registry.install_can_call("deepseek")


def test_the_marketplace_counts_the_installs_own_server_as_callable(monkeypatch):
    from config import config
    from services import provider_access

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://model-server:8000/v1")
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    assert OWN in provider_access.callable_providers(MagicMock(), None)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    assert OWN not in provider_access.callable_providers(MagicMock(), None)


# ── the agent paths keep the server's own name ──────────────────────────────


def _bare_factory() -> AgentFactory:
    factory = AgentFactory.__new__(AgentFactory)
    factory.logger = logging.getLogger("test.prd285")
    factory.db_session = None
    return factory


@pytest.mark.parametrize("model", [BARE_VENDOR_LIKE, SLASHED])
def test_an_own_server_model_resolves_to_own_server_with_its_name_unchanged(model):
    assert _bare_factory()._resolve_provider_for_model(OWN, model) == (OWN, model)


def test_other_providers_keep_the_slash_and_mismatch_rules():
    factory = _bare_factory()
    assert factory._resolve_provider_for_model("openai", SLASHED) == ("openrouter", SLASHED)
    assert factory._resolve_provider_for_model("anthropic", BARE_VENDOR_LIKE) == ("openai", BARE_VENDOR_LIKE)


def test_an_azure_model_field_with_a_slash_now_stays_on_azure():
    # Behaviour change outside own_server (PRD-285 §5.1): Azure's model field is a deployment
    # name, and a name whose first part is no provider used to be sent to OpenRouter.
    assert _bare_factory()._resolve_provider_for_model("azure", "team-a/prod-chat") == ("azure", "team-a/prod-chat")


def _factory(monkeypatch, keys: dict) -> tuple:
    """A factory whose key lookups answer from ``keys`` and record each provider asked for,
    funded as the local edition is."""
    factory = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)
    asked = []

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        asked.append(provider)
        return keys.get(provider)

    monkeypatch.setattr(factory, "_resolve_api_key", resolve)
    return factory, asked


@pytest.mark.parametrize("model", [BARE_VENDOR_LIKE, SLASHED])
def test_activation_with_a_key_runs_on_own_server_with_the_name_unchanged(monkeypatch, model):
    factory, asked = _factory(monkeypatch, {OWN: OWN_KEY, "openrouter": OPENROUTER_KEY})
    provider, routed, resolved = asyncio.run(factory._activation_key({"provider": OWN, "model": model}, "agent", "ws-1"))
    assert (provider, routed, resolved) == (OWN, model, OWN_KEY)
    assert asked == [OWN]


@pytest.mark.parametrize("model", [BARE_VENDOR_LIKE, SLASHED])
def test_creation_with_a_key_runs_on_own_server_with_the_name_unchanged(monkeypatch, model):
    factory, _ = _factory(monkeypatch, {OWN: OWN_KEY, "openrouter": OPENROUTER_KEY})
    enum, provider, routed, resolved = asyncio.run(
        factory._creation_key(ModelConfiguration(provider=OWN, model_id=model), "agent", "ws-1"))
    assert (enum, provider, routed, resolved) == (LLMProvider.OWN_SERVER, OWN, model, OWN_KEY)


# ── no usable credential: refused, never another provider ───────────────────


def _names_your_own_server(error: BaseException) -> bool:
    text = str(error)
    return "your own model server" in text.lower() and "OWN_MODEL_BASE_URL" in text and "Settings → Model keys" in text


@pytest.mark.parametrize("keys", [{}, {"openrouter": OPENROUTER_KEY}], ids=["no-openrouter-key", "openrouter-key"])
def test_activation_with_no_credential_names_your_own_server_and_never_asks_openrouter(monkeypatch, keys):
    factory, asked = _factory(monkeypatch, keys)
    monkeypatch.setattr(factory_mod, "LLMManager", lambda **_kw: pytest.fail("a client was built"))
    agent = type("Agent", (), {"name": "agent"})()

    with pytest.raises(ValueError) as refused:
        asyncio.run(factory._activation_llm_manager({"provider": OWN, "model": BARE_VENDOR_LIKE}, agent, 1, "ws-1"))

    assert _names_your_own_server(refused.value) and BARE_VENDOR_LIKE in str(refused.value)
    assert asked == [OWN]


@pytest.mark.parametrize("keys", [{}, {"openrouter": OPENROUTER_KEY}], ids=["no-openrouter-key", "openrouter-key"])
def test_creation_with_no_credential_names_your_own_server_and_never_asks_openrouter(monkeypatch, keys):
    factory, asked = _factory(monkeypatch, keys)

    with pytest.raises(ValueError) as refused:
        asyncio.run(factory._creation_key(ModelConfiguration(provider=OWN, model_id=SLASHED), "agent", "ws-1"))

    assert _names_your_own_server(refused.value)
    assert asked == [OWN]


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_no_edition_moves_a_keyless_own_server_call(monkeypatch, edition):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    factory, asked = _factory(monkeypatch, {"openrouter": OPENROUTER_KEY})
    with pytest.raises(ValueError) as refused:
        asyncio.run(factory._activation_key({"provider": OWN, "model": BARE_VENDOR_LIKE}, "agent", "ws-1"))
    assert _names_your_own_server(refused.value) and asked == [OWN]


def test_other_providers_still_fall_back_to_openrouter(monkeypatch):
    factory, asked = _factory(monkeypatch, {"openrouter": OPENROUTER_KEY})
    provider, _, resolved = asyncio.run(factory._activation_key(
        {"provider": "anthropic", "model": "claude-haiku-5-5"}, "agent", "ws-1"))
    assert (provider, resolved) == ("openrouter", OPENROUTER_KEY) and asked == ["anthropic", "openrouter"]


# ── the settings tiers ──────────────────────────────────────────────────────


OWN_SYSTEM = {("system_llm", "provider"): OWN, ("system_llm", "model"): BARE_VENDOR_LIKE}


@pytest.fixture
def settings_tier(monkeypatch):
    """The System LLM tier on own_server; OpenRouter alone holds a key (as in PRD-256's tests)."""
    monkeypatch.setattr(output_budget, "manager_budgets", lambda *a, **k: (None, None))
    monkeypatch.setattr(workspace_keys, "get_platform_workspace_key", lambda provider: None)
    monkeypatch.setattr(vendor_fit, "env_api_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "env_api_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: OWN_SYSTEM.get((c, k), d))
    monkeypatch.setattr(llm_manager, "get_credential_data",
                        lambda provider, environment=None, service_name="orchestrator":
                        {"api_key": "or-" + "example"} if provider == "openrouter" else {})
    vendor_fit._warn_once.cache_clear()


def test_a_keyless_own_server_tier_is_not_rerouted_to_openrouter(settings_tier):
    config = create_llm_manager(service_name="planner").config
    assert (config.provider, config.model, config.api_key) == (LLMProvider.OWN_SERVER, BARE_VENDOR_LIKE, None)


def test_a_model_named_for_an_own_server_tier_stays_on_it(settings_tier):
    # vendor_fit.fitted read a slashed id as OpenRouter's and moved it there (OpenRouter has a key).
    config = create_llm_manager(service_name="memory_integration", model=SLASHED).config
    assert (config.provider, config.model) == (LLMProvider.OWN_SERVER, SLASHED)


def test_keyless_via_openrouter_leaves_a_never_rerouted_provider(monkeypatch):
    monkeypatch.setattr(vendor_fit, "_has_key", lambda slug, service_name: slug == "openrouter")
    calls = []

    def load(service_name, provider=None, model=None):
        calls.append((service_name, provider, model))
        return LLMConfig(provider=LLMProvider(provider or OWN), model=model or BARE_VENDOR_LIKE, api_key=None)

    config = vendor_fit.keyless_via_openrouter(load, "planner")
    assert config.provider is LLMProvider.OWN_SERVER and calls == [("planner", None, None)]
