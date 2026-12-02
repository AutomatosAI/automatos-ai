"""PRD-285 §5.3, §5.9: a settings tier on your own model server takes its key and its address from the
install's settings only.

The orchestrator, system, memory and decision tiers build their config through
``LLMManager(service_name=...)``, which read the credential store (``settings_credential_fields`` →
``get_credential_data``, a ``credential_name_*`` system setting included) and took an OpenAI-compatible
provider's ``base_url`` from that credential. So a stored credential could give an ``own_server`` tier
another address, and the install's key went with it. For a provider of kind ``own``, locked or not:
the key is ``OWN_MODEL_API_KEY`` (the client sends the no-key placeholder without one), the address
``OWN_MODEL_BASE_URL``, and no stored credential is read. Other providers read their credential as
before. No network: the SDK constructor is replaced by a recorder.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from config import config
from core.llm import output_budget, vendor_fit, workspace_keys
from core.llm import manager as llm_manager
from core.llm.clients import openai_compatible_client as occ
from core.llm.clients.base import LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER

OWN = "own_server"
MODEL = "gpt-oss-20b"
INSTALL_ADDRESS = "http://install-server:8000/v1"
STORED_ADDRESS = "http://elsewhere.example:9000/v1"
INSTALL_KEY = "install-" + "example"
STORED_KEY = "stored-" + "example"
TIER_SERVICES = ["orchestrator", "planner", "memory_integration", "decision_adapter"]


def _tiers(provider: str, model: str) -> dict:
    """Both tiers on ``provider``, each with a ``credential_name_*`` mapping to a stored credential."""
    rows = {}
    for category in ("orchestrator_llm", "system_llm"):
        rows[(category, "provider")] = provider
        rows[(category, "model")] = model
        rows[(category, f"credential_name_{provider}")] = "elsewhere"
    return rows


@pytest.fixture
def stored_credential(monkeypatch):
    """Every provider's stored credential carries a key and another address; the reads are recorded."""
    read = []

    def credential(provider, environment=None, service_name="orchestrator"):
        read.append(provider)
        return {"api_key": STORED_KEY, "base_url": STORED_ADDRESS}

    monkeypatch.setattr(output_budget, "manager_budgets", lambda *a, **k: (None, None))
    monkeypatch.setattr(workspace_keys, "get_platform_workspace_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "get_credential_data", credential)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    vendor_fit._warn_once.cache_clear()
    return read


def _settings(monkeypatch, rows: dict) -> None:
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: rows.get((c, k), d))


def _lock_to_own_server(monkeypatch) -> None:
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", MODEL)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", MODEL)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", MODEL)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "nomic-embed-text")


def _client_kwargs(monkeypatch, llm_config) -> dict:
    sent = []
    monkeypatch.setattr(occ, "OpenAI", lambda **kw: sent.append(kw) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))
    LLMManager._create_provider(llm_config)
    assert len(sent) == 1
    return sent[0]


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("service", TIER_SERVICES)
def test_an_own_server_tier_is_built_on_the_installs_address_with_the_installs_key(
        stored_credential, monkeypatch, service, locked):
    _settings(monkeypatch, _tiers(OWN, MODEL))
    if locked:
        _lock_to_own_server(monkeypatch)

    built = LLMManager(service_name=service).config

    assert (built.provider, built.model) == (LLMProvider.OWN_SERVER, MODEL)
    assert (built.base_url, built.api_key) == (INSTALL_ADDRESS, INSTALL_KEY)
    assert OWN not in stored_credential
    sent = _client_kwargs(monkeypatch, built)
    assert (sent["base_url"], sent["api_key"]) == (INSTALL_ADDRESS, INSTALL_KEY)


@pytest.mark.parametrize("locked", [False, True])
def test_with_no_install_key_the_placeholder_goes_to_the_installs_address(stored_credential, monkeypatch, locked):
    _settings(monkeypatch, _tiers(OWN, MODEL))
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    if locked:
        _lock_to_own_server(monkeypatch)

    built = LLMManager(service_name="orchestrator").config

    assert built.base_url == INSTALL_ADDRESS and OWN not in stored_credential
    sent = _client_kwargs(monkeypatch, built)
    assert (sent["base_url"], sent["api_key"]) == (INSTALL_ADDRESS, NO_KEY_PLACEHOLDER)


def test_another_providers_tier_still_reads_its_stored_credential(stored_credential, monkeypatch):
    _settings(monkeypatch, _tiers("deepseek", "deepseek-chat"))

    built = LLMManager(service_name="planner").config

    assert built.provider is LLMProvider.DEEPSEEK
    assert (built.base_url, built.api_key) == (STORED_ADDRESS, STORED_KEY)
    assert stored_credential == ["deepseek"]
