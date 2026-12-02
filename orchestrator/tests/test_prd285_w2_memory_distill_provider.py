"""PRD-285 US-202 (§5.11): memory distilling chooses its provider by a setting beside its model.

Memory distilling named a model only (``memory.distill_model``, then ``MEMORY_DISTILL_MODEL``, then
the System LLM's model) and ``vendor_fit.fitted`` worked the provider out from the name. A name can
exist under two providers, so a name alone never selects your own model server. Pinned here:

- ``memory.distill_provider`` (then ``MEMORY_DISTILL_PROVIDER``), empty by default, set to
  ``own_server``: both distillers (the fact distiller and the thread checkpoint) ask for
  ``own_server`` with the named model, and the manager is built on it, never moved to OpenRouter;
- empty: the provider is left to ``create_llm_manager`` and fitted from the name as before, so a
  name your own server also holds stays on the provider the System LLM names;
- under an install lock, a distill or blog cover provider other than the lock's is refused at
  write, as the model settings beside them already are.

Pure tests: the settings rows and the key lookups are faked, as in
``test_prd256_fix_model_provider_consistency.py`` and ``test_prd285_w1_own_server_provider.py``.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.llm as core_llm
from config import config
from core.llm import create_llm_manager, output_budget, vendor_fit, workspace_keys
from core.llm import manager as llm_manager
from core.llm.caller_routes import distill_route
from core.llm.clients.base import LLMProvider
from core.llm.model_policy_install import InstallModelPolicy, check_system_setting_write

OWN = "own_server"
CLAUDE = "claude-haiku-5-5"                    # the Anthropic API serves it; a server of your own may too
SLASHED = "meta-llama/Llama-3.3-70B"           # OpenRouter serves it; a server of your own may too
INSTALL_ADDRESS = "http://install-server:8000/v1"
ANTHROPIC_SYSTEM = {("system_llm", "provider"): "anthropic", ("system_llm", "model"): "claude-sonnet-5-5"}
OPENROUTER_SYSTEM = {("system_llm", "provider"): "openrouter", ("system_llm", "model"): "google/gemini-2.5-flash"}
NOVA = "amazon.nova-lite-v1:0"
LOCK = InstallModelPolicy(provider="bedrock", allowed_models=(NOVA,), default_model=NOVA, system_model=NOVA,
                          embedding_model="amazon.titan-embed-text-v2:0")


@pytest.fixture
def platform(monkeypatch):
    """``set_up(rows, keyed)``: the system settings rows, and the providers that hold a key. No
    install lock; the install's own server answers at ``INSTALL_ADDRESS`` and also lists ``CLAUDE``
    and ``SLASHED``, so each name is held by two providers."""
    def set_up(rows, keyed=frozenset()):
        monkeypatch.setattr(output_budget, "manager_budgets", lambda *a, **k: (None, None))
        monkeypatch.setattr(workspace_keys, "get_platform_workspace_key", lambda provider: None)
        monkeypatch.setattr(vendor_fit, "env_api_key", lambda provider: None)
        monkeypatch.setattr(llm_manager, "env_api_key", lambda provider: None)
        monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: rows.get((c, k), d))
        monkeypatch.setattr(llm_manager, "get_credential_data",
                            lambda provider, environment=None, service_name="orchestrator":
                            {"api_key": f"{provider}-example"} if provider in keyed else {})
        monkeypatch.delenv("MEMORY_DISTILL_PROVIDER", raising=False)
        monkeypatch.delenv("MEMORY_DISTILL_MODEL", raising=False)
        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
        monkeypatch.setattr(config, "OWN_MODEL_MODELS",
                            f'[{{"model_id": "{CLAUDE}", "context_window": 32768}}, '
                            f'{{"model_id": "{SLASHED}", "context_window": 32768}}]')
        vendor_fit._warn_once.cache_clear()
    return set_up


def _built(provider, model):
    return create_llm_manager(service_name="memory_integration", provider=provider, model=model).config


# ── the provider set ────────────────────────────────────────────────────────


@pytest.mark.parametrize("model", [CLAUDE, SLASHED])
def test_a_distill_provider_set_to_own_server_runs_on_own_server(platform, model):
    platform({**ANTHROPIC_SYSTEM, ("memory", "distill_provider"): OWN, ("memory", "distill_model"): model},
             keyed={"anthropic", "openrouter"})

    assert distill_route() == (OWN, model)
    built = _built(*distill_route())
    # Not moved to Anthropic by the name, nor to OpenRouter for want of a key of its own.
    assert (built.provider, built.model) == (LLMProvider.OWN_SERVER, model)


def test_the_environment_names_the_provider_when_no_setting_does(platform, monkeypatch):
    platform({**ANTHROPIC_SYSTEM, ("memory", "distill_model"): CLAUDE}, keyed={"anthropic"})
    monkeypatch.setenv("MEMORY_DISTILL_PROVIDER", " Own_Server ")
    assert config.MEMORY_DISTILL_PROVIDER == OWN
    assert distill_route() == (OWN, CLAUDE)


class _Manager:
    async def generate_response(self, messages):
        return SimpleNamespace(content="[]")


def _run_fact_distiller():
    from consumers.chatbot.smart_memory import SmartMemoryManager

    return SmartMemoryManager()._distill_durable_facts("x", "y", workspace_id="ws1", agent_id=None)


def _run_thread_checkpoint():
    from modules.memory.thread_checkpoint import _distill_checkpoint

    return _distill_checkpoint("prompt", workspace_id="ws1", agent_id=None)


@pytest.mark.parametrize("run", [_run_fact_distiller, _run_thread_checkpoint], ids=["facts", "checkpoint"])
def test_both_distillers_ask_for_the_provider_the_setting_names(platform, monkeypatch, run):
    platform({**ANTHROPIC_SYSTEM, ("memory", "distill_provider"): OWN, ("memory", "distill_model"): CLAUDE},
             keyed={"anthropic"})
    asked = []
    monkeypatch.setattr(core_llm, "create_llm_manager", lambda **kw: asked.append(kw) or _Manager())

    asyncio.run(run())

    assert len(asked) == 1
    assert (asked[0]["service_name"], asked[0]["provider"], asked[0]["model"]) == ("memory_integration", OWN, CLAUDE)


# ── the provider empty: today's rule ────────────────────────────────────────


@pytest.mark.parametrize("system, model, expected", [
    (ANTHROPIC_SYSTEM, CLAUDE, LLMProvider.ANTHROPIC),
    (OPENROUTER_SYSTEM, SLASHED, LLMProvider.OPENROUTER),
], ids=["claude-on-anthropic", "slashed-on-openrouter"])
def test_with_no_distill_provider_a_name_alone_never_selects_own_server(platform, system, model, expected):
    platform({**system, ("memory", "distill_model"): model}, keyed={"anthropic", "openrouter"})

    assert distill_route() == (None, model)
    built = _built(*distill_route())
    assert (built.provider, built.model) == (expected, model)


@pytest.mark.parametrize("run", [_run_fact_distiller, _run_thread_checkpoint], ids=["facts", "checkpoint"])
def test_with_no_distill_provider_the_distillers_name_no_provider(platform, monkeypatch, run):
    platform({**ANTHROPIC_SYSTEM, ("memory", "distill_model"): CLAUDE}, keyed={"anthropic"})
    asked = []
    monkeypatch.setattr(core_llm, "create_llm_manager", lambda **kw: asked.append(kw) or _Manager())

    asyncio.run(run())

    assert (asked[0]["provider"], asked[0]["model"]) == (None, CLAUDE)


# ── under an install lock ───────────────────────────────────────────────────


@pytest.mark.parametrize("setting", [("memory", "distill_provider"), ("content_creation", "blog_cover_provider")])
def test_under_a_lock_a_callers_provider_must_be_the_locks(setting):
    category, key = setting
    assert check_system_setting_write(category, key, OWN, policy=LOCK)[0] is False
    assert check_system_setting_write(category, key, "openrouter", policy=LOCK)[0] is False
    assert check_system_setting_write(category, key, "bedrock", policy=LOCK) == (True, "allowed")
    assert check_system_setting_write(category, key, "", policy=LOCK) == (True, "allowed")


def test_under_a_lock_the_model_settings_beside_them_are_checked_as_before():
    assert check_system_setting_write("memory", "distill_model", NOVA, policy=LOCK) == (True, "allowed")
    assert check_system_setting_write("memory", "distill_model", CLAUDE, policy=LOCK)[0] is False
    assert check_system_setting_write("content_creation", "blog_cover_model", "", policy=LOCK) == (True, "allowed")
