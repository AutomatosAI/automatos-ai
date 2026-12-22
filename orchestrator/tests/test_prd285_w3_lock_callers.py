"""PRD-285 US-301 (§5.9): PRD-284 §4.2's caller table, run once for each provider an install may be
locked to (``LOCKED_PROVIDERS``), and "where model calls go" under a lock on the install's own server.

Each row of the table holds under every lock: a caller that names another provider is refused or
skipped, rerank is off, and the callers that choose their provider (memory distilling, the decision
engine, the spoken model) run on the lock's own provider and model. The blog cover image is refused
under a lock on your own model server whatever it names: that server makes no images.

``GET /api/models/where-calls-go`` under that lock: callers that can run show ``own_server``;
callers the lock refuses show ``refused``. Settings are set on ``config``; no network, no database.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from config import config
from core.llm import call_map, failover, key_resolver, vendor_fit
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.decisions import engine as decisions
from core.llm.decisions.engine import DecisionEngine, Dials
from core.llm.decisions.llm_adapter import LLMDecisionAdapter
from core.llm.embedding_manager import EmbeddingManager
from core.llm.manager import LLMManager
from core.llm.model_policy_install import (
    LOCKED_PROVIDERS,
    DisallowedModelError,
    check_system_setting_write,
    current_install_policy,
)
from core.llm.openrouter_analytics import OpenRouterAnalyticsService
from core.llm.rerank_manager import RerankManager
from tests.helpers_prd285_w2_call_map import an_install

OWN = "own_server"
CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
EMBEDDER = "nomic-embed-text"
NOVA = "amazon.nova-lite-v1:0"
TITAN = "amazon.titan-embed-text-v2:0"
ADDRESS = "http://models.internal.example:8000/v1"
INSTALL_KEY = "install-" + "example"
COHERE_KEY = "cohere-" + "example"
SONNET = "claude-sonnet-5-5"

# One entry per provider an install may be locked to: its model, its embedding model and their size.
LOCKS = {
    "bedrock": SimpleNamespace(model=NOVA, embedder=TITAN, dimension=1024),
    "own_server": SimpleNamespace(model=CHAT, embedder=EMBEDDER, dimension=768),
}


@pytest.fixture(params=sorted(LOCKED_PROVIDERS))
def lock(request, monkeypatch):
    assert set(LOCKS) == set(LOCKED_PROVIDERS), "every lock runs the caller table"
    provider = request.param
    spec = LOCKS[provider]
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", spec.model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", spec.model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", spec.model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", spec.embedder)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    other = next(name for name in sorted(LOCKED_PROVIDERS) if name != provider)
    return SimpleNamespace(provider=provider, other=other, **vars(spec))


# ── callers that choose their provider run on the lock's ────────────────────


def test_the_decision_engine_runs_on_the_locks_provider_only(lock):
    engine = DecisionEngine()
    adapter = engine._build_backend(Dials(provider=lock.provider, model=lock.model))
    assert isinstance(adapter, LLMDecisionAdapter)
    assert (adapter.provider, adapter.model) == (lock.provider, lock.model)
    assert engine._build_backend(Dials(provider=lock.provider, model="not-allowed")) is None
    for refused in ("openrouter", "typesafe", lock.other):
        assert decisions.route_kind(Dials(provider=refused, model=lock.model), current_install_policy()) == \
            decisions.ROUTE_REFUSED
        assert engine._build_backend(Dials(provider=refused, model=lock.model)) is None


def test_memory_distilling_may_be_set_to_the_locks_provider_only(lock):
    assert check_system_setting_write("memory", "distill_provider", lock.provider)[0] is True
    assert check_system_setting_write("memory", "distill_model", lock.model)[0] is True
    assert check_system_setting_write("memory", "distill_provider", lock.other)[0] is False
    assert check_system_setting_write("memory", "distill_provider", "openrouter")[0] is False


def test_the_spoken_model_runs_on_the_locks_provider_only(lock, monkeypatch):
    from consumers.chatbot.spoken_model import _policy_refusal

    monkeypatch.setattr("core.llm.manager.get_system_setting", lambda *a, **k: "[]")
    db = MagicMock()
    db.query.side_effect = RuntimeError("no workspace rows in this test")
    factory = SimpleNamespace(db_session=db)
    assert _policy_refusal(factory, uuid4(), lock.provider, lock.model, True) is None
    refused = _policy_refusal(factory, uuid4(), lock.other, lock.model, True)
    assert refused is not None and "install model policy" in refused


def test_the_memory_store_takes_the_locks_embedding_size(lock):
    assert EmbeddingManager().get_dimension() == lock.dimension


# ── callers that name another provider are refused or skipped ───────────────


def test_a_client_for_another_provider_is_refused(lock, monkeypatch):
    monkeypatch.setattr(config, "LLM_FAILOVER_MODEL", "openai/gpt-4o")
    with pytest.raises(DisallowedModelError):
        LLMManager._create_provider(LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o", api_key="k"))
    assert failover.failover_for(type("ProviderRateLimitError", (Exception,), {})("429"), lock.model) is None
    assert vendor_fit.fitted("system_llm", "openai/gpt-4o") == (None, "openai/gpt-4o")


def test_the_themes_stage_and_the_plugin_scanner_are_refused(lock):
    import asyncio

    from core.services.plugin_security_scanner import llm_security_scan
    from services.themes import llm_stage

    caller, reason = llm_stage._client_call()
    assert caller is None and "install model policy" in reason
    result = asyncio.run(llm_security_scan({"a.py": "print(1)"}, model="claude-haiku-5-5"))
    assert result.status == "failed" and "install model policy" in result.summary


def test_the_multimodal_processor_is_refused(lock):
    from modules.rag.ingestion.multimodal.processors import create_multimodal_processor

    with pytest.raises(DisallowedModelError):
        create_multimodal_processor(openai_key="placeholder")


def test_rerank_is_off_under_any_lock(lock):
    manager = RerankManager()
    with patch("core.llm.rerank_manager.rerank_key", return_value=COHERE_KEY):
        assert manager.is_available() is False
        with patch("core.llm.rerank_manager.get_rerank_manager", return_value=manager):
            assert call_map._rerank().state == call_map.STATE_OFF


def test_outside_syncs_and_analytics_are_skipped(lock):
    import asyncio

    from core.services.anthropic_catalog_sync import run_anthropic_sync
    from core.services.openrouter_sync_service import OpenRouterSyncService
    from core.services.provider_catalog_sync import ProviderCatalogSync

    db = MagicMock()
    assert run_anthropic_sync(SimpleNamespace(db=db))["status"] == "skipped"
    assert OpenRouterSyncService(db).run_full_sync()["status"] == "skipped"
    assert ProviderCatalogSync(db).sync_nvidia()["status"] == "skipped"
    assert asyncio.run(OpenRouterAnalyticsService().sync_activity("or-key", uuid4()))["status"] == "skipped"


def test_web_search_and_the_credential_tester_are_refused(lock, monkeypatch):
    import asyncio

    from core.credentials.tester import CredentialTester
    from services.web_search import openrouter_key_available

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "example-key-value")
    assert openrouter_key_available(None, None) is False
    result = asyncio.run(CredentialTester().test_credential("openai_api", {"api_key": "example-key-value"}))
    assert result["success"] is False and "install model policy" in result["message"]


def test_the_blog_cover_image_is_refused(lock, monkeypatch):
    import asyncio

    from core.llm import caller_routes
    from modules.tools.discovery.handlers_blog import ImageNotMade, _image_from_model

    for route in (("openrouter", "some/image"), ("nvidia", "some/image"), (OWN, CHAT)):
        monkeypatch.setattr(caller_routes, "cover_image_route", lambda route=route: route)
        with pytest.raises(ImageNotMade):
            asyncio.run(_image_from_model(uuid4(), "a cat", "test"))


def test_where_calls_go_shows_the_blog_cover_image_refused(lock, monkeypatch):
    from core.llm import caller_routes

    for route in (("openrouter", "some/image"), (OWN, CHAT)):
        monkeypatch.setattr(caller_routes, "cover_image_route", lambda route=route: route)
        assert call_map._blog_cover().state == call_map.STATE_REFUSED


def test_a_workspace_key_is_never_read(lock, monkeypatch):
    monkeypatch.setattr(key_resolver, "_own_key", lambda *a, **k: pytest.fail("a workspace key was read"))
    assert key_resolver.resolve_provider_key(MagicMock(), "openai", workspace_id=uuid4(), agent_name="Auto") is None
    assert key_resolver.resolve_provider_key(MagicMock(), lock.other, workspace_id=uuid4(), agent_name="Auto") is None


def test_every_model_key_save_is_refused(lock):
    from api.user_api_keys import _enforce_install_provider

    for provider in (lock.provider, lock.other, "openai"):
        with pytest.raises(HTTPException) as refused:
            _enforce_install_provider(provider)
        assert refused.value.status_code == 422


# ── where model calls go, under a lock on your own model server ─────────────


ROWS = {
    ("orchestrator_llm", "provider"): OWN, ("orchestrator_llm", "model"): CHAT,
    ("system_llm", "provider"): "anthropic", ("system_llm", "model"): SONNET,
    ("memory", "distill_provider"): OWN, ("memory", "distill_model"): CHAT,
    ("decision_engine", "provider"): OWN, ("decision_engine", "model"): SECOND,
    ("decision_engine", "classifier_mode"): "shadow",
    ("content_creation", "blog_cover_provider"): "nvidia", ("content_creation", "blog_cover_model"): "some/image",
    ("embeddings", "provider"): OWN, ("embeddings", "model"): EMBEDDER,
}


def _own_server_install(monkeypatch, rows):
    an_install(monkeypatch, rows, keyed={"anthropic", "openrouter"})
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", f"{CHAT},{SECOND}")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", CHAT)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", SECOND)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", EMBEDDER)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    monkeypatch.setattr(config, "COHERE_API_KEY", COHERE_KEY)
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", OWN)
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", CHAT)


def _routes():
    return {entry["key"]: (entry["provider"], entry["model"], entry["state"])
            for entry in call_map.where_calls_go()["callers"]}


def test_where_calls_go_under_a_lock_on_your_own_server(monkeypatch):
    _own_server_install(monkeypatch, ROWS)
    assert _routes() == {
        "orchestrator": (OWN, CHAT, "on"),
        "system": ("anthropic", SONNET, "refused"),
        "memory_distilling": (OWN, CHAT, "on"),
        "decision_engine": (OWN, SECOND, "on"),
        "spoken_model": (OWN, CHAT, "on"),
        "blog_cover_image": ("nvidia", "some/image", "refused"),
        "embeddings": (OWN, EMBEDDER, "on"),
        "rerank": ("cohere", "rerank-v3.5", "off"),
    }


@pytest.mark.parametrize("rows,key,expected", [
    ({("decision_engine", "provider"): "bedrock", ("decision_engine", "model"): CHAT,
      ("decision_engine", "classifier_mode"): "shadow"}, "decision_engine", ("bedrock", CHAT, "refused")),
    ({("decision_engine", "provider"): "openrouter", ("decision_engine", "classifier_mode"): "shadow"},
     "decision_engine", ("openrouter", "typesafe/jev-1.13", "refused")),
    ({("memory", "distill_provider"): OWN, ("memory", "distill_model"): "not-allowed"},
     "memory_distilling", (OWN, "not-allowed", "refused")),
    ({("content_creation", "blog_cover_provider"): OWN, ("content_creation", "blog_cover_model"): CHAT},
     "blog_cover_image", (OWN, CHAT, "refused")),
])
def test_a_caller_the_lock_refuses_reads_refused(monkeypatch, rows, key, expected):
    _own_server_install(monkeypatch, rows)
    assert _routes()[key] == expected


def test_a_spoken_model_the_lock_refuses_reads_refused(monkeypatch):
    _own_server_install(monkeypatch, {})
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", "not-allowed")
    assert _routes()["spoken_model"] == (OWN, "not-allowed", "refused")
