"""PRD-293 US-111 (D14): reranking reads one switch, its key from the install key store, and RAG reads by category.

* The switch is ``embeddings.rerank_enabled``, through the settings resolver: on when no row holds a value,
  off when that row says so; a ``rag.rerank_enabled`` row decides nothing. Retrieval (``RAGConfig``) and
  the AI-providers list both follow it.
* The key: the install key store's Cohere key first, then the ``backend_api_keys.cohere_api_key`` row,
  then ``COHERE_API_KEY``. A reranker made before a save calls Cohere with the saved key once the store's
  cache is forgotten (what ``PUT /api/keys/platform`` does), without a restart; the rerank model is read on
  every call too.
* RAG's own settings are read in the ``embeddings`` category only, and the context budget with no row is
  ``CONTEXT_TOKEN_BUDGET``.

PURE: no database. ``core.llm.manager.get_system_setting`` is a dict, the install key store's decrypting
read is a mutable answer, and Cohere is an ``httpx.MockTransport``.
"""
from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import httpx
import pytest

import core.llm.manager as llm_manager
import core.llm.rerank_manager as rerank_manager
import modules.rag.config as rag_config
import modules.rag.service as rag_service
from config import config
from core.llm import install_credentials
from core.settings_register import resolver
from services import ai_providers

STORE_KEY = "rerank-key-from-the-install-key-store"
SAVED_KEY = "rerank-key-saved-after-start"
ROW_KEY = "rerank-key-from-the-kept-row"
ENV_KEY = "rerank-key-from-the-environment"


@pytest.fixture
def install(monkeypatch):
    """An install with no rows, nothing in the install key store, no ``COHERE_API_KEY`` and no lock."""
    rows: dict = {}
    store: dict = {"data": {}}
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: rows.get((c, k), d))
    monkeypatch.setattr(install_credentials, "install_workspace_id", lambda: None)
    monkeypatch.setattr(install_credentials, "_read", lambda find_row: dict(store["data"]))
    monkeypatch.setattr(config, "COHERE_API_KEY", None)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(rag_service, "_load_rag_settings", lambda force=False: {})
    install_credentials.forget()
    resolver.forget()
    yield SimpleNamespace(rows=rows, store=store)
    install_credentials.forget()
    resolver.forget()


# --------------------------------------------------------------------------- the switch


def test_reranking_is_on_when_no_row_holds_a_value(install):
    assert rerank_manager.reranking_on() is True
    assert rag_service.RAGConfig().enable_reranking is True


def test_the_embeddings_row_turns_reranking_off_and_a_rag_row_decides_nothing(install):
    install.rows[("rag", "rerank_enabled")] = "false"
    assert rerank_manager.reranking_on() is True

    install.rows[("embeddings", "rerank_enabled")] = "false"
    assert rerank_manager.reranking_on() is False
    assert rag_service.RAGConfig().enable_reranking is False
    assert rag_service.RAGConfig(enable_reranking=True).enable_reranking is True


def test_the_providers_list_follows_the_embeddings_switch(install, monkeypatch):
    monkeypatch.setattr(rerank_manager, "rerank_key", lambda: STORE_KEY)
    assert ai_providers._reranker(None, None) != {}

    install.rows[("embeddings", "rerank_enabled")] = "false"
    assert ai_providers._reranker(None, None) == {}


# --------------------------------------------------------------------------- the key


def test_the_key_is_read_from_the_store_then_the_kept_row_then_the_environment(install, monkeypatch):
    assert rerank_manager.rerank_key() is None

    monkeypatch.setattr(config, "COHERE_API_KEY", ENV_KEY)
    assert rerank_manager.rerank_key() == ENV_KEY

    install.rows[("backend_api_keys", "cohere_api_key")] = ROW_KEY
    assert rerank_manager.rerank_key() == ROW_KEY

    install.store["data"] = {"api_key": STORE_KEY}
    install_credentials.forget()
    assert rerank_manager.rerank_key() == STORE_KEY


def _cohere(seen: list):
    """A Cohere that records the key each call carries and ranks the second document first."""
    def handler(request):
        seen.append((request.headers["Authorization"], request.read()))
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.9},
                                                     {"index": 0, "relevance_score": 0.1}]})
    return handler


def test_a_key_saved_after_start_is_used_without_a_restart(install, monkeypatch):
    seen: list = []
    real_client = httpx.AsyncClient
    monkeypatch.setattr(rerank_manager.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(_cohere(seen)), **kw))
    reranker = rerank_manager.RerankManager()
    assert reranker.is_available() is False

    install.store["data"] = {"api_key": SAVED_KEY}
    install_credentials.forget()  # what saving the install's key does
    assert reranker.is_available() is True
    out = asyncio.run(reranker.rerank("q", ["a", "b"], top_n=2))

    assert [r.index for r in out] == [1, 0]
    assert seen[0][0] == f"Bearer {SAVED_KEY}"


def test_the_rerank_model_is_read_on_every_call(install):
    reranker = rerank_manager.RerankManager()
    assert reranker.model == config.RAG_RERANK_MODEL

    install.rows[("embeddings", "rerank_model")] = "rerank-multilingual-v3.0"
    assert reranker.model == "rerank-multilingual-v3.0"


# --------------------------------------------------------------------------- RAG reads by category


class _Recording:
    """A session that records the clauses each query is filtered by, and holds no row."""

    def __init__(self):
        self.clauses: list = []

    def query(self, *_entities):
        return self

    def filter(self, *clauses):
        self.clauses.extend(str(c.compile(compile_kwargs={"literal_binds": True})) for c in clauses)
        return self

    def all(self):
        return []

    def close(self):
        pass


def test_rag_settings_are_read_in_the_embeddings_category_only(monkeypatch):
    session = _Recording()
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: session)

    rag_service.reset_rag_settings_cache()
    try:
        assert rag_service._load_rag_settings() == {}
    finally:
        rag_service.reset_rag_settings_cache()

    categories = [clause for clause in session.clauses if "category" in clause]
    assert categories == ["system_settings.category = 'embeddings'"]


def test_importing_the_rag_config_reads_no_setting(monkeypatch):
    opened = []
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: opened.append(1) or _Recording())
    importlib.reload(rag_config)
    assert opened == []


def test_with_no_row_the_context_budget_is_the_rag_default(install):
    assert rag_config.CONTEXT_TOKEN_BUDGET == 8000
    assert rag_service.RAGConfig().max_tokens == rag_config.CONTEXT_TOKEN_BUDGET
