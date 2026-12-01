"""Shared set-up for the PRD-285 US-203 tests (``test_prd285_w2_where_calls_go.py`` and
``test_prd285_w2_defaults_unchanged.py``): an install whose settings are given.

``an_install(monkeypatch, rows, keyed)`` fakes what every caller of "where model calls go" reads:
the system settings rows (``core.llm.manager.get_system_setting``, which the config properties, the
decision engine's dials and the embedding settings all read), the keys each provider holds, no
install lock, no environment override, a fresh decision engine and a fresh reranker. With no rows
it is an install where nothing is set. Nothing reaches the network or a database.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

from config import config
from core.llm import output_budget, rerank_manager, vendor_fit, workspace_keys
from core.llm import manager as llm_manager
from core.llm.decisions import engine as decisions

# Environment names the callers read through config properties at call time.
CALLER_ENV = ("MEMORY_DISTILL_PROVIDER", "MEMORY_DISTILL_MODEL", "BLOG_COVER_PROVIDER", "BLOG_COVER_MODEL",
              "RAG_RERANK_MODEL")


def _no_database():
    raise RuntimeError("no database in this test")


def an_install(monkeypatch, rows: Dict[Tuple[str, str], str], keyed: Iterable[str] = ()) -> None:
    keyed = frozenset(keyed)
    for name in CALLER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(output_budget, "manager_budgets", lambda *a, **k: (None, None))
    monkeypatch.setattr(workspace_keys, "get_platform_workspace_key", lambda provider: None)
    monkeypatch.setattr(vendor_fit, "env_api_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "env_api_key", lambda provider: None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: rows.get((c, k), d))
    monkeypatch.setattr(llm_manager, "get_credential_data",
                        lambda provider, environment=None, service_name="orchestrator":
                        {"api_key": f"{provider}-example"} if provider in keyed else {})
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", None)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", None)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "COHERE_API_KEY", None)
    monkeypatch.setattr("core.database.database.SessionLocal", _no_database)
    engine = decisions.DecisionEngine(settings_reader=lambda c, k, d: rows.get((c, k)))
    monkeypatch.setattr(decisions, "get_decision_engine", lambda: engine)
    reranker = rerank_manager.RerankManager()
    monkeypatch.setattr(rerank_manager, "get_rerank_manager", lambda: reranker)
    vendor_fit._warn_once.cache_clear()
