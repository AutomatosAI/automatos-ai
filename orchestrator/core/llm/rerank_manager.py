"""
Rerank Manager - Cohere Rerank API Integration
===============================================

Singleton manager for document reranking using Cohere's Rerank API.
Uses httpx (already in requirements) — no cohere SDK dependency.

Graceful degradation: if no API key configured, returns documents unchanged.

Where reranking reads its settings (PRD-293 D14):

* **The switch** (``reranking_on``): ``embeddings.rerank_enabled``, read through the settings resolver; on
  when no row holds a value.
* **The key** (``rerank_key``): the install's Cohere key in the install key store
  (``core.llm.install_credentials``, saved by ``PUT /api/keys/platform``); else the
  ``backend_api_keys.cohere_api_key`` row an upgrade kept (``prd293_w2_rerank_key_20261205`` moves it to
  the store when it can); else ``COHERE_API_KEY``. Read on every call: the store caches it and a save
  clears that cache (``install_credentials.forget``), so a saved key applies without a restart.
* **The model** (``RerankManager.model``): ``embeddings.rerank_model``, else ``RAG_RERANK_MODEL``, read on
  every call.
"""

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx

from config import config

logger = logging.getLogger(__name__)

COHERE_RERANK_URL = config.COHERE_RERANK_URL
COHERE_DOC_CHAR_LIMIT = 4096
CLIENT_TIMEOUT_SECONDS = 30.0

RERANK_PROVIDER = "cohere"
SETTINGS_CATEGORY = "embeddings"
SWITCH_KEY = "rerank_enabled"
MODEL_KEY = "rerank_model"
# The row an upgrade keeps when it cannot move the key to the install key store.
KEPT_KEY_CATEGORY = "backend_api_keys"
KEPT_KEY = "cohere_api_key"


@dataclass
class RerankResult:
    """Single reranked document result."""
    index: int
    relevance_score: float


def reranking_on() -> bool:
    """Whether retrieval reranks: ``embeddings.rerank_enabled`` through the settings resolver, on when no row
    holds a value."""
    from core.settings_register.resolver import setting_value

    return bool(setting_value(SETTINGS_CATEGORY, SWITCH_KEY, None, True))


def rerank_key() -> Optional[str]:
    """The key reranking calls Cohere with, or None: the install key store's Cohere key, else the
    ``backend_api_keys.cohere_api_key`` row, else ``COHERE_API_KEY``. Never logged."""
    from core.llm import install_credentials
    from core.llm import manager

    stored = install_credentials.install_key(RERANK_PROVIDER)
    if stored is not None:
        return stored[1]
    kept = manager.get_system_setting(KEPT_KEY_CATEGORY, KEPT_KEY)
    if kept and str(kept).strip():
        return str(kept)
    return config.COHERE_API_KEY or None


def rerank_model() -> str:
    """The rerank model calls go to: ``embeddings.rerank_model``, else ``RAG_RERANK_MODEL``."""
    from core.settings_register.resolver import setting_value

    return str(setting_value(SETTINGS_CATEGORY, MODEL_KEY, None, config.RAG_RERANK_MODEL))


def _identity(document_count: int, top_n: int) -> List[RerankResult]:
    """The input order, unscored: what a rerank that cannot run answers."""
    return [RerankResult(index=i, relevance_score=0.0) for i in range(min(top_n, document_count))]


class RerankManager:
    """Singleton reranker using Cohere Rerank API."""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def model(self) -> str:
        """The rerank model calls go to (PRD-285 US-203 reads it for "where model calls go")."""
        return rerank_model()

    def is_available(self) -> bool:
        """Check if reranking is available (API key configured and allowed by install policy)."""
        from core.llm.model_policy_install import check_install_provider

        allowed, _reason = check_install_provider(RERANK_PROVIDER)
        if not allowed:
            return False
        return bool(rerank_key())

    def _get_client(self) -> httpx.AsyncClient:
        # httpx binds a client's connection pool to the loop its connections
        # open on. This singleton outlives request loops (thread bridges,
        # per-run asyncio.run callers), so a process-wide cached client raises
        # "Event loop is closed" for every caller on a later loop — silently
        # degrading rerank to identity order. Rebind per running loop instead;
        # a client stranded on a dead loop can't be awaited closed from here,
        # so its reference is dropped for GC to reclaim.
        loop = asyncio.get_running_loop()
        if (
            self._client is None
            or self._client.is_closed
            or self._client_loop is not loop
        ):
            self._client = httpx.AsyncClient(timeout=CLIENT_TIMEOUT_SECONDS)
            self._client_loop = loop
        return self._client

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 10,
    ) -> List[RerankResult]:
        """
        Rerank documents using Cohere Rerank API.

        Returns List[RerankResult] sorted by relevance descending.
        If unavailable, returns identity ordering (original indices).
        """
        from core.llm.model_policy_install import check_install_provider

        allowed, reason = check_install_provider(RERANK_PROVIDER)
        if not allowed:
            logger.info("RerankManager disabled under active install model policy: %s", reason)
            return _identity(len(documents), top_n)
        api_key = rerank_key()
        if not api_key or not documents:
            return _identity(len(documents), top_n)

        model = rerank_model()
        started = time.monotonic()
        try:
            data = await self._post(api_key, model, query, documents, top_n)
            self._record_usage(model, data, len(documents), started)
            results = sorted(
                (RerankResult(index=item["index"], relevance_score=item["relevance_score"])
                 for item in data.get("results", [])),
                key=lambda r: r.relevance_score, reverse=True,
            )
        except httpx.HTTPStatusError as e:
            logger.warning(f"Cohere rerank API error: {e.response.status_code} {e.response.text[:200]}")
            self._record_usage(model, None, len(documents), started, error=f"HTTP {e.response.status_code}")
            return _identity(len(documents), top_n)
        except Exception:
            logger.exception("Reranking failed; the documents keep their order")
            return _identity(len(documents), top_n)
        logger.info(f"Reranked {len(documents)} candidates via Cohere {model}, returning top {len(results)}")
        return results

    async def _post(self, api_key: str, model: str, query: str, documents: List[str], top_n: int) -> dict:
        """One call to Cohere's rerank API, each document cut to Cohere's limit; its JSON answer."""
        truncated_docs = [doc[:COHERE_DOC_CHAR_LIMIT] for doc in documents]
        response = await self._get_client().post(
            COHERE_RERANK_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "query": query,
                "documents": truncated_docs,
                "top_n": min(top_n, len(truncated_docs)),
            },
        )
        response.raise_for_status()
        return response.json()

    def _record_usage(
        self, model: str, data: Optional[dict], document_count: int, started: float, error: Optional[str] = None,
    ) -> None:
        """Book the call in ``llm_usage`` (2026-09-09 analytics). Cohere reports
        ``meta.billed_units.search_units``; one query over ≤100 documents is one
        unit, so a missing meta still books the units the request implies."""
        try:
            from core.llm.usage_tracker import STATUS_ERROR, STATUS_SUCCESS, UsageTracker

            units = 0
            if isinstance(data, dict):
                units = int(((data.get("meta") or {}).get("billed_units") or {}).get("search_units") or 0)
            if units <= 0 and error is None:
                units = max(1, -(-document_count // 100))
            UsageTracker.track_rerank(
                provider=RERANK_PROVIDER,
                model_id=model,
                search_units=units,
                usd_per_1k_units=float(config.COHERE_RERANK_USD_PER_1K_SEARCHES),
                latency_ms=int((time.monotonic() - started) * 1000),
                status=STATUS_ERROR if error else STATUS_SUCCESS,
                error_message=error,
            )
        except Exception as exc:  # noqa: BLE001 — never fail a rerank over its receipt
            logger.debug("rerank usage not recorded: %s", exc)


# Thread-safe singleton
_rerank_lock = threading.Lock()
_rerank_manager: Optional[RerankManager] = None


def get_rerank_manager() -> RerankManager:
    """Get or create the singleton RerankManager."""
    global _rerank_manager

    if _rerank_manager is not None:
        return _rerank_manager

    with _rerank_lock:
        if _rerank_manager is None:
            _rerank_manager = RerankManager()
            logger.info("RerankManager singleton initialized")

    return _rerank_manager
