"""
Rerank Manager - Cohere Rerank API Integration
===============================================

Singleton manager for document reranking using Cohere's Rerank API.
Uses httpx (already in requirements) — no cohere SDK dependency.

Graceful degradation: if no API key configured, returns documents unchanged.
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


@dataclass
class RerankResult:
    """Single reranked document result."""
    index: int
    relevance_score: float


class RerankManager:
    """Singleton reranker using Cohere Rerank API."""

    def __init__(self):
        self._api_key: Optional[str] = None
        # Model default lives in config (PRD-188 S1) — resolved at construction
        # (the singleton is lazy), never at module import.
        self._model: str = config.RAG_RERANK_MODEL
        self._loaded = False
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def _load_config(self):
        """Lazy-load API key and model from system_settings, fallback to env."""
        if self._loaded:
            return

        # Try system_settings first
        try:
            from core.database.database import SessionLocal
            from core.models.system_settings import SystemSetting

            db = SessionLocal()
            try:
                key_setting = db.query(SystemSetting).filter(
                    SystemSetting.key == "cohere_api_key"
                ).first()
                if key_setting and key_setting.value:
                    self._api_key = key_setting.value

                # PRD-197 S2: PRD-136 renamed the row to (embeddings,
                # rerank_model); the old key missed on every read, silently
                # pinning the model to config regardless of the admin's choice.
                model_setting = db.query(SystemSetting).filter(
                    SystemSetting.category == "embeddings",
                    SystemSetting.key == "rerank_model",
                ).first()
                if model_setting and model_setting.value:
                    self._model = model_setting.value
            finally:
                db.close()
        except Exception:
            pass

        # Env var fallback for API key
        if not self._api_key:
            self._api_key = config.COHERE_API_KEY

        self._loaded = True

        if self._api_key:
            logger.info(f"RerankManager configured: model={self._model}")
        else:
            logger.debug("RerankManager: no Cohere API key found, reranking disabled")

    @property
    def model(self) -> str:
        """The rerank model calls go to: ``embeddings.rerank_model``, else ``RAG_RERANK_MODEL``
        (PRD-285 US-203 reads it for "where model calls go")."""
        self._load_config()
        return self._model

    def is_available(self) -> bool:
        """Check if reranking is available (API key configured and allowed by install policy)."""
        from core.llm.model_policy_install import check_install_provider

        allowed, _reason = check_install_provider("cohere")
        if not allowed:
            return False
        self._load_config()
        return bool(self._api_key)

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
            self._client = httpx.AsyncClient(timeout=30.0)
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

        allowed, reason = check_install_provider("cohere")
        if not allowed:
            logger.info("RerankManager disabled under active install model policy: %s", reason)
            return [
                RerankResult(index=i, relevance_score=0.0)
                for i in range(min(top_n, len(documents)))
            ]
        self._load_config()

        if not self._api_key or not documents:
            return [
                RerankResult(index=i, relevance_score=0.0)
                for i in range(min(top_n, len(documents)))
            ]

        # Truncate docs to Cohere's per-doc limit
        truncated_docs = [doc[:COHERE_DOC_CHAR_LIMIT] for doc in documents]

        started = time.monotonic()
        try:
            client = self._get_client()
            response = await client.post(
                COHERE_RERANK_URL,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._model,
                    "query": query,
                    "documents": truncated_docs,
                    "top_n": min(top_n, len(truncated_docs)),
                },
            )
            response.raise_for_status()
            data = response.json()
            self._record_usage(data, len(documents), started)

            results = [
                RerankResult(
                    index=item["index"],
                    relevance_score=item["relevance_score"],
                )
                for item in data.get("results", [])
            ]
            results.sort(key=lambda r: r.relevance_score, reverse=True)

            logger.info(
                f"Reranked {len(documents)} candidates via Cohere {self._model}, "
                f"returning top {len(results)}"
            )
            return results

        except httpx.HTTPStatusError as e:
            logger.warning(f"Cohere rerank API error: {e.response.status_code} {e.response.text[:200]}")
            self._record_usage(None, len(documents), started, error=f"HTTP {e.response.status_code}")
            return [
                RerankResult(index=i, relevance_score=0.0)
                for i in range(min(top_n, len(documents)))
            ]
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
            return [
                RerankResult(index=i, relevance_score=0.0)
                for i in range(min(top_n, len(documents)))
            ]

    def _record_usage(self, data: Optional[dict], document_count: int, started: float, error: Optional[str] = None) -> None:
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
                provider="cohere",
                model_id=self._model,
                search_units=units,
                usd_per_1k_units=float(config.COHERE_RERANK_USD_PER_1K_SEARCHES),
                latency_ms=int((time.monotonic() - started) * 1000),
                status=STATUS_ERROR if error else STATUS_SUCCESS,
                error_message=error,
            )
        except Exception as exc:  # noqa: BLE001 — never fail a rerank over its receipt
            logger.debug("rerank usage not recorded: %s", exc)

    def reload_config(self):
        """Force reload configuration (e.g. after settings change)."""
        self._loaded = False
        self._load_config()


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
