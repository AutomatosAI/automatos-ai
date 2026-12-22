"""
Azure OpenAI (Microsoft Foundry) Embedding Provider
===================================================

#1174: calls Foundry's v1 route (``<resource>/openai/v1/``) with the plain
OpenAI client and no ``api-version``, reusing ``azure_v1.v1_base_url`` and
Entra ID / AKS Workload Identity (``core.azure_identity.foundry_token_provider``).

Uses the synchronous ``OpenAI`` client (matching ``AzureProvider``) so both
the synchronous Entra token callable and ``byok_endpoint.pinned_kwargs`` work
natively, and runs async calls off the event loop via ``run_blocking``.
``model`` is the Foundry deployment name (``EMBEDDING_MODEL``).
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from config import config
from .azure_v1 import v1_base_url
from .base import BaseEmbeddingProvider, EmbeddingConfig, run_blocking
from .embedding_bounds import client_kwargs as bounded_client_kwargs, single_text_timeout, timeout_note
from .embedding_usage import record_embedding_usage
from .openai_embedding import openai_model_dimension

try:
    from openai import APITimeoutError, BadRequestError, OpenAI
except ImportError:
    APITimeoutError, BadRequestError, OpenAI = TimeoutError, None, None

logger = logging.getLogger(__name__)

PROVIDER = "azure"
MAX_INPUT_CHARS = 8000
NOT_CONFIGURED = (
    "Azure OpenAI embeddings not configured. Configure AZURE_OPENAI_ENDPOINT with "
    "AZURE_OPENAI_API_KEY, or enable AZURE_USE_WORKLOAD_IDENTITY with AZURE_OPENAI_ENDPOINT."
)
MODEL_REQUIRED = "Azure OpenAI embedding model (deployment name) is required. Set EMBEDDING_MODEL."
INVALID_ENDPOINT = "The Azure endpoint must be a valid URL such as https://<resource>.openai.azure.com"
CREDENTIAL_IN_ENDPOINT = "Azure endpoint URL must not contain credentials"


def _request_dimensions(model: Optional[str], dimension: Optional[int]) -> Optional[int]:
    """The ``dimensions`` parameter to send, or None when unsupported or above model max."""
    if not dimension or dimension <= 0 or "ada-002" in (model or "").lower():
        return None
    native = openai_model_dimension((model or "").lower())
    return None if (native is not None and dimension > native) else int(dimension)


def _safe_v1_base_url(endpoint: str) -> str:
    """Validate URL syntax and reject embedded credentials before calling ``v1_base_url``."""
    raw = (endpoint or "").strip()
    candidate = raw if (not raw or "://" in raw) else f"https://{raw}"
    try:
        parts = urlsplit(candidate)
    except ValueError:
        raise ValueError(INVALID_ENDPOINT) from None
    if "@" in parts.netloc:
        raise ValueError(CREDENTIAL_IN_ENDPOINT)
    return v1_base_url(raw)


def _is_batch_shape_error(exc: Exception) -> bool:
    """True only for batch-shape rejections that warrant individual single-text fallback."""
    if isinstance(exc, ValueError):
        return True
    if BadRequestError is not None and isinstance(exc, BadRequestError):
        return True
    return getattr(exc, "status_code", None) == 400


def _ordered_embeddings(response: Any, texts: List[str], single: bool) -> List[List[float]]:
    """Extract embedding vectors with empty, bounds, and duplicate index validation."""
    data = getattr(response, "data", None) or []
    if single:
        if not data:
            raise ValueError("Azure embedding response contained no data")
        return [data[0].embedding]
    ordered: List[Optional[List[float]]] = [None] * len(texts)
    for idx, item in enumerate(data):
        pos = item.index if getattr(item, "index", None) is not None else idx
        if not isinstance(pos, int) or isinstance(pos, bool) or not (0 <= pos < len(texts)):
            raise ValueError("Azure OpenAI returned an invalid embedding index.")
        if ordered[pos] is not None:
            raise ValueError("Azure OpenAI returned a duplicate embedding index.")
        ordered[pos] = item.embedding
    if any(vec is None for vec in ordered):
        raise ValueError("Azure OpenAI returned fewer embeddings than requested.")
    return [vec for vec in ordered if vec is not None]


def _resolve_client_args(cfg: EmbeddingConfig) -> Tuple[str, Any, bool, Dict[str, Any]]:
    """Resolve Foundry v1 URL, credential (Entra WI or API key), and OpenAI client kwargs."""
    from core.azure_identity import azure_workload_identity_enabled, foundry_token_provider
    from core.llm.byok_endpoint import pinned_kwargs
    from core.llm.providers import install_endpoint

    endpoint_from_key = bool(getattr(cfg, "endpoint_from_key", False))
    cfg_key = (cfg.api_key or "").strip()
    api_key = cfg_key if endpoint_from_key else (cfg_key or (config.AZURE_OPENAI_API_KEY or "").strip())
    endpoint = (cfg.base_url or config.AZURE_OPENAI_ENDPOINT or "").strip()
    base_url = _safe_v1_base_url(endpoint) if endpoint else ""
    install = install_endpoint(PROVIDER)
    on_install = bool(install) and bool(base_url) and base_url == v1_base_url(install) and not endpoint_from_key
    use_wi = on_install and bool(
        getattr(cfg, "workload_identity", False) or (not api_key and azure_workload_identity_enabled())
    )
    if not base_url or (not api_key and not use_wi):
        raise ValueError(NOT_CONFIGURED)

    auth_credential = foundry_token_provider() if use_wi else api_key
    bounds = bounded_client_kwargs()
    pinned = pinned_kwargs(endpoint_from_key, float(config.EMBEDDING_BATCH_TIMEOUT_S))
    return base_url, auth_credential, use_wi, {**bounds, **pinned}


class AzureEmbeddingProvider(BaseEmbeddingProvider):
    """Azure OpenAI (Microsoft Foundry) embeddings over the v1 route."""

    def _initialize_client(self) -> None:
        if OpenAI is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        if not (self.config.model or "").strip():
            raise ValueError(MODEL_REQUIRED)

        self.base_url, auth_credential, use_wi, client_kwargs = _resolve_client_args(self.config)
        self.client = OpenAI(api_key=auth_credential, base_url=self.base_url, **client_kwargs)
        auth_mode = "Entra Workload Identity" if use_wi else "API key"
        logger.info(
            "Initialized Azure OpenAI v1 embedding client at %s (%s) for deployment: %s (%sd)",
            self.base_url, auth_mode, self.config.model, self.get_dimension(),
        )

    def _truncate(self, text: str) -> str:
        if len(text) > MAX_INPUT_CHARS:
            logger.warning("Text truncated to %d characters for Azure embedding", MAX_INPUT_CHARS)
            return text[:MAX_INPUT_CHARS]
        return text

    def _create_kwargs(self, input_value: Any, *, single: bool) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"model": self.config.model, "input": input_value}
        dimensions = _request_dimensions(self.config.model, self.config.dimension)
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        if single:
            kwargs["timeout"] = single_text_timeout()
        return kwargs

    def _embed_sync(self, texts: List[str], single: bool) -> List[List[float]]:
        if self.client is None:
            raise ValueError(NOT_CONFIGURED)
        payload: Any = texts[0] if single else texts
        started = time.monotonic()
        try:
            response = self.client.embeddings.create(**self._create_kwargs(payload, single=single))
            record_embedding_usage(PROVIDER, self.config.model, response, texts, started)
            return _ordered_embeddings(response, texts, single)
        except APITimeoutError:
            logger.error("Azure embedding (%s) %s", self.config.model, timeout_note(started, single=single))
            raise
        except Exception as exc:
            logger.error("Azure embedding error (%s): %s", self.config.model, type(exc).__name__)
            raise

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate one embedding through the Azure v1 route (async)."""
        processed = self._truncate(text)
        return (await run_blocking(self._embed_sync, [processed], True))[0]

    def generate_embedding_sync(self, text: str) -> List[float]:
        """Generate one embedding through the Azure v1 route (synchronous)."""
        return self._embed_sync([self._truncate(text)], True)[0]

    async def generate_embeddings_batch(
        self, texts: List[str], max_concurrent: int = 5,
    ) -> List[List[float]]:
        """Generate embeddings for multiple texts, falling back only on batch-shape errors."""
        if not texts:
            return []
        processed = [self._truncate(t) for t in texts]
        try:
            vectors = await run_blocking(self._embed_sync, processed, False)
            logger.info("Batch embedded %d texts via Azure (%s)", len(texts), self.config.model)
            return vectors
        except Exception as exc:
            if len(processed) == 1 or not _is_batch_shape_error(exc):
                raise
            logger.warning(
                "Azure batch embedding failed (%s), falling back to parallel individual calls",
                type(exc).__name__,
            )

        semaphore = asyncio.Semaphore(max(1, max_concurrent))
        results: List[Optional[List[float]]] = [None] * len(processed)

        async def embed_one(idx: int, text: str) -> None:
            async with semaphore:
                results[idx] = (await run_blocking(self._embed_sync, [text], True))[0]

        await asyncio.gather(*(embed_one(i, t) for i, t in enumerate(processed)))
        return [vec for vec in results if vec is not None]

    def get_dimension(self) -> int:
        """Return requested dimension when sent, else known model size or configured size."""
        requested = _request_dimensions(self.config.model, self.config.dimension)
        if requested is not None:
            return requested
        return openai_model_dimension(self.config.model) or self.config.dimension


__all__ = ["AzureEmbeddingProvider", "CREDENTIAL_IN_ENDPOINT", "INVALID_ENDPOINT", "NOT_CONFIGURED", "PROVIDER"]
