"""
OpenRouter Embedding Provider Implementation
=============================================

Routes embedding requests through OpenRouter's unified API,
supporting 20+ embedding models from multiple providers.
Uses OpenAI-compatible API at https://openrouter.ai/api/v1/embeddings

Features:
- A whole batch in one request, or one text at a time when the list is refused
- Automatic text truncation based on model context length
- All top MTEB models accessible via single API key
"""

import logging
import time
from typing import Any, List

from config import config
from .embedding_bounds import client_kwargs, single_text_timeout, timeout_note
from .embedding_fallback import embed_each, is_batch_shape_error
from .embedding_usage import record_embedding_usage
from .base import BaseEmbeddingProvider

try:
    from openai import APITimeoutError, AsyncOpenAI
except ImportError:
    APITimeoutError, AsyncOpenAI = TimeoutError, None

logger = logging.getLogger(__name__)

# Model ID → (native_dimension, max_context_tokens)
# These are the NATIVE output dimensions — no truncation, full quality
OPENROUTER_EMBEDDING_MODELS = {
    # Top-tier (best quality/price)
    "qwen/qwen3-embedding-8b":        (4096, 32000),   # Matryoshka: supports 32-4096
    "qwen/qwen3-embedding-4b":        (2560, 32768),   # Matryoshka: supports 32-2560
    "google/gemini-embedding-001":     (3072, 20000),   # Fixed 3072
    # OpenAI
    "openai/text-embedding-3-large":   (3072, 8192),    # Matryoshka: supports 256-3072
    "openai/text-embedding-3-small":   (1536, 8192),    # Matryoshka: supports 256-1536
    "openai/text-embedding-ada-002":   (1536, 8192),    # Fixed 1536
    # Mistral
    "mistralai/mistral-embed-2312":    (1024, 8192),    # Fixed 1024
    "mistralai/codestral-embed-2505":  (1024, 8192),    # Fixed 1024
    # BAAI (open source)
    "baai/bge-m3":                     (1024, 8192),    # Fixed 1024
    "baai/bge-large-en-v1.5":         (1024, 512),      # Fixed 1024
    "baai/bge-base-en-v1.5":          (768,  512),      # Fixed 768
    # Intfloat / E5
    "intfloat/e5-large-v2":           (1024, 512),      # Fixed 1024
    "intfloat/e5-base-v2":            (768,  512),      # Fixed 768
    "intfloat/multilingual-e5-large": (1024, 512),      # Fixed 1024
    # Sentence Transformers
    "sentence-transformers/all-mpnet-base-v2":       (768, 512),
    "sentence-transformers/all-minilm-l6-v2":        (384, 512),
    "sentence-transformers/all-minilm-l12-v2":       (384, 512),
    "sentence-transformers/multi-qa-mpnet-base-dot-v1": (768, 512),
    "sentence-transformers/paraphrase-minilm-l6-v2": (384, 512),
    # GTE
    "thenlper/gte-large":             (1024, 512),
    "thenlper/gte-base":              (768,  512),
}


class OpenRouterEmbeddingProvider(BaseEmbeddingProvider):
    """
    OpenRouter embedding provider — routes through OpenRouter's unified API.

    Uses the OpenAI SDK pointed at https://openrouter.ai/api/v1
    Supports parallel batch embedding for fast document ingestion.
    """

    def _initialize_client(self):
        from core.llm.model_policy_install import enforce_install_embedding_model

        enforce_install_embedding_model("openrouter", self.config.model)
        if AsyncOpenAI is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")

        api_key = self.config.api_key or config.OPENROUTER_API_KEY
        self._api_key = api_key or None
        self._base_url = config.OPENROUTER_BASE_URL
        # AsyncOpenAI binds its httpx pool to the event loop it is created on.
        # The tool-router runs embedding coroutines in a fresh THREAD loop
        # (sync->async bridge); a main-loop-bound client used there retries for
        # ~18s. So build the client per loop: the primary loop reuses one, a
        # foreign loop gets a fresh ephemeral client bound to it.
        self._primary_loop = None
        self.client = None  # created lazily per loop via _client_for_loop()
        self._extra_body = self._provider_routing_extra_body()

        if not api_key:
            logger.warning(
                "OpenRouter API key not configured. "
                "Embedding features will fail until key is added."
            )
        else:
            model_info = OPENROUTER_EMBEDDING_MODELS.get(self.config.model, (4096, 8192))
            logger.info(
                f"Initialized OpenRouter embedding client — "
                f"model: {self.config.model}, dim: {self.config.dimension}, "
                f"max_ctx: {model_info[1]} tokens"
            )

    @staticmethod
    def _provider_routing_extra_body():
        """OpenRouter provider-routing preferences for embedding requests.

        OpenRouter's default routing is price-sorted, so the slowest upstream
        for a model can win ties — measured 37-67s/call on qwen3-embedding-8b
        (2026-07-09) while all three hosts showed ~100% uptime. sort=latency
        makes OpenRouter pick the fastest measured provider instead. Config
        empty string disables (None → field omitted from the request).
        """
        try:
            sort = (getattr(config, "OPENROUTER_EMBEDDING_PROVIDER_SORT", "") or "").strip()
        except Exception:
            sort = ""
        if not sort:
            return None
        return {"provider": {"sort": sort}}

    def _client_for_loop(self):
        """An AsyncOpenAI client bound to the CURRENT running event loop.

        Reusing one client across loops binds its httpx pool to a stale loop and
        makes calls retry for ~18s (the tool-router thread-bridge stall). The
        primary loop reuses a cached client; any other loop (e.g. the router's
        per-call thread loop) gets a fresh ephemeral one, GC'd with that loop.
        """
        if self._api_key is None:
            return None
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._primary_loop is None:
            self._primary_loop = loop
        if loop is self._primary_loop:
            if self.client is None:
                self.client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url, **client_kwargs())
            return self.client
        return AsyncOpenAI(api_key=self._api_key, base_url=self._base_url, **client_kwargs())

    def _max_chars(self) -> int:
        """How much of one text the model takes: about four characters a token."""
        return OPENROUTER_EMBEDDING_MODELS.get(self.config.model, (4096, 8192))[1] * 4

    def _sized(self, vector: List[float]) -> List[float]:
        """The vector at the configured dimension, when the model gives more."""
        return vector[:self.config.dimension] if len(vector) > self.config.dimension else vector

    def _log_failure(self, exc: Exception, started: float, *, single: bool) -> None:
        if isinstance(exc, APITimeoutError):
            logger.error("OpenRouter embedding (%s) %s", self.config.model, timeout_note(started, single=single))
            return
        # The error's repr: some HTTP errors (a 402 with the credits used up) have an empty str().
        logger.error("OpenRouter embedding error (%s, status=%s): %r",
                     self.config.model, getattr(exc, "status_code", "N/A"), exc)

    async def _embed_text(self, client: Any, text: str) -> List[float]:
        """One request for one text (already cut to the model's length)."""
        started = time.monotonic()
        try:
            response = await client.embeddings.create(
                model=self.config.model, input=text, extra_body=self._extra_body, timeout=single_text_timeout())
            record_embedding_usage("openrouter", self.config.model, response, [text], started)
            return self._sized(response.data[0].embedding)
        except Exception as exc:
            self._log_failure(exc, started, single=True)
            raise

    async def _embed_list(self, client: Any, texts: List[str]) -> List[List[float]]:
        """One request for all the texts, their vectors in the texts' order; a ``ValueError`` when the
        answer does not hold one for each."""
        started = time.monotonic()
        try:
            response = await client.embeddings.create(
                model=self.config.model, input=texts, extra_body=self._extra_body)
            record_embedding_usage("openrouter", self.config.model, response, texts, started)
            vectors = {at if item.index is None else item.index: self._sized(item.embedding)
                       for at, item in enumerate(response.data or [])}
            if sorted(vectors) != list(range(len(texts))):
                raise ValueError(f"OpenRouter did not answer one vector for each of {len(texts)} texts")
            return [vectors[at] for at in range(len(texts))]
        except Exception as exc:
            self._log_failure(exc, started, single=False)
            raise

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate a single embedding via OpenRouter API"""
        client = self._client_for_loop()
        if client is None:
            raise ValueError(
                "OpenRouter API key not configured. "
                "Set OPENROUTER_API_KEY or configure it in Settings → Models"
            )
        return await self._embed_text(client, text[:self._max_chars()])

    async def generate_embeddings_batch(
        self,
        texts: List[str],
        max_concurrent: int = 5
    ) -> List[List[float]]:
        """The texts' vectors, in the same order, from one request. When OpenRouter refuses the list
        itself (``embedding_fallback``) each text is asked for alone, at most ``max_concurrent`` at a
        time; any other failure (a dead key, no credit, a rate limit, a timeout) is raised."""
        client = self._client_for_loop()
        if client is None:
            raise ValueError("OpenRouter API key not configured.")
        if not texts:
            return []

        cut = [text[:self._max_chars()] for text in texts]
        try:
            vectors = await self._embed_list(client, cut)
        except Exception as exc:
            if len(cut) == 1 or not is_batch_shape_error(exc):
                raise
            logger.warning("OpenRouter did not take %d texts in one request; asking for one at a time", len(cut))
        else:
            logger.info("Batch embedded %d texts via OpenRouter (%s) in single request", len(cut), self.config.model)
            return vectors

        async def embed_one(text: str) -> List[float]:
            return await self._embed_text(client, text)

        return await embed_each(cut, embed_one, max_concurrent)

    def get_dimension(self) -> int:
        """Return configured embedding dimension"""
        return self.config.dimension
