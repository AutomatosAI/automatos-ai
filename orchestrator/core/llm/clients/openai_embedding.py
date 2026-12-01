"""
OpenAI Embedding Provider Implementation
========================================

OpenAI embedding models provider (extends OpenAI client).
"""

import logging
import time
from typing import List, Optional

from config import config
from .embedding_bounds import client_kwargs as bounded_client_kwargs, single_text_timeout, timeout_note
from .embedding_usage import record_embedding_usage
from .base import BaseEmbeddingProvider, EmbeddingConfig, EmbeddingProvider

try:
    from openai import APITimeoutError, AsyncOpenAI
except ImportError:
    APITimeoutError, AsyncOpenAI = TimeoutError, None

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider implementation.

    It also serves embeddings on your own model server (``EmbeddingProvider.OWN_SERVER``, PRD-285
    §5.10): there the client is built only at the address and with the key it was given, its usage is
    booked as ``own_server`` (free), and its vectors must be the declared size."""

    @property
    def _on_own_server(self) -> bool:
        return self.config.provider == EmbeddingProvider.OWN_SERVER

    def _initialize_client(self):
        if AsyncOpenAI is None:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        if self._on_own_server:
            self._initialize_own_server_client()
            return

        api_key = self.config.api_key or config.OPENAI_API_KEY
        
        if not api_key:
            logger.warning(
                "OpenAI API key not configured. "
                "Embedding features will fail until key is added."
            )
            self.client = None
        else:
            client_kwargs = {"api_key": api_key, **bounded_client_kwargs()}
            if self.config.base_url:
                client_kwargs["base_url"] = self.config.base_url
            
            self.client = AsyncOpenAI(**client_kwargs)
            logger.info(
                f"Initialized OpenAI embedding client with model: {self.config.model} "
                f"({self.config.dimension}d)"
            )

    def _initialize_own_server_client(self) -> None:
        """Your own model server's client: at ``config.base_url`` only (never the SDK's default address)
        and with ``config.api_key`` only (never ``OPENAI_API_KEY``); the placeholder when it has none."""
        from core.llm.own_server_embeddings import NO_ADDRESS
        from core.llm.providers import NO_KEY_PLACEHOLDER

        base_url = (self.config.base_url or "").strip()
        if not base_url:
            raise ValueError(f"Embeddings cannot be built: {NO_ADDRESS}.")
        self.client = AsyncOpenAI(api_key=self.config.api_key or NO_KEY_PLACEHOLDER, base_url=base_url,
                                  **bounded_client_kwargs())
        logger.info("Initialized the embedding client for your own model server with model: %s (%sd)",
                    self.config.model, self.config.dimension)

    def _declared(self, vector: List[float]) -> List[float]:
        """On your own model server, a vector of another length than the declared size is refused, so
        nothing of the wrong size reaches an index. Any other provider's vector is returned as it came."""
        if self._on_own_server and len(vector) != self.config.dimension:
            raise ValueError(
                f"Your own model server returned a vector of {len(vector)} dimensions for '{self.config.model}', "
                f"and OWN_MODEL_EMBEDDING_DIMENSION is {self.config.dimension}. Set it to the model's real size."
            )
        return vector

    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding using OpenAI API"""
        if self.client is None:
            raise ValueError(
                "OpenAI API key not configured. Cannot generate embedding. "
                "Please configure embedding provider in Settings > General"
            )
        
        try:
            # Truncate text if too long
            max_length = 8000  # OpenAI limit
            if len(text) > max_length:
                text = text[:max_length]
                logger.warning(f"Text truncated to {max_length} characters for embedding")
            
            started = time.monotonic()
            response = await self.client.embeddings.create(
                model=self.config.model,
                input=text,
                timeout=single_text_timeout(),
            )
            usage_provider = EmbeddingProvider.OWN_SERVER.value if self._on_own_server else "openai"
            record_embedding_usage(usage_provider, self.config.model, response, [text], started)

            return self._declared(response.data[0].embedding)

        except APITimeoutError:
            logger.error("OpenAI embedding (%s) %s", self.config.model, timeout_note(started, single=True))
            raise
        except Exception as e:
            logger.error(f"OpenAI embedding error: {e}")
            raise
    
    def get_dimension(self) -> int:
        """Return embedding dimension based on model, else the configured one. On your own model server,
        always the declared one: a name there is the server's own, so it says nothing of the size."""
        if self._on_own_server:
            return self.config.dimension
        return openai_model_dimension(self.config.model) or self.config.dimension


def openai_model_dimension(model: Optional[str]) -> Optional[int]:
    """The dimensions an OpenAI embedding model produces, when known (None otherwise).
    The start-up size check reads it too (PRD-278 US-502)."""
    name = model or ""
    if "3-large" in name:
        return 3072
    if "3-small" in name or "ada-002" in name:
        return 1536
    return None
