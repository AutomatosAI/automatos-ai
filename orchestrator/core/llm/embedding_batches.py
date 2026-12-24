"""Many texts in few requests, for the embedding providers with no batch call of their own.

OpenRouter, Azure and Bedrock have ``generate_embeddings_batch``. ``batch_call(provider)`` gives the
rest theirs, for ``EmbeddingManager.generate_embeddings_batch``:

* **OpenAI-style servers** (OpenAI, and your own model server) take a list of texts:
  ``EMBEDDING_BATCH_SIZE`` texts go in one request, with one usage row for it. Your own model server
  gets one such request at a time: it is one machine, and a list is already up to a batch of its work.
  A list the server refuses, or answers badly, is sent one text at a time, as every text was before.
* **The model in this process** encodes the whole list in one call on a worker thread.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, List, Optional

from config import config

from .clients.base import EmbeddingProvider, run_blocking
from .clients.embedding_usage import record_embedding_usage
from .clients.huggingface_embedding import HuggingFaceLocalEmbeddingProvider
from .clients.openai_embedding import OpenAIEmbeddingProvider

logger = logging.getLogger(__name__)

Vectors = List[List[float]]
BatchCall = Callable[[List[str], int], Awaitable[Vectors]]

MAX_TEXT_CHARS = 8000  # what OpenAIEmbeddingProvider cuts one text to
OWN_SERVER_REQUESTS = 1  # list requests at a time to your own model server


class BadBatchAnswer(ValueError):
    """The server did not answer with one vector for each text it was sent."""


def batch_call(provider: Any) -> Optional[BatchCall]:
    """How ``provider`` embeds many texts at once, called with (texts, requests at a time); None when it
    has only its one-text call."""
    own = getattr(provider, "generate_embeddings_batch", None)
    if own is not None:
        return own
    if isinstance(provider, OpenAIEmbeddingProvider):
        return _OpenAIBatches(provider).embed
    if isinstance(provider, HuggingFaceLocalEmbeddingProvider):
        return _LocalBatches(provider).embed
    return None


class _LocalBatches:
    """The in-process model: one ``encode`` for the whole list (it batches on its own)."""

    def __init__(self, provider: HuggingFaceLocalEmbeddingProvider) -> None:
        self._provider = provider

    async def embed(self, texts: List[str], _max_concurrent: int) -> Vectors:
        if not texts:
            return []
        if self._provider.client is None:
            raise ValueError("HuggingFace model not initialized")
        return (await run_blocking(self._provider.client.encode, list(texts))).tolist()


class _OpenAIBatches:
    """An OpenAI-style server: the texts in lists of ``EMBEDDING_BATCH_SIZE``."""

    def __init__(self, provider: OpenAIEmbeddingProvider) -> None:
        self._provider = provider
        self._on_own_server = provider.config.provider == EmbeddingProvider.OWN_SERVER
        self._takes_lists = True  # false once this server refused one, for the rest of the call

    async def embed(self, texts: List[str], max_concurrent: int) -> Vectors:
        size = config.EMBEDDING_BATCH_SIZE
        parts = [texts[start:start + size] for start in range(0, len(texts), size)]
        lists = asyncio.Semaphore(OWN_SERVER_REQUESTS if self._on_own_server else max_concurrent)
        singles = asyncio.Semaphore(max_concurrent)
        done = await asyncio.gather(*(self._part(part, lists, singles) for part in parts))
        logger.info("Batch embedded %d texts in %d parts (%s)", len(texts), len(parts), self._provider.config.model)
        return [vector for vectors in done for vector in vectors]

    async def _part(self, part: List[str], lists: asyncio.Semaphore, singles: asyncio.Semaphore) -> Vectors:
        """One part's vectors, in the order of its texts."""
        async with lists:
            vectors = await self._as_a_list(part)
        if vectors is not None:
            return [self._provider._declared(vector) for vector in vectors]

        async def one(text: str) -> List[float]:
            async with singles:
                return await self._provider.generate_embedding(text)

        return list(await asyncio.gather(*(one(text) for text in part)))

    async def _as_a_list(self, part: List[str]) -> Optional[Vectors]:
        """The part's vectors from one request, or None when it has to go one text at a time: a single
        text, no client (the one-text call says why), or a server that does not take this list."""
        client = self._provider.client
        if len(part) == 1 or client is None or not self._takes_lists:
            return None
        sent = [text[:MAX_TEXT_CHARS] for text in part]
        started = time.monotonic()
        try:
            response = await client.embeddings.create(model=self._provider.config.model, input=sent)
            vectors = _in_order(response, len(sent))
        except Exception:  # noqa: BLE001 — logged; each text is then asked for alone and raises its own error
            self._takes_lists = False
            logger.exception("%d texts in one embedding request to %s failed after %.1fs; asking for one text "
                             "at a time", len(sent), self._provider.config.model, time.monotonic() - started)
            return None
        booked = EmbeddingProvider.OWN_SERVER if self._on_own_server else EmbeddingProvider.OPENAI
        record_embedding_usage(booked.value, self._provider.config.model, response, sent, started)
        return vectors


def _in_order(response: Any, count: int) -> Vectors:
    """The answer's vectors in the order the texts were sent, which each item's ``index`` gives."""
    items = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in items] != list(range(count)):
        raise BadBatchAnswer(f"{len(items)} vectors came back for {count} texts, or not one for each")
    return [item.embedding for item in items]


__all__ = ["BadBatchAnswer", "BatchCall", "MAX_TEXT_CHARS", "batch_call"]
