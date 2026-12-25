"""A document whose chunks cannot be embedded: a refused key or an account without credit costs one request, since
each chunk alone would be refused too. A failure that may get better (a rate limit) is tried once more, chunk by chunk."""
from __future__ import annotations

import asyncio

import pytest

import core.cache
from modules.rag.ingestion.manager import DocumentChunk, DocumentManager

CHUNKS = [DocumentChunk(document_id=0, chunk_index=n, content=f"Chunk {n}", metadata={}) for n in range(3)]


class _Refused(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status_code = status


class _EmptyCache:
    def get_embeddings_batch(self, texts, model="default"):
        return dict.fromkeys(texts)

    def get_embedding(self, _text, model="default"):
        return None

    def set_embedding(self, _text, _vector, model="default"):
        pass


class _Embeddings:
    """An embedding manager whose list request fails with ``error``; it counts what it is asked."""

    def __init__(self, error: Exception):
        self.error, self.lists, self.singles = error, 0, 0

    async def ready(self):
        pass

    def space_key(self):
        return "a-space"

    def get_dimension(self):
        return 2

    async def generate_embeddings_batch(self, _texts, max_concurrent=5):
        self.lists += 1
        raise self.error

    async def generate_embedding(self, _text):
        self.singles += 1
        return [0.1, 0.2]


def _manager(monkeypatch, status: int) -> DocumentManager:
    monkeypatch.setattr(core.cache, "get_cache_service", _EmptyCache)
    manager = DocumentManager.__new__(DocumentManager)
    manager.embedding_manager = _Embeddings(_Refused(status))
    return manager


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_refused_key_or_account_is_asked_once(monkeypatch, status):
    manager = _manager(monkeypatch, status)
    with pytest.raises(_Refused):
        asyncio.run(manager._embedded(CHUNKS))
    assert (manager.embedding_manager.lists, manager.embedding_manager.singles) == (1, 0)


def test_a_rate_limit_is_tried_once_more_chunk_by_chunk(monkeypatch):
    manager = _manager(monkeypatch, 429)
    embedded = asyncio.run(manager._embedded(CHUNKS))
    assert [chunk.embedding for chunk in embedded] == [[0.1, 0.2]] * len(CHUNKS)
    assert (manager.embedding_manager.lists, manager.embedding_manager.singles) == (1, len(CHUNKS))
