"""Bulk embedding sends lists of texts, on the providers that had only a one-text call.

OpenAI and your own model server got one request per text, so a document of 500 chunks was 500
calls. Pinned here: the texts go in lists of ``EMBEDDING_BATCH_SIZE``, the vectors come back in the
order of the texts, one usage row is booked per request, your own server gets one list at a time and
its declared size is still checked, a server that takes no lists is asked one text at a time, and the
in-process model encodes the whole list once. Pure: the clients are fakes.
"""
from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import numpy as np
import pytest

import core.llm.clients.openai_embedding as openai_embedding
from config import config
from core.llm import embedding_batches
from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider
from core.llm.clients.huggingface_embedding import HuggingFaceLocalEmbeddingProvider
from core.llm.embedding_manager import EmbeddingManager
from core.observability import genai

TEXTS = ["a", "bb", "ccc", "dddd", "eeeee"]
VECTORS = [[float(len(text)), 0.0] for text in TEXTS]


class _Server:
    """An OpenAI-style embeddings endpoint: a text's vector starts with its length."""

    def __init__(self, takes_lists=True, short=False, size=2):
        self.takes_lists, self.short, self.size = takes_lists, short, size
        self.asked, self.at_once, self.most_at_once = [], 0, 0
        self.embeddings = self

    async def create(self, *, model, input, **_bounds):
        self.asked.append(input)
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        await asyncio.sleep(0)
        self.at_once -= 1
        texts = [input] if isinstance(input, str) else input
        if not isinstance(input, str) and not self.takes_lists:
            raise RuntimeError("Error code: 422 - input must be a string")
        items = [SimpleNamespace(index=i, embedding=[float(len(t))] + [0.0] * (self.size - 1))
                 for i, t in enumerate(texts)]
        if self.short and len(items) > 1:
            items = items[:-1]
        return SimpleNamespace(data=items[::-1], usage=None)  # out of order: the index says which is which


@pytest.fixture
def booked(monkeypatch):
    rows = []

    def record(provider, model, _response, texts, _started):
        rows.append((provider, len(texts)))

    monkeypatch.setattr(embedding_batches, "record_embedding_usage", record)
    monkeypatch.setattr(openai_embedding, "record_embedding_usage", record)
    monkeypatch.setattr(config, "EMBEDDING_BATCH_SIZE", 2)
    return rows


def _manager(server, provider=EmbeddingProvider.OPENAI) -> EmbeddingManager:
    made = object.__new__(openai_embedding.OpenAIEmbeddingProvider)
    made.config = EmbeddingConfig(provider=provider, model="embedder", dimension=2)
    made.client = server
    manager = EmbeddingManager()
    manager.provider, manager._provider_loaded = made, True
    return manager


def _embed(manager, texts=TEXTS):
    return asyncio.run(manager.generate_embeddings_batch(texts))


def test_the_texts_go_in_lists_and_come_back_in_order(booked):
    server = _Server()

    assert _embed(_manager(server)) == VECTORS
    assert sorted(server.asked, key=str) == sorted([["a", "bb"], ["ccc", "dddd"], "eeeee"], key=str)
    assert sorted(booked) == [("openai", 1), ("openai", 2), ("openai", 2)]


def test_no_texts_are_no_requests(booked):
    server = _Server()

    assert _embed(_manager(server), []) == [] and server.asked == []


def test_a_long_text_is_cut_as_the_one_text_call_cuts_it(booked):
    server = _Server()

    _embed(_manager(server), ["x" * (embedding_batches.MAX_TEXT_CHARS + 5), "y"])

    assert [len(text) for text in server.asked[0]] == [embedding_batches.MAX_TEXT_CHARS, 1]


def test_your_own_server_gets_one_list_at_a_time_and_its_usage_is_booked_as_its_own(booked):
    server = _Server()

    assert _embed(_manager(server, EmbeddingProvider.OWN_SERVER), TEXTS[:4]) == VECTORS[:4]
    assert server.most_at_once == 1
    assert booked == [("own_server", 2), ("own_server", 2)]


def test_a_vector_of_another_size_than_declared_is_refused(booked):
    with pytest.raises(ValueError, match="OWN_MODEL_EMBEDDING_DIMENSION is 2"):
        _embed(_manager(_Server(size=3), EmbeddingProvider.OWN_SERVER))


def test_a_server_that_takes_no_lists_is_asked_one_text_at_a_time(booked):
    server = _Server(takes_lists=False)

    assert _embed(_manager(server, EmbeddingProvider.OWN_SERVER)) == VECTORS
    assert [asked for asked in server.asked if isinstance(asked, list)] == [["a", "bb"]], "asked with a list once"
    assert sorted(asked for asked in server.asked if isinstance(asked, str)) == sorted(TEXTS)


def test_an_answer_with_a_vector_missing_is_not_used(booked):
    server = _Server(short=True)

    assert _embed(_manager(server), TEXTS[:2]) == VECTORS[:2]
    assert server.asked[0] == ["a", "bb"] and sorted(server.asked[1:]) == ["a", "bb"]


def test_the_model_in_this_process_encodes_the_list_once():
    encoded = []

    def encode(texts):
        encoded.append(texts)
        return np.array([[float(len(text)), 0.0] for text in texts])

    made = object.__new__(HuggingFaceLocalEmbeddingProvider)
    made.client = SimpleNamespace(encode=encode)
    manager = EmbeddingManager()
    manager.provider, manager._provider_loaded = made, True

    assert _embed(manager) == VECTORS and encoded == [TEXTS]


def test_a_bulk_call_is_one_span(booked, monkeypatch):
    spans = []

    @contextlib.contextmanager
    def span(manager):
        spans.append(manager.provider.config.model)
        yield None, {}

    monkeypatch.setattr(genai, "tracing_enabled", lambda: True)
    monkeypatch.setattr(genai, "_embedding_span", span)

    assert _embed(_manager(_Server())) == VECTORS and spans == ["embedder"]


def test_a_provider_with_a_batch_call_of_its_own_keeps_it():
    async def own(texts, _max_concurrent):
        return [[1.0] for _ in texts]

    assert embedding_batches.batch_call(SimpleNamespace(generate_embeddings_batch=own)) is own
    assert embedding_batches.batch_call(SimpleNamespace()) is None
