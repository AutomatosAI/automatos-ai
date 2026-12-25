"""When a list of texts fails on OpenRouter, each text is asked for alone only if the list itself was
refused. A dead key, no credit, a rate limit and a timeout failed once more for every text before,
and the calls that were still waiting went out after the first had failed.

The SDK's client is a stand-in: no network.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider
from core.llm.clients.embedding_fallback import embed_each, is_batch_shape_error
from core.llm.clients.openrouter_embedding import OpenRouterEmbeddingProvider

TEXTS = ["a", "bb", "ccc", "dddd"]
REQUEST = httpx.Request("POST", "https://provider.example/v1/embeddings")


def _refused(status):
    return openai.APIStatusError("refused", response=httpx.Response(status, request=REQUEST), body=None)


class _Embeddings:
    """Answers a list with ``to_a_list`` (raised, or the vectors' order), one text with its length."""

    def __init__(self, to_a_list):
        self.to_a_list, self.lists, self.singles = to_a_list, 0, []

    async def create(self, *, input, **_kwargs):
        if not isinstance(input, list):
            self.singles.append(input)
            return NS(data=[NS(embedding=[float(len(input))], index=0)])
        self.lists += 1
        if isinstance(self.to_a_list, Exception):
            raise self.to_a_list
        return NS(data=[NS(embedding=[float(len(input[at]))], index=at) for at in self.to_a_list])


@pytest.fixture
def embedded(monkeypatch):
    monkeypatch.setattr("core.llm.clients.openrouter_embedding.record_embedding_usage", lambda *_a, **_k: None)

    def run(to_a_list, texts=TEXTS):
        provider = OpenRouterEmbeddingProvider(EmbeddingConfig(
            provider=EmbeddingProvider.OPENROUTER, model="qwen/qwen3-embedding-8b", dimension=1, api_key="k-test"))
        embeddings = _Embeddings(to_a_list)
        provider._client_for_loop = lambda: NS(embeddings=embeddings)
        try:
            return embeddings, asyncio.run(provider.generate_embeddings_batch(texts))
        except Exception as exc:  # noqa: BLE001 — the test reads which one it was
            return embeddings, exc

    return run


@pytest.mark.parametrize("failure", [
    _refused(401), _refused(402), _refused(429), _refused(503), openai.APITimeoutError(request=REQUEST)])
def test_a_failure_every_text_would_meet_is_raised_after_one_request(embedded, failure):
    embeddings, answer = embedded(failure)

    assert answer is failure
    assert (embeddings.lists, embeddings.singles) == (1, [])


@pytest.mark.parametrize("to_a_list", [_refused(400), _refused(413), ValueError("No embedding data received"), [0, 1]],
                         ids=["bad request", "too large", "no data", "two of four"])
def test_a_refused_list_is_embedded_one_text_at_a_time_in_order(embedded, to_a_list):
    embeddings, answer = embedded(to_a_list)

    assert answer == [[1.0], [2.0], [3.0], [4.0]]
    assert embeddings.lists == 1 and sorted(embeddings.singles) == TEXTS


def test_the_vectors_come_back_in_the_texts_order(embedded):
    embeddings, answer = embedded([3, 1, 0, 2])

    assert answer == [[1.0], [2.0], [3.0], [4.0]] and embeddings.singles == []


def test_a_refused_list_of_one_text_is_not_asked_again(embedded):
    failure = _refused(400)
    embeddings, answer = embedded(failure, ["a"])

    assert answer is failure and embeddings.singles == []


def test_the_first_text_that_fails_stops_the_ones_that_wait():
    asked = []

    async def embed_one(text):
        asked.append(text)
        await asyncio.sleep(0)
        raise _refused(401)

    with pytest.raises(openai.APIStatusError):
        asyncio.run(embed_each(TEXTS, embed_one, max_concurrent=1))
    assert asked == ["a"]


def test_a_failure_among_several_at_once_sends_no_further_text_and_is_the_error_raised():
    asked, failure = [], _refused(401)

    async def embed_one(text):
        asked.append(text)
        if text == "a":
            await asyncio.sleep(0)
            raise failure
        await asyncio.Event().wait()          # in progress until it is cancelled

    with pytest.raises(openai.APIStatusError) as raised:
        asyncio.run(embed_each(TEXTS, embed_one, max_concurrent=2))
    assert raised.value is failure and asked == ["a", "bb"]


def test_what_one_text_at_a_time_can_get_past():
    assert [is_batch_shape_error(exc) for exc in (_refused(400), _refused(413), ValueError("x"))] == [True] * 3
    assert [is_batch_shape_error(exc) for exc in (_refused(401), _refused(500), TimeoutError())] == [False] * 3
