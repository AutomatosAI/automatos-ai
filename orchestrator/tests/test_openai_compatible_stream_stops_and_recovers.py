"""The streamed call of the OpenAI-compatible client (OpenRouter, NVIDIA, DeepSeek, your own server).

* When the turn is stopped, or the listener raises, the call ends at once and its reader closes the
  response at the next chunk: before, it read (and paid for) the whole answer.
* A model that takes no tools is asked again without them, as the whole call already was.
* Only a rate limit is called a rate limit: "429" inside another error's text is not one.

The real client class over a stand-in for the SDK's client. No model and no socket.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.live_read import read_live
from core.llm.clients.search_recovery import SearchRecoveringClient

MESSAGES = [{"role": "user", "content": "What is open?"}]
TOOLS = [{"type": "function", "function": {"name": "platform_list_tasks", "parameters": {"type": "object"}}}]
SEARCH = {"type": "openrouter:web_search"}
SEARCH_FAILED = 'Server tool "openrouter:web_search" failed: upstream returned an invalid response'
WAIT_SECONDS = 5.0


def _chunk(text, finish=None):
    return NS(model="m", usage=None, choices=[NS(finish_reason=finish, delta=NS(
        content=text, reasoning=None, reasoning_content=None, tool_calls=None, model_dump=lambda: {"content": text}))])


class _Stream:
    """The SDK's stream: a ``threading.Event`` among the chunks is waited for, an exception raised."""

    def __init__(self, *items):
        self.items, self.read, self.closed = items, 0, threading.Event()

    def __iter__(self):
        for item in self.items:
            if isinstance(item, threading.Event):
                item.wait(WAIT_SECONDS)
                continue
            if isinstance(item, Exception):
                raise item
            self.read += 1
            yield item

    def close(self):
        self.closed.set()


class _Completions:
    """Answers each ``create`` with the next of ``answers``; an exception is raised."""

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def create(self, **kwargs):
        self.sent.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _provider(monkeypatch, *answers):
    monkeypatch.setattr("core.security.web_access.web_access_enabled", lambda: False)
    provider = oc.OpenAICompatibleProvider(LLMConfig(
        provider=LLMProvider.OPENROUTER, model="acme/small", api_key="k-test", max_tokens=100))
    completions = _Completions(*answers)
    provider.client = NS(chat=NS(completions=completions))
    return provider, completions


def _refusal(status, message):
    response = httpx.Response(status, request=httpx.Request("POST", "https://provider.example/v1/chat/completions"))
    return openai.APIStatusError(message, response=response, body={"message": message})


async def _nothing(_kind, _text):
    return None


# --------------------------------------------------------------------------- stop


def test_a_stopped_call_ends_at_once_and_closes_the_response_at_its_next_chunk(monkeypatch):
    more = threading.Event()
    stream = _Stream(_chunk("You have "), more, _chunk("three "), _chunk("open tasks."))
    provider, _ = _provider(monkeypatch, stream)

    async def run():
        first = asyncio.Event()

        async def on_delta(_kind, _text):
            first.set()

        call = asyncio.ensure_future(provider.stream_response(MESSAGES, None, on_delta=on_delta))
        await asyncio.wait_for(first.wait(), WAIT_SECONDS)
        call.cancel()
        (outcome,) = await asyncio.wait_for(asyncio.gather(call, return_exceptions=True), WAIT_SECONDS / 2)
        return outcome, stream.read

    try:
        outcome, read_when_it_ended = asyncio.run(run())
    finally:
        more.set()

    assert isinstance(outcome, asyncio.CancelledError) and read_when_it_ended == 1
    assert stream.closed.wait(WAIT_SECONDS)
    assert stream.read == 2                                   # one more chunk, then closed: not read to its end


def test_a_listener_that_raises_ends_the_call_and_the_stream(monkeypatch):
    stream = _Stream(_chunk("a"), *[_chunk("b") for _ in range(50)])
    provider, _ = _provider(monkeypatch, stream)

    async def on_delta(_kind, _text):
        raise RuntimeError("the page went away")

    with pytest.raises(RuntimeError, match="the page went away"):
        asyncio.run(provider.stream_response(MESSAGES, None, on_delta=on_delta))
    assert stream.closed.wait(WAIT_SECONDS)


def test_a_call_stopped_before_it_was_sent_is_never_sent(monkeypatch):
    provider, completions = _provider(monkeypatch)

    provider._read_chunks(MESSAGES, None, lambda chunk: None, lambda: True)

    assert completions.sent == []


def test_a_whole_stream_reads_as_before_and_is_closed(monkeypatch):
    stream = _Stream(_chunk("You have "), _chunk("three.", finish="stop"))
    provider, completions = _provider(monkeypatch, stream)
    heard = []

    async def on_delta(kind, text):
        heard.append((kind, text))

    reply = asyncio.run(provider.stream_response(MESSAGES, None, on_delta=on_delta))

    assert heard == [("text", "You have "), ("text", "three.")]
    assert (reply.content, reply.finish_reason, reply.streamed) == ("You have three.", "stop", True)
    assert completions.sent[0]["stream"] is True and completions.sent[0]["stream_options"] == {"include_usage": True}
    assert stream.closed.is_set()


def test_a_failure_while_the_answer_is_read_is_the_callers_after_what_came_before(monkeypatch):
    provider, _ = _provider(monkeypatch, _Stream(_chunk("You have "), ConnectionError("dropped")))
    heard = []

    async def on_delta(_kind, text):
        heard.append(text)

    with pytest.raises(ConnectionError, match="dropped"):
        asyncio.run(provider.stream_response(MESSAGES, None, on_delta=on_delta))
    assert heard == ["You have "]


def test_what_the_reader_returns_and_raises_reach_the_caller():
    def reads(emit, stopped):
        emit(1)
        emit(2)
        return "done", stopped()

    async def run():
        heard = []

        async def hear(piece):
            heard.append(piece)

        return heard, await read_live(reads, hear)

    assert asyncio.run(run()) == ([1, 2], ("done", False))


def test_closing_after_a_failed_search_closes_the_second_stream():
    failed = _Stream(openai.APIError(SEARCH_FAILED, request=httpx.Request("POST", "https://x.example"), body=None))
    second = _Stream(_chunk("Lisbon."))
    client = SearchRecoveringClient(NS(chat=NS(completions=_Completions(failed, second))))

    chunks = client.chat.completions.create(model="m", messages=[], tools=[SEARCH], stream=True)
    next(iter(chunks))
    chunks.close()

    assert second.closed.is_set()


# --------------------------------------------------------------------------- a model that takes no tools


@pytest.mark.parametrize("words", ["No endpoints found that support tool use", "acme does not support tool use"])
def test_a_streamed_call_to_a_model_without_tools_is_asked_again_without_them(monkeypatch, words):
    provider, completions = _provider(monkeypatch, _refusal(404, words), _Stream(_chunk("Three.", finish="stop")))

    reply = asyncio.run(provider.stream_response(MESSAGES, TOOLS, on_delta=_nothing))

    first, second = completions.sent
    assert reply.content == "Three."
    assert first["tools"] and first["tool_choice"] == "auto"
    assert "tools" not in second and "tool_choice" not in second
    assert second["stream"] is True and second["stream_options"] == {"include_usage": True}


def test_the_same_words_on_a_call_that_sent_no_tools_are_the_callers(monkeypatch):
    provider, completions = _provider(monkeypatch, _refusal(404, "No endpoints found that support tool use"))

    with pytest.raises(openai.APIStatusError):
        asyncio.run(provider.stream_response(MESSAGES, None, on_delta=_nothing))
    assert len(completions.sent) == 1


# --------------------------------------------------------------------------- what a rate limit is


@pytest.mark.parametrize("exc, limited", [
    (_refusal(429, "slow down"), True),
    (_refusal(400, "maximum context length is 4290 tokens"), False),
    (_refusal(500, "failed, request id req_429af"), False),
    (Exception("Error code: 429 - {'error': 'busy'}"), True),
    (Exception("Rate limit reached for acme/small"), True),
    (Exception("Too Many Requests"), True),
    (NS(code=429), True),
    (Exception("connection to 10.4.29.1 dropped after 4290 ms"), False),
    (Exception("request req_429af failed"), False),
])
def test_only_a_rate_limit_is_a_rate_limit(exc, limited):
    assert oc._is_rate_limited(exc) is limited
