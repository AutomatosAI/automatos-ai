"""PRD-285 §5.12 (US-401): a call to a workspace's own model server on a guarded edition is tried once, and an
answer that comes compressed is not read.

- **Tried once.** The SDK client ``_initialize_client`` builds for such a call has no retries, so each way
  a call can stop (an address the guard refuses, too many calls in flight, an exchange past its time, an
  answer past its size) is one attempt at the transport, for the sync, the async and the streamed call.
  This drives the real SDK client as the provider builds it: nothing here sets its retries.
- **The size limit holds for what is held in memory.** A limited call asks for an uncompressed answer, and
  an answer that comes with any ``Content-Encoding`` other than ``identity`` is refused before its body is
  read, with the "too large" reason and sentence.

No network: DNS is faked, the transport below the pin is replaced, and the clock is the test's.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import httpx
import openai
import pytest

import api.user_api_keys as uak
from config import config
from core.llm import own_server_errors, own_server_limits
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.llm.own_server_errors import OwnServerCallFailed
from core.security import pinned_http
from core.security.call_limits import AnswerCompressed, AnswerTooLarge, CallLimits
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns
from tests.helpers_own_server_calls import SECONDS_PER_CHUNK, Chunks, Clock

OWN = "own_server"
NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
HOST = f"https://{NAME}"
PRIVATE_IP = "10.0.0.5"
INSTALL_ADDRESS = "http://install-server:8000/v1"
WORKSPACE = "ws-tried-once"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
MESSAGES = [{"role": "user", "content": "hi"}]
COMPLETION = (b'{"id": "c-1", "object": "chat.completion", "created": 0, "model": "gpt-oss-20b", "choices": '
              b'[{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}')
MODEL_LIST = b'{"object": "list", "data": []}'


@pytest.fixture(params=("saas", "enterprise"))
def guarded(monkeypatch, request):
    monkeypatch.setattr(config, "AUTH_EDITION", request.param)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)
    fake_dns(monkeypatch, {NAME: PUBLIC_IP})


@pytest.fixture
def server(monkeypatch):
    """Below the pin: records each request sent on and answers ``reply["answer"]()``. Above it, each
    attempt the SDK makes at the limited transport is counted; a retry would never wait."""
    sent, attempts = [], []
    reply = {"answer": lambda: httpx.Response(200, stream=Chunks([COMPLETION]))}
    pinned = pinned_http.PinnedTransport.handle_request

    def _send(_transport, request):
        sent.append(request)
        return reply["answer"]()

    def _attempt(transport, request):
        attempts.append(request)
        return pinned(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _send)
    monkeypatch.setattr(pinned_http.PinnedTransport, "handle_request", _attempt)
    monkeypatch.setattr(openai._base_client.SyncAPIClient, "_sleep_for_retry", lambda *_a, **_k: None)
    held = []   # slots a test takes for the workspace's other calls, given back at the end
    yield SimpleNamespace(sent=sent, attempts=attempts, reply=reply, held=held)
    for key in held:
        pinned_http.IN_FLIGHT.give_back(key)


def _limits_changed(monkeypatch, **changes) -> None:
    """The settings' limits for the call, with ``changes`` (a test's clock, a small size)."""
    real = own_server_limits.workspace_call_limits
    monkeypatch.setattr(own_server_limits, "workspace_call_limits",
                        lambda owner=None: replace(real(owner), **changes))


def _provider() -> OpenAICompatibleProvider:
    """The provider as a workspace's chat builds it: the real SDK, through ``_initialize_client``."""
    return OpenAICompatibleProvider(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY,
                                              base_url=ADDRESS, endpoint_from_key=True, endpoint_owner=WORKSPACE))


def _refused_address(monkeypatch, _server) -> tuple:
    fake_dns(monkeypatch, {NAME: PRIVATE_IP})
    return own_server_errors.ADDRESS_REFUSED, 0


def _too_many_calls(_monkeypatch, server) -> tuple:
    key = pinned_http.slot_key(own_server_limits.workspace_call_limits(WORKSPACE), httpx.URL(ADDRESS))
    most = own_server_limits.in_flight_per_workspace()
    for _ in range(most):   # the workspace's other calls, still answering
        assert pinned_http.IN_FLIGHT.take(key, most)
        server.held.append(key)
    return own_server_errors.TOO_MANY_CALLS, 0


def _took_too_long(monkeypatch, server) -> tuple:
    clock = Clock()
    server.reply["answer"] = lambda: httpx.Response(200, stream=Chunks([b"{", b"}"], clock))
    _limits_changed(monkeypatch, max_seconds=SECONDS_PER_CHUNK / 2, clock=clock)
    return own_server_errors.TOOK_TOO_LONG, 1


def _too_large(monkeypatch, _server) -> tuple:
    _limits_changed(monkeypatch, max_bytes=10)
    return own_server_errors.ANSWER_TOO_LARGE, 1


_CALLS = {
    "sync": lambda provider: provider.generate_response_sync(MESSAGES),
    "async": lambda provider: asyncio.run(provider.generate_response(MESSAGES)),
    "streamed": lambda provider: asyncio.run(provider.stream_response(MESSAGES)),
}


@pytest.mark.parametrize("call", sorted(_CALLS))
@pytest.mark.parametrize("stop", [_refused_address, _too_many_calls, _took_too_long, _too_large],
                         ids=["address refused", "too many calls", "took too long", "too large"])
def test_each_way_a_call_stops_is_one_attempt(monkeypatch, guarded, server, stop, call):
    reason, sent = stop(monkeypatch, server)
    provider = _provider()
    assert provider.client._client.max_retries == 0   # as _initialize_client built it

    with pytest.raises(OwnServerCallFailed) as stopped:
        _CALLS[call](provider)

    assert stopped.value.reason == reason
    assert len(server.attempts) == 1 and len(server.sent) == sent


# ── an answer that comes compressed is not read ─────────────────────────────


def _limited_client() -> httpx.Client:
    return pinned_http.pinned_client(15.0, limits=CallLimits(max_seconds=30.0, max_bytes=1024, in_flight=2))


@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "zstd", "identity, gzip", "GZIP"])
def test_an_answer_that_comes_compressed_is_refused_before_its_body_is_read(guarded, server, encoding):
    body = Chunks([COMPLETION])
    server.reply["answer"] = lambda: httpx.Response(200, headers={"content-encoding": encoding}, stream=body)
    client = _limited_client()

    with pytest.raises(AnswerCompressed) as refused:
        client.get(f"{ADDRESS}/models")

    assert isinstance(refused.value, AnswerTooLarge)
    assert body.read is False and body.closed is True
    assert pinned_http.IN_FLIGHT.taken(pinned_http.slot_key(client._transport.limits, httpx.URL(ADDRESS))) == 0


@pytest.mark.parametrize("encoding", ["identity", "Identity", None])
def test_an_uncompressed_answer_is_read(guarded, server, encoding):
    headers = {"content-encoding": encoding} if encoding else {}
    server.reply["answer"] = lambda: httpx.Response(200, headers=headers, stream=Chunks([COMPLETION]))

    assert _limited_client().get(f"{ADDRESS}/models").content == COMPLETION


def test_a_model_call_answered_compressed_says_the_answer_was_too_large(guarded, server):
    server.reply["answer"] = lambda: httpx.Response(200, headers={"content-encoding": "gzip"},
                                                    stream=Chunks([COMPLETION]))

    with pytest.raises(OwnServerCallFailed) as refused:
        _provider().generate_response_sync(MESSAGES)

    assert refused.value.reason == own_server_errors.ANSWER_TOO_LARGE
    assert str(refused.value) == own_server_errors.ANSWER_TOO_LARGE_SENTENCE.format(host=HOST)
    assert len(server.sent) == 1


def test_a_key_check_answered_compressed_says_the_answer_was_too_large(guarded, server):
    server.reply["answer"] = lambda: httpx.Response(200, headers={"content-encoding": "gzip"},
                                                    stream=Chunks([MODEL_LIST]))

    result = asyncio.run(uak._validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS))

    assert result.valid is False and len(server.sent) == 1
    assert result.message == own_server_errors.ANSWER_TOO_LARGE_SENTENCE.format(host=HOST)
