"""PRD-285 §5.12 (US-401): the limits on a call to a workspace's own model server on a shared install.

On ``saas`` and ``enterprise`` a call to an address a workspace saved goes through the pinned client, and
there each call is held to:

- a total time limit and a size limit per answer, for a streamed answer and a whole one alike;
- a number of calls in flight (here with no workspace named, so counted by address): one more is
  refused at once, and the slot comes back when the answer is closed, or the call fails;
- a thread pool of its own, never the default executor.

The key check, the Test button and the models list have small limits of their own. Each limit says its
own sentence, naming the host, and the call is sent once. On ``local`` none of it applies, and the
install's own address is never limited. Azure's pinned model calls are held to none of it; the key check
of a key's own Azure endpoint is held to the check's limits (PRD-287), and a limit it reaches is a plain
sentence, never a refused key.

No network and no real waiting: DNS is faked, the transport below the pin is replaced, and the clock the
time limit reads is the test's.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

import api.user_api_keys as uak
from config import config
from core.llm import own_server_errors, own_server_limits
from core.llm.clients import live_read
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.llm.own_server_errors import OwnServerCallFailed
from core.security import pinned_http
from core.security.call_limits import CallLimits
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns
from tests.helpers_own_server_calls import SECONDS_PER_CHUNK, Chunks, Clock

OWN = "own_server"
NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
HOST = f"https://{NAME}"
OTHER_ADDRESS = "https://93.184.216.35/v1"
INSTALL_ADDRESS = "http://install-server:8000/v1"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
MESSAGES = [{"role": "user", "content": "hi"}]
COMPLETION = (b'{"id": "c-1", "object": "chat.completion", "created": 0, "model": "gpt-oss-20b", "choices": '
              b'[{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}')


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)
    fake_dns(monkeypatch, {NAME: PUBLIC_IP})


@pytest.fixture
def server(monkeypatch):
    """Below the pin: records each request sent on and answers ``reply["answer"]()``."""
    sent = []
    reply = {"answer": lambda: httpx.Response(200, stream=Chunks([COMPLETION]))}

    def _send(_transport, request):
        sent.append(request)
        return reply["answer"]()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _send)
    return SimpleNamespace(sent=sent, reply=reply)


def _limits(**changes) -> CallLimits:
    base = {"max_seconds": 30.0, "max_bytes": 1024, "in_flight": 2}
    return CallLimits(**{**base, **changes})


def _key(address: str = ADDRESS) -> str:
    """The slot key of a call with no workspace named: its address."""
    return pinned_http.slot_key(_limits(), httpx.URL(address))


def _taken(address: str = ADDRESS) -> int:
    return pinned_http.IN_FLIGHT.taken(_key(address))


def _read(client: httpx.Client, streamed: bool) -> bytes:
    if not streamed:
        return client.get(f"{ADDRESS}/models").content
    with client.stream("GET", f"{ADDRESS}/models") as answer:
        return b"".join(answer.iter_bytes())


# ── a total time limit and a size limit per answer ──────────────────────────


@pytest.mark.parametrize("streamed", [False, True])
def test_an_answer_still_being_read_past_its_time_limit_is_stopped(guarded, server, streamed):
    clock = Clock()
    server.reply["answer"] = lambda: httpx.Response(200, stream=Chunks([b"a", b"b", b"c"], clock))
    client = pinned_http.pinned_client(15.0, limits=_limits(max_seconds=30.0, clock=clock))

    with pytest.raises(pinned_http.AnswerTookTooLong):
        _read(client, streamed)

    assert clock.now == 2 * SECONDS_PER_CHUNK   # stopped at the chunk that passed 30 seconds
    assert _taken() == 0


@pytest.mark.parametrize("streamed", [False, True])
def test_an_answer_larger_than_its_size_limit_is_stopped(guarded, server, streamed):
    below = Chunks([b"x" * 8, b"x" * 8, b"x" * 8])
    server.reply["answer"] = lambda: httpx.Response(200, stream=below)
    client = pinned_http.pinned_client(15.0, limits=_limits(max_bytes=10))

    with pytest.raises(pinned_http.AnswerTooLarge):
        _read(client, streamed)

    assert below.closed and _taken() == 0


def test_an_answer_within_its_limits_is_read_whole_and_asked_for_uncompressed(guarded, server):
    client = pinned_http.pinned_client(15.0, limits=_limits(max_bytes=len(COMPLETION)))

    assert client.get(f"{ADDRESS}/models").content == COMPLETION
    assert server.sent[0].headers["accept-encoding"] == pinned_http.IDENTITY
    assert _taken() == 0


# ── calls in flight, with no workspace named: per address ───────────────────


def test_one_call_more_than_the_limit_to_an_address_is_refused_at_once_and_its_slot_comes_back(guarded, server):
    client = pinned_http.pinned_client(15.0, limits=_limits(in_flight=2))
    first = client.send(client.build_request("GET", f"{ADDRESS}/models"), stream=True)
    second = client.send(client.build_request("GET", f"{ADDRESS}/models"), stream=True)

    with pytest.raises(pinned_http.TooManyCalls):
        client.get(f"{ADDRESS}/models")
    assert len(server.sent) == 2 and _taken() == 2
    assert client.get(f"{OTHER_ADDRESS}/models").status_code == 200   # another address has its own slots

    first.close()
    assert client.get(f"{ADDRESS}/models").status_code == 200
    second.close()
    assert _taken() == 0


def test_a_call_that_fails_before_its_answer_gives_its_slot_back(guarded, server):
    def _refused():
        raise httpx.ConnectError("connection refused")

    server.reply["answer"] = _refused
    client = pinned_http.pinned_client(15.0, limits=_limits(in_flight=1))
    for _ in range(3):
        with pytest.raises(httpx.ConnectError):
            client.get(f"{ADDRESS}/models")
    assert _taken() == 0


# ── a model call over a limit: its own sentence, sent once ──────────────────


def _provider(monkeypatch, limits: CallLimits) -> OpenAICompatibleProvider:
    """A model call to the workspace's own server, on the real SDK as ``_initialize_client`` builds it."""
    monkeypatch.setattr(own_server_limits, "workspace_call_limits", lambda _owner=None: limits)
    return OpenAICompatibleProvider(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY,
                                              base_url=ADDRESS, endpoint_from_key=True))


@pytest.mark.parametrize("streamed", [False, True])
def test_a_model_answer_over_its_size_limit_says_so_and_is_sent_once(monkeypatch, guarded, server, streamed):
    provider = _provider(monkeypatch, _limits(max_bytes=10))
    call = provider.stream_response if streamed else provider.generate_response

    with pytest.raises(OwnServerCallFailed) as refused:
        asyncio.run(call(MESSAGES))

    assert refused.value.reason == own_server_errors.ANSWER_TOO_LARGE
    assert str(refused.value) == own_server_errors.ANSWER_TOO_LARGE_SENTENCE.format(host=HOST)
    assert len(server.sent) == 1 and _taken() == 0


def test_a_model_answer_past_its_time_limit_says_so_and_is_sent_once(monkeypatch, guarded, server):
    clock = Clock()
    server.reply["answer"] = lambda: httpx.Response(200, stream=Chunks([b"{", b"}"], clock))
    provider = _provider(monkeypatch, _limits(max_seconds=SECONDS_PER_CHUNK / 2, clock=clock))

    with pytest.raises(OwnServerCallFailed) as refused:
        provider.generate_response_sync(MESSAGES)

    assert refused.value.reason == own_server_errors.TOOK_TOO_LONG
    assert str(refused.value) == own_server_errors.TOOK_TOO_LONG_SENTENCE.format(host=HOST)
    assert len(server.sent) == 1


def test_a_model_call_over_the_calls_in_flight_says_so_and_is_never_sent(monkeypatch, guarded, server):
    provider = _provider(monkeypatch, _limits(in_flight=1))
    assert pinned_http.IN_FLIGHT.take(_key(), 1)   # another call to the same server, still answering
    try:
        with pytest.raises(OwnServerCallFailed) as refused:
            provider.generate_response_sync(MESSAGES)
    finally:
        pinned_http.IN_FLIGHT.give_back(_key())

    assert refused.value.reason == own_server_errors.TOO_MANY_CALLS
    assert str(refused.value) == own_server_errors.TOO_MANY_CALLS_SENTENCE.format(host=HOST)
    assert server.sent == []


def test_the_three_sentences_fit_a_chat_turns_error_with_a_long_host():
    from consumers.chatbot.turn_errors import RAW_MESSAGE_CHARS

    long_host = "https://" + "m" * 32
    for sentence in (own_server_errors.TOOK_TOO_LONG_SENTENCE, own_server_errors.ANSWER_TOO_LARGE_SENTENCE,
                     own_server_errors.TOO_MANY_CALLS_SENTENCE):
        assert len(sentence.format(host=long_host)) < RAW_MESSAGE_CHARS


# ── the key check, the Test button and the models list: limits of their own ─


def test_the_key_check_over_its_size_limit_says_so(monkeypatch, guarded, server):
    monkeypatch.setattr(own_server_limits, "check_limits", lambda: _limits(max_bytes=10))
    server.reply["answer"] = lambda: httpx.Response(200, stream=Chunks([b'{"object": "list", "data": []}']))

    result = asyncio.run(uak.validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS))

    assert result.valid is False and len(server.sent) == 1
    assert result.message == own_server_errors.ANSWER_TOO_LARGE_SENTENCE.format(host=HOST)


def test_the_check_limits_are_small_and_their_own():
    check = own_server_limits.check_limits()
    assert (check.max_seconds, check.max_bytes) == (own_server_limits.CHECK_MAX_SECONDS,
                                                   own_server_limits.CHECK_MAX_BYTES)
    assert check.max_seconds < config.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS
    assert check.max_bytes < config.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES


def test_the_models_list_shows_at_most_its_number_of_models(monkeypatch, guarded):
    import api.own_server_models as osm

    listed = [SimpleNamespace(id=f"model-{n}") for n in range(own_server_limits.MAX_LISTED_MODELS + 100)]
    shown = []
    monkeypatch.setattr(osm, "_workspace", lambda _ctx: "ws-1")
    monkeypatch.setattr(osm, "_workspace_server", lambda _db, _ws: (ADDRESS, WORKSPACE_KEY))
    monkeypatch.setattr(osm.endpoint_check, "list_models_at", lambda *_a: listed)
    monkeypatch.setattr(osm, "_listed", lambda models, _added: shown.append(len(models)) or [])
    monkeypatch.setattr(osm.own, "added_names", lambda _db, _ws: set())

    osm.available_models(ctx=SimpleNamespace(), db=None)

    assert shown == [own_server_limits.MAX_LISTED_MODELS]


# ── where none of it applies ────────────────────────────────────────────────


def _built(monkeypatch, module, provider_class, llm_config) -> dict:
    built = []
    monkeypatch.setattr(module, "OpenAI", lambda **kwargs: built.append(kwargs) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))
    provider_class(llm_config)
    return built[0]


def test_azures_pinned_calls_have_none_of_the_limits(monkeypatch, guarded):
    from core.llm.clients import azure_client

    built = _built(monkeypatch, azure_client, azure_client.AzureProvider, LLMConfig(
        provider=LLMProvider.AZURE, model="prod-chat", api_key="k", base_url="https://contoso.openai.azure.com/openai/v1/",
        endpoint_from_key=True))

    transport = built["http_client"]._transport
    assert isinstance(transport, pinned_http.PinnedTransport) and transport.limits is None


def test_azures_key_check_is_held_to_the_checks_own_limits(monkeypatch, guarded):
    """PRD-287: the check now runs with nobody watching (the daily check), so a key's own Azure endpoint
    is held to the same total time and answer size as the check of your own model server's address."""
    import openai

    handed = []
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: handed.append(kwargs) or SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[]))))

    with own_server_limits.checks_for("ws-azure"):
        asyncio.run(uak.validate_provider_key("azure", "azure-key-0001", "https://contoso.openai.azure.com/openai/v1/"))

    limits = handed[0]["http_client"]._transport.limits
    assert limits == own_server_limits.check_limits("ws-azure")
    assert (limits.max_seconds, limits.max_bytes) == (own_server_limits.CHECK_MAX_SECONDS,
                                                      own_server_limits.CHECK_MAX_BYTES)


def test_a_limit_the_azure_key_check_reaches_is_a_plain_sentence_never_a_refused_key(monkeypatch, guarded):
    import openai

    def _too_many(**_kwargs):
        raise pinned_http.TooManyCalls("in flight")

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(models=SimpleNamespace(list=_too_many)))

    result = asyncio.run(uak.validate_provider_key("azure", "azure-key-0001", "https://contoso.openai.azure.com/openai/v1/"))

    assert result.valid is False and result.failure == "check"
    assert result.message == own_server_errors.limit_sentence(pinned_http.TooManyCalls("in flight"),
                                                              "https://contoso.openai.azure.com/openai/v1/")


def test_a_workspaces_own_server_call_is_held_to_the_settings(monkeypatch, guarded):
    built = _built(monkeypatch, oc, OpenAICompatibleProvider, LLMConfig(
        provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY, base_url=ADDRESS, endpoint_from_key=True))

    assert built["http_client"]._transport.limits == CallLimits(
        max_seconds=float(config.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS),
        max_bytes=config.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES,
        in_flight=own_server_limits.in_flight_per_workspace())
    assert built["max_retries"] == 0


def test_on_local_a_workspaces_own_server_has_no_limits_and_the_default_executor(monkeypatch, guarded):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY,
                           base_url="http://10.0.0.5:8000/v1", endpoint_from_key=True)
    assert "http_client" not in _built(monkeypatch, oc, OpenAICompatibleProvider, llm_config)
    assert OpenAICompatibleProvider(llm_config)._call_pool() is None


def test_the_installs_own_address_has_no_limits_and_the_default_executor(monkeypatch, guarded):
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY)
    built = _built(monkeypatch, oc, OpenAICompatibleProvider, llm_config)
    assert "http_client" not in built and built["base_url"] == INSTALL_ADDRESS
    assert OpenAICompatibleProvider(llm_config)._call_pool() is None


# ── a thread pool of their own ──────────────────────────────────────────────


class _Stop(Exception):
    """Ends the call once the executor it was handed to is seen."""


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("workspace_server", [True, False])
def test_a_workspaces_own_server_call_runs_on_its_pool_and_any_other_on_the_default(monkeypatch, guarded,
                                                                                     streamed, workspace_server):
    handed = []

    async def _start(_fn, *_args, executor=None):
        handed.append(executor)
        raise _Stop()

    monkeypatch.setattr(oc, "start_blocking", _start)
    monkeypatch.setattr(live_read, "start_blocking", _start)
    address = {"base_url": ADDRESS, "endpoint_from_key": True} if workspace_server else {}
    llm_config = LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY, **address)
    _built(monkeypatch, oc, OpenAICompatibleProvider, llm_config)
    provider = OpenAICompatibleProvider(llm_config)
    call = provider.stream_response if streamed else provider.generate_response

    with pytest.raises(_Stop):
        asyncio.run(call(MESSAGES))

    pool = own_server_limits.call_pool()
    assert handed == [pool if workspace_server else None]
    assert pool._max_workers == config.OWN_MODEL_WORKSPACE_CALL_THREADS


# ── the settings ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("raw", ["", "0", "-3", "eight", "1.5"])
def test_a_setting_that_is_not_a_whole_number_above_zero_takes_the_default(monkeypatch, caplog, raw):
    import config as config_module

    monkeypatch.setenv("OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT", raw)
    with caplog.at_level("WARNING", logger=config_module.logger.name):
        value = config_module._positive_whole_number("OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT", 4)
    assert value == 4
    assert ("OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT" in caplog.text) is bool(raw)


def test_a_whole_number_above_zero_is_taken_and_the_names_are_on_the_config_surface(monkeypatch):
    import json
    import pathlib

    import config as config_module

    monkeypatch.setenv("OWN_MODEL_WORKSPACE_CALL_THREADS", " 3 ")
    assert config_module._positive_whole_number("OWN_MODEL_WORKSPACE_CALL_THREADS", 8) == 3
    surface = pathlib.Path(__file__).resolve().parents[1] / "reports" / "config-surface.json"
    names = set(json.loads(surface.read_text(encoding="utf-8"))["settings"])
    assert {"OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS", "OWN_MODEL_WORKSPACE_CALL_MAX_BYTES",
            "OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT", "OWN_MODEL_WORKSPACE_CALL_THREADS"} <= names
    assert "OWN_MODEL_WORKSPACE_CALLS_PER_ADDRESS" not in names
    assert (config.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS, config.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES) == (
        config_module.OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS_DEFAULT, config_module.OWN_MODEL_WORKSPACE_CALL_MAX_BYTES_DEFAULT)
    assert (config_module.OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT_DEFAULT,
            config_module.OWN_MODEL_WORKSPACE_CALL_THREADS_DEFAULT) == (4, 16)
