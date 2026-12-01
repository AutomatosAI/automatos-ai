"""PRD-285 US-105 — plain errors from your own model server.

A call to ``own_server`` that fails gets one plain sentence naming the server by scheme, host and port
(never a path, never a key), for each of six reasons: no such model, cannot connect, key refused,
timeout, tools refused, request too large. What is pinned here:

- each of the six, on the plain path and on the streamed path, gives its own sentence naming the host;
- "request too large" carries the size the platform holds for the model when it is read off the event
  loop (the client's worker thread), and none when it cannot be read;
- "no such model" is never remembered: the catalogue row keeps its status, the agent is not marked,
  and the manager never rewords the sentence (PRD-285 B11);
- a server that refuses tools gets no second call without them; OpenRouter's same wording still does;
- after any of the six, no other provider's client is built or called;
- no sentence carries the key; a refusal that matches nothing keeps today's handling;
- every sentence fits the 200 characters a chat turn's error keeps, with a 40-character host and name;
- a 404 that names no model sends the person to the address (Settings, or the install's setting), is
  not remembered and is not reworded; a 404 that names the model is still "no model called";
- the second call of the ``stream_options`` retry, and a reply that fails while it is read (a read
  timeout, a dropped connection), say your own server's sentence too;
- OpenRouter, NVIDIA and DeepSeek, on the same client, are unchanged.

The real OpenAI SDK is used, with an httpx mock transport standing in for every address (as in
``test_prd285_w1_own_server_address_and_key.py``); the catalogue is an in-memory SQLite database
(``helpers_prd285_w1_own_server``). No network.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import core.database.database as database
from config import config
from core.llm import model_refusals, own_server_errors
from core.llm import own_server_models as own
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider, ProviderModelUnavailableError
from core.llm.manager import LLMManager
from core.llm.own_server_errors import OwnServerCallFailed
from core.llm.usage_context import usage_scope
from core.models.core import Agent, LLMModel
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    SAVED,
    SAVED_HOST,
    WINDOW,
    add_agent,
    add_install_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    sqlite_sessions,
)

OWN = "own_server"
MODEL = "gpt-oss-20b"
HOST = "http://install-server:8000"
INSTALL_KEY = "install-" + "only-example"
WORKSPACE_KEY = "workspace-" + "own-example"
WORKSPACE_WINDOW = 16_384
MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look a thing up.",
                                           "parameters": {"type": "object", "properties": {}}}}]
COMPLETION = {
    "id": "c-1", "object": "chat.completion", "created": 0, "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

# What servers answer, as their published behaviour says (inferred, not observed).
VLLM_NOT_FOUND = {"object": "error", "message": f"The model `{MODEL}` does not exist.", "type": "NotFoundError",
                  "param": None, "code": 404}
OLLAMA_NOT_FOUND = {"error": {"message": f'model "{MODEL}" not found, try pulling it first', "type": "api_error",
                              "param": None, "code": None}}
KEY_REFUSED = {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": 401}}
VLLM_TOOLS = {"object": "error", "message": '"auto" tool choice requires --enable-auto-tool-choice and '
              "--tool-call-parser to be set", "type": "BadRequestError", "param": None, "code": 400}
OLLAMA_TOOLS = {"error": {"message": f"registry.ollama.ai/library/{MODEL}:latest does not support tools",
                          "type": "api_error", "param": None, "code": None}}
OPENROUTER_TOOLS = {"error": {"message": "No endpoints found that support tool use. To learn more about provider "
                                         "routing, visit: https://openrouter.ai/docs/provider-routing", "code": 404}}
VLLM_TOO_LARGE = {"object": "error", "message": "This model's maximum context length is 32768 tokens. However, you "
                  "requested 40000 tokens (32000 in the messages, 8000 in the completion). Please reduce the "
                  "length of the messages or completion.", "type": "BadRequestError", "param": None, "code": 400}
LLAMA_CPP_TOO_LARGE = {"error": {"code": 400, "message": "the request exceeds the available context size, try "
                                                          "increasing it", "type": "exceed_context_size_error"}}
TGI_TOO_LARGE = {"error": "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096. Given: 4000 "
                          "`inputs` tokens and 1000 `max_new_tokens`", "error_type": "validation"}

SENTENCES = {
    own_server_errors.NO_SUCH_MODEL: f"The model server at {HOST} has no model called {MODEL}.",
    own_server_errors.CANNOT_CONNECT: f"Could not connect to the model server at {HOST}.",
    own_server_errors.KEY_REFUSED: f"The model server at {HOST} refused the key (HTTP 401).",
    own_server_errors.TIMEOUT: f"The model server at {HOST} did not answer in time.",
    own_server_errors.TOOLS_REFUSED: (f"The model server at {HOST} refused the tools in this request. Turn on "
                                      f"tool calling there, or turn off \"Can use tools\" for {MODEL}."),
    own_server_errors.TOO_LARGE: (f"The model server at {HOST} says this request is larger than {MODEL} reads. "
                                  f"Its size here is {WINDOW:,} tokens: check the server's."),
}
INSTALL_ADDRESS_NOT_FOUND = (f"The model server at {HOST} answered \"not found\" for this address. Check "
                             "OWN_MODEL_BASE_URL on the API service, including /v1 where the server needs it.")
WORKSPACE_ADDRESS_NOT_FOUND = (f"The model server at {SAVED_HOST} answered \"not found\" for this address. Check "
                               "the address in Settings → Model keys, including /v1 where the server needs it.")
DROPPED = f"The model server at {HOST} closed the connection before the reply was finished."
ALL_REASONS = (*SENTENCES, own_server_errors.ADDRESS_NOT_FOUND, own_server_errors.CONNECTION_DROPPED)
BARE_404 = {"detail": "Not Found"}
STREAM_OPTIONS_REFUSED = {"error": {"message": "Unrecognized request argument supplied: stream_options",
                                    "code": 400}}
CHUNK = {"id": "c-1", "object": "chat.completion.chunk", "created": 0, "model": MODEL,
         "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]}


def _answer(status, body):
    return lambda _request: httpx.Response(status, json=body)


def _unreachable(request):
    raise httpx.ConnectError("connection refused", request=request)


def _slow(request):
    raise httpx.ReadTimeout("timed out", request=request)


def _completed(_request):
    return httpx.Response(200, json=COMPLETION)


class _CutShort(httpx.SyncByteStream):
    """A streamed reply that says one chunk, then fails while it is read."""

    def __init__(self, error):
        self._error = error

    def __iter__(self):
        yield f"data: {json.dumps(CHUNK)}\n\n".encode()
        raise self._error


def _cut_short(error):
    return lambda _request: httpx.Response(200, headers={"content-type": "text/event-stream"},
                                           stream=_CutShort(error))


ANSWERS = {
    own_server_errors.NO_SUCH_MODEL: _answer(404, VLLM_NOT_FOUND),
    own_server_errors.CANNOT_CONNECT: _unreachable,
    own_server_errors.KEY_REFUSED: _answer(401, KEY_REFUSED),
    own_server_errors.TIMEOUT: _slow,
    own_server_errors.TOOLS_REFUSED: _answer(400, VLLM_TOOLS),
    own_server_errors.TOO_LARGE: _answer(400, VLLM_TOO_LARGE),
}
SIX = list(SENTENCES)


@pytest.fixture
def sessions(monkeypatch):
    """The install's own server at ``INSTALL_ADDRESS``, its catalogue in SQLite, no failover model."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "LLM_FAILOVER_MODEL", "")
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    monkeypatch.setattr(database, "SessionLocal", factory)
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    add_install_model(session, MODEL)
    yield session
    session.close()


def _server(monkeypatch, *answers):
    """The real SDK, every address answered by ``answers`` in turn (the last one repeats).

    Returns (requests seen as (url, json body), the base URL of every SDK client built)."""
    seen, built = [], []

    def handle(request):
        seen.append((str(request.url), json.loads(request.content or b"{}")))
        return answers[min(len(seen), len(answers)) - 1](request)

    def build(**kwargs):
        built.append(kwargs.get("base_url"))
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)), max_retries=0)

    monkeypatch.setattr(oc, "OpenAI", build)
    return seen, built


def _install_call(**overrides) -> LLMConfig:
    fields = {"provider": LLMProvider.OWN_SERVER, "model": MODEL, "api_key": INSTALL_KEY, **overrides}
    return LLMConfig(**fields)


def _plain(llm_config, tools=TOOLS):
    return asyncio.run(OpenAICompatibleProvider(llm_config).generate_response(MESSAGES, tools))


async def _ignore(_kind, _text):
    return None


def _streamed(llm_config, tools=TOOLS):
    return asyncio.run(OpenAICompatibleProvider(llm_config).stream_response(MESSAGES, tools, on_delta=_ignore))


def _raised(call, llm_config):
    with pytest.raises(ValueError) as failed:
        call(llm_config)
    return failed.value


def _typed_for(reason):
    return ProviderModelUnavailableError if reason == own_server_errors.NO_SUCH_MODEL else OwnServerCallFailed


# ── each of the six: its own sentence, naming the host ─────────────────────


def test_the_six_sentences_are_six_different_sentences_each_naming_the_host():
    assert len(set(SENTENCES.values())) == 6
    assert all(HOST in sentence and "/v1" not in sentence for sentence in SENTENCES.values())


@pytest.mark.parametrize("reason", SIX)
def test_each_of_the_six_gives_its_own_sentence_on_the_plain_path(monkeypatch, db, reason):
    seen, _built = _server(monkeypatch, ANSWERS[reason])

    error = _raised(_plain, _install_call())

    assert type(error) is _typed_for(reason)
    assert str(error) == SENTENCES[reason]
    assert len(seen) == 1 and seen[0][0].startswith(INSTALL_ADDRESS)


@pytest.mark.parametrize("reason", SIX)
def test_each_of_the_six_gives_its_own_sentence_on_the_streamed_path(monkeypatch, db, reason):
    seen, _built = _server(monkeypatch, ANSWERS[reason])

    error = _raised(_streamed, _install_call())

    assert type(error) is _typed_for(reason)
    assert str(error) == SENTENCES[reason]
    assert len(seen) == 1 and seen[0][1].get("stream") is True


@pytest.mark.parametrize("reason", SIX)
def test_no_sentence_carries_the_key(monkeypatch, db, reason):
    _server(monkeypatch, ANSWERS[reason])
    for call in (_plain, _streamed):
        error = _raised(call, _install_call())
        assert INSTALL_KEY not in str(error) and INSTALL_KEY not in repr(error.args)


def test_a_403_is_a_refused_key_too(monkeypatch, db):
    _server(monkeypatch, _answer(403, {"error": {"message": "Forbidden"}}))
    assert str(_raised(_plain, _install_call())) == f"The model server at {HOST} refused the key (HTTP 403)."


def test_the_sentence_names_the_host_only_never_a_path_or_a_credential():
    userinfo = "someone" + ":" + "not-a-real-password"
    address = f"http://{userinfo}@10.0.0.5:8000/v1/a-private-path"
    for reason in (own_server_errors.TIMEOUT, own_server_errors.NO_SUCH_MODEL, own_server_errors.TOO_LARGE):
        sentence = own_server_errors.sentence(reason, TimeoutError(), address=address, model=MODEL, window=WINDOW)
        assert "http://10.0.0.5:8000 " in sentence
        assert "not-a-real-password" not in sentence and "a-private-path" not in sentence


# ── the wording of each server, matched by named phrases ───────────────────


class _Answered(Exception):
    """What the SDK raises for a status: the status and the server's body."""

    def __init__(self, status, body):
        super().__init__(f"Error code: {status} - {body}")
        self.status_code = status
        self.body = body.get("error", body) if isinstance(body, dict) else body


@pytest.mark.parametrize("status, body, tools_sent, reason", [
    (404, VLLM_NOT_FOUND, True, own_server_errors.NO_SUCH_MODEL),                                  # vLLM
    (404, OLLAMA_NOT_FOUND, True, own_server_errors.NO_SUCH_MODEL),                                # Ollama
    (400, {"error": {"message": f"Invalid model name passed in model={MODEL}"}}, False,
     own_server_errors.NO_SUCH_MODEL),                                                              # a gateway
    (400, VLLM_TOOLS, True, own_server_errors.TOOLS_REFUSED),                                      # vLLM
    (400, OLLAMA_TOOLS, True, own_server_errors.TOOLS_REFUSED),                                    # Ollama
    (500, {"error": {"code": 500, "message": "tools param requires --jinja flag"}}, True,
     own_server_errors.TOOLS_REFUSED),                                                              # llama.cpp
    (404, OPENROUTER_TOOLS, True, own_server_errors.TOOLS_REFUSED),                                # OpenRouter's
    (400, VLLM_TOO_LARGE, False, own_server_errors.TOO_LARGE),                                     # vLLM
    (400, LLAMA_CPP_TOO_LARGE, False, own_server_errors.TOO_LARGE),                                # llama.cpp
    (422, TGI_TOO_LARGE, False, own_server_errors.TOO_LARGE),                                      # TGI
    (400, {"error": {"message": "Trying to keep the first 5000 tokens when context the overflows. However, the "
                                "model is loaded with context length of only 4096 tokens"}}, False,
     own_server_errors.TOO_LARGE),                                                                  # LM Studio
    (504, {"error": "Gateway Timeout"}, False, own_server_errors.TIMEOUT),                         # a gateway
])
def test_each_servers_wording_is_read_as_its_reason(status, body, tools_sent, reason):
    assert own_server_errors.reason_for(_Answered(status, body), MODEL, tools_sent=tools_sent) == reason


@pytest.mark.parametrize("status, body, tools_sent", [
    (400, {"error": {"message": "temperature must be non-negative"}}, True),    # matches nothing
    (400, OLLAMA_TOOLS, False),                  # a tools refusal for a request that carried none
    (429, {"error": {"message": "Too many requests"}}, False),                  # the rate limit's own path
    (500, {"error": {"message": "CUDA out of memory"}}, False),
])
def test_an_answer_that_matches_nothing_is_none_of_the_reasons(status, body, tools_sent):
    assert own_server_errors.reason_for(_Answered(status, body), MODEL, tools_sent=tools_sent) is None


def test_a_refusal_that_matches_nothing_keeps_todays_handling(monkeypatch, db):
    _server(monkeypatch, _answer(400, {"error": {"message": "temperature must be non-negative"}}))
    with pytest.raises(openai.BadRequestError):
        _plain(_install_call())


def test_every_sentence_fits_the_chats_cut_with_a_long_host_and_a_long_name():
    from consumers.chatbot.turn_errors import RAW_MESSAGE_CHARS

    address = "http://" + "h" * 28 + ":8000/v1"
    name = "m" * 40
    assert len(own_server_errors.endpoint_check.address_label(address)) == 40
    for reason in ALL_REASONS:
        for from_key in (False, True):
            said = own_server_errors.sentence(reason, _Answered(401, {}), address=address, model=name,
                                              window=1_048_576, from_key=from_key)
            assert len(said) < RAW_MESSAGE_CHARS, (reason, len(said))


# ── a 404 that names no model: the address, not the model ──────────────────


@pytest.mark.parametrize("from_key, expected", [(False, INSTALL_ADDRESS_NOT_FOUND), (True, WORKSPACE_ADDRESS_NOT_FOUND)])
def test_a_404_that_names_no_model_sends_the_person_to_the_address(monkeypatch, db, from_key, expected):
    _server(monkeypatch, _answer(404, BARE_404))
    llm_config = (_install_call(api_key=WORKSPACE_KEY, base_url=SAVED, endpoint_from_key=True) if from_key
                  else _install_call())

    for call in (_plain, _streamed):
        error = _raised(call, llm_config)
        assert isinstance(error, OwnServerCallFailed) and error.reason == own_server_errors.ADDRESS_NOT_FOUND
        assert str(error) == expected


def test_a_404_that_names_the_model_is_still_no_model_called(monkeypatch, db):
    _server(monkeypatch, _answer(404, OLLAMA_NOT_FOUND))
    error = _raised(_plain, _install_call())
    assert isinstance(error, ProviderModelUnavailableError)
    assert str(error) == SENTENCES[own_server_errors.NO_SUCH_MODEL]


def test_a_404_that_names_no_model_is_not_remembered_or_reworded(monkeypatch, sessions, manager_calls):
    """A server on port 4040 has "404" in its host: the manager's "unavailable or removed" never replaces it."""
    session = sessions()
    add_install_model(session, MODEL)
    session.close()
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://10.0.0.5:4040")
    recorded = []
    monkeypatch.setattr(model_refusals, "record_model_refusal", lambda **kwargs: recorded.append(kwargs))
    _server(monkeypatch, _answer(404, BARE_404))

    with pytest.raises(OwnServerCallFailed) as failed:
        asyncio.run(LLMManager(config=_install_call()).generate_response(MESSAGES))

    assert str(failed.value).startswith("The model server at http://10.0.0.5:4040 answered \"not found\"")
    assert recorded == []


# ── the stream_options retry, and a reply that fails while it is read ──────


@pytest.mark.parametrize("second, reason", [
    (_answer(401, KEY_REFUSED), own_server_errors.KEY_REFUSED),
    (_unreachable, own_server_errors.CANNOT_CONNECT),
    (_answer(400, VLLM_TOOLS), own_server_errors.TOOLS_REFUSED),
])
def test_the_stream_options_retry_says_your_own_servers_sentence_too(monkeypatch, db, second, reason):
    seen, _built = _server(monkeypatch, _answer(400, STREAM_OPTIONS_REFUSED), second)

    error = _raised(_streamed, _install_call())

    assert str(error) == SENTENCES[reason]
    assert len(seen) == 2 and "stream_options" in seen[0][1] and "stream_options" not in seen[1][1]


def test_another_providers_stream_options_retry_fails_as_before(monkeypatch):
    seen, _built = _server(monkeypatch, _answer(400, STREAM_OPTIONS_REFUSED), _answer(401, KEY_REFUSED))
    llm_config = LLMConfig(provider=LLMProvider.OPENROUTER, model="vendor/some-model",
                           api_key="openrouter-" + "example")

    with pytest.raises(openai.AuthenticationError):
        _streamed(llm_config)
    assert len(seen) == 2


def _streamed_saying(llm_config, said):
    async def _collect(kind, text):
        said.append((kind, text))

    return asyncio.run(OpenAICompatibleProvider(llm_config).stream_response(MESSAGES, TOOLS, on_delta=_collect))


@pytest.mark.parametrize("cut, expected", [
    (httpx.ReadTimeout("timed out"), SENTENCES[own_server_errors.TIMEOUT]),
    (httpx.RemoteProtocolError("peer closed connection without sending complete message body"), DROPPED),
])
def test_a_reply_that_fails_while_it_is_read_says_your_own_servers_sentence(monkeypatch, db, cut, expected):
    _server(monkeypatch, _cut_short(cut))
    said = []

    with pytest.raises(OwnServerCallFailed) as failed:
        _streamed_saying(_install_call(), said)

    assert ("text", "Hel") in said  # the reply had started
    assert str(failed.value) == expected


def test_another_providers_reply_that_fails_while_it_is_read_fails_as_before(monkeypatch):
    _server(monkeypatch, _cut_short(httpx.RemoteProtocolError("peer closed connection")))
    llm_config = LLMConfig(provider=LLMProvider.OPENROUTER, model="vendor/some-model",
                           api_key="openrouter-" + "example")

    with pytest.raises(Exception) as failed:
        _streamed_saying(llm_config, [])

    assert not isinstance(failed.value, (OwnServerCallFailed, ProviderModelUnavailableError))


@pytest.mark.parametrize("error, after_start, reason", [
    (httpx.ReadTimeout("timed out"), True, own_server_errors.TIMEOUT),
    (httpx.ReadError("connection reset"), True, own_server_errors.CONNECTION_DROPPED),
    (httpx.ConnectError("connection refused"), False, own_server_errors.CANNOT_CONNECT),
])
def test_a_transport_error_is_read_by_when_it_happened(error, after_start, reason):
    assert own_server_errors.reason_for(error, MODEL, tools_sent=False, after_start=after_start) == reason


# ── request too large: the size the platform holds, when it can be read ────


def test_too_large_on_a_workspaces_own_server_names_that_servers_size(monkeypatch, sessions, db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, "qwen3-8b", window=WORKSPACE_WINDOW)
    _server(monkeypatch, _answer(400, LLAMA_CPP_TOO_LARGE))
    llm_config = _install_call(model="qwen3-8b", api_key=WORKSPACE_KEY, base_url=SAVED, endpoint_from_key=True)

    with usage_scope(workspace_id=workspace):
        error = _raised(_plain, llm_config)

    assert str(error) == (f"The model server at {SAVED_HOST} says this request is larger than qwen3-8b reads. "
                          f"Its size here is {WORKSPACE_WINDOW:,} tokens: check the server's.")


def test_too_large_with_no_row_to_read_is_said_without_a_number(monkeypatch, sessions):
    _server(monkeypatch, _answer(422, TGI_TOO_LARGE))
    error = _raised(_plain, _install_call())
    assert str(error) == f"The model server at {HOST} says this request is larger than {MODEL} reads."


def test_the_size_is_never_read_on_the_event_loop(monkeypatch, sessions):
    monkeypatch.setattr(database, "SessionLocal", lambda: pytest.fail("the database was read on the event loop"))

    async def _on_the_loop():
        return own_server_errors.held_window(_install_call())

    assert asyncio.run(_on_the_loop()) is None


def test_a_workspaces_own_server_with_no_workspace_known_reads_no_size(monkeypatch, sessions):
    monkeypatch.setattr(database, "SessionLocal", lambda: pytest.fail("another server's size was looked up"))
    assert own_server_errors.held_window(_install_call(base_url=SAVED, endpoint_from_key=True)) is None


def test_a_size_that_cannot_be_read_leaves_the_sentence_without_it(monkeypatch, db):
    def _broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "row_for_call", lambda *_a: _broken())
    assert own_server_errors.held_window(_install_call()) is None


# ── tools refused: no silent retry for your own server; OpenRouter's stays ──


@pytest.mark.parametrize("body, status", [(VLLM_TOOLS, 400), (OLLAMA_TOOLS, 400), (OPENROUTER_TOOLS, 404)])
def test_a_server_that_refuses_tools_gets_no_second_call_without_them(monkeypatch, db, body, status):
    seen, _built = _server(monkeypatch, _answer(status, body), _completed)

    error = _raised(_plain, _install_call())

    assert isinstance(error, OwnServerCallFailed) and error.reason == own_server_errors.TOOLS_REFUSED
    assert len(seen) == 1 and seen[0][1].get("tools")


def test_openrouters_tool_refusal_is_still_retried_without_tools(monkeypatch):
    seen, _built = _server(monkeypatch, _answer(404, OPENROUTER_TOOLS), _completed)
    llm_config = LLMConfig(provider=LLMProvider.OPENROUTER, model="meta-llama/llama-3.3-70b-instruct",
                           api_key="openrouter-" + "example")

    response = _plain(llm_config)

    assert response.content == "ok" and len(seen) == 2
    assert seen[0][1].get("tools") and "tools" not in seen[1][1] and "tool_choice" not in seen[1][1]


# ── nothing changes for the other providers on this client ─────────────────


@pytest.mark.parametrize("provider", [LLMProvider.OPENROUTER, LLMProvider.NVIDIA, LLMProvider.DEEPSEEK])
@pytest.mark.parametrize("answer, raised", [
    (_answer(401, KEY_REFUSED), openai.AuthenticationError),
    (_unreachable, openai.APIConnectionError),
    (_slow, openai.APITimeoutError),
    (_answer(400, VLLM_TOOLS), openai.BadRequestError),
    (_answer(400, VLLM_TOO_LARGE), openai.BadRequestError),
])
def test_the_other_providers_get_their_errors_as_before(monkeypatch, provider, answer, raised):
    seen, _built = _server(monkeypatch, answer)
    llm_config = LLMConfig(provider=provider, model="vendor/some-model", api_key="provider-" + "example")

    with pytest.raises(raised) as failed:
        _plain(llm_config)

    assert not isinstance(failed.value, OwnServerCallFailed) and len(seen) == 1


@pytest.mark.parametrize("provider", [LLMProvider.OPENROUTER, LLMProvider.NVIDIA, LLMProvider.DEEPSEEK])
def test_the_other_providers_model_not_found_is_worded_and_remembered_as_before(monkeypatch, provider):
    from core.llm import providers as registry

    _server(monkeypatch, _answer(404, {"error": {"message": f"Model not found: {MODEL}", "code": 404}}))
    llm_config = LLMConfig(provider=provider, model=MODEL, api_key="provider-" + "example")

    error = _raised(_plain, llm_config)

    label = registry.get_spec(provider.value).label
    assert isinstance(error, ProviderModelUnavailableError) and error.names_the_server is False
    assert str(error) == (f"{label} does not offer the model '{MODEL}' (any more). "
                          "Pick another model in the agent's Model tab.")
    assert error.definitive is True and model_refusals.remembers_refusals(provider.value)


# ── through the manager: nothing remembered, nothing reworded, nowhere else ─


@pytest.fixture
def manager_calls(monkeypatch, sessions):
    """The manager as a turn builds it; every provider it builds is recorded; nothing is tracked."""
    built = []
    original = LLMManager._create_provider

    def _recording(llm_config):
        built.append(llm_config.provider.value)
        return original(llm_config)

    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(_recording))
    monkeypatch.setattr(LLMManager, "_track_usage", lambda self, *_a, **_k: None)
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)
    return built


@pytest.mark.parametrize("reason", SIX)
def test_after_any_of_the_six_no_other_providers_client_is_built_or_called(monkeypatch, db, manager_calls, reason):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "openrouter-" + "example", raising=False)
    seen, built_clients = _server(monkeypatch, ANSWERS[reason])
    manager = LLMManager(config=_install_call())

    with pytest.raises(ValueError) as failed:
        asyncio.run(manager.generate_response(MESSAGES, TOOLS))

    assert str(failed.value) == SENTENCES[reason]
    assert manager_calls == [OWN]
    assert built_clients == [INSTALL_ADDRESS]
    assert len(seen) == 1 and all(url.startswith(INSTALL_ADDRESS) for url, _body in seen)


def _would_retire(sessions, recorded):
    """``record_model_refusal`` as it acts: the row deprecated, the agent stamped (here, on SQLite)."""
    def _record(**kwargs):
        recorded.append(kwargs)
        session = sessions()
        session.query(LLMModel).filter(LLMModel.model_id == kwargs["model"]).update({"status": "deprecated"})
        session.commit()
        session.close()
    return _record


def test_no_such_model_leaves_the_rows_status_and_the_agent_as_they_were(monkeypatch, sessions, db, manager_calls):
    workspace = add_workspace(db)
    agent = add_agent(db, workspace, "Ledger", MODEL)
    recorded = []
    monkeypatch.setattr(model_refusals, "record_model_refusal", _would_retire(sessions, recorded))
    _server(monkeypatch, _answer(404, OLLAMA_NOT_FOUND))
    manager = LLMManager(config=_install_call(), workspace_id=workspace, agent_id=agent.id)

    with pytest.raises(ProviderModelUnavailableError) as failed:
        asyncio.run(manager.generate_response(MESSAGES))

    assert failed.value.definitive is False and failed.value.provider == OWN
    assert recorded == []
    db.expire_all()
    assert db.query(LLMModel).filter(LLMModel.model_id == MODEL).one().status == own.ACTIVE
    stored = db.query(Agent).get(agent.id).model_config
    assert model_refusals.UNAVAILABLE_KEY not in stored
    assert model_refusals.unavailable_reason(db, SimpleNamespace(name="Ledger", model_config=stored,
                                                                 configuration={})) is None


def test_the_manager_never_rewords_your_own_servers_sentence(monkeypatch, sessions, manager_calls):
    """``Model '…' is unavailable or has been removed`` replaced any message with "404" in it; a server on
    port 4040 has "404" in its host."""
    session = sessions()
    add_install_model(session, MODEL)
    session.close()
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://10.0.0.5:4040/v1")
    _server(monkeypatch, _answer(404, VLLM_NOT_FOUND))

    with pytest.raises(ProviderModelUnavailableError) as failed:
        asyncio.run(LLMManager(config=_install_call()).generate_response(MESSAGES))

    assert str(failed.value) == f"The model server at http://10.0.0.5:4040 has no model called {MODEL}."


def test_a_refusal_from_your_own_server_is_never_recorded(monkeypatch):
    monkeypatch.setattr(database, "SessionLocal", lambda: pytest.fail("a refusal was recorded"))
    assert model_refusals.record_model_refusal(agent_id=7, provider=OWN, model=MODEL, said="not found") is None
    assert not model_refusals.remembers_refusals(OWN)
    assert all(model_refusals.remembers_refusals(other) for other in ("openrouter", "nvidia", "deepseek"))
