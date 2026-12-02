"""PRD-285 US-401 (§5.2, §5.12): a workspace's own model server on a shared install, the guard and the pin.

Waves 1 to 3 refused a workspace's own server where the edition guards a workspace's endpoint (``saas``,
``enterprise``), because an address checked only when it is saved can resolve somewhere else by the time
it is called. That refusal is gone. In its place, the rule Azure's key already lives by (#873):

- **at save** (``byok_endpoint.clean_endpoint``): the address must be https, and must not resolve into a
  private, loopback, link-local or metadata range, or a ``WEB_ACCESS_DENY`` host. The sentence calls it
  an "address", as this provider's screens do; Azure's still says "endpoint";
- **at call** (``pinned_http.PinnedTransport``): every request to a workspace's address, streamed or
  not, and the key check, the Test button and the models list too, is resolved and checked again and
  sent to exactly the address checked, over https, with redirects off. A name that resolved publicly at
  save and privately at call is refused before any connection, and the person reads why.

On ``local`` nothing is pinned and any address is kept as typed. The install's own address
(``OWN_MODEL_BASE_URL``) is the operator's and is never pinned.

The acceptance check of US-401: "An address that resolves to a private range is refused at save, and a
public name that later resolves to a private range is refused at call."

No network: DNS is faked through ``web_access._getaddrinfo``; the transport below the pin is replaced, so
a test sees every connection the pin would open, and a refusal opens none.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi import HTTPException

import api.user_api_keys as uak
import core.llm.byok_endpoint as be
import core.llm.key_resolver as kr
from config import config
from core.llm import endpoint_check, key_check, own_server_errors
from core.llm import providers as registry
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.llm.manager import LLMManager
from core.llm.own_server_errors import OwnServerCallFailed
from core.security.pinned_http import AddressRefused, PinnedTransport, refused_by_the_pin
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns

OWN = "own_server"
GUARDED = ("saas", "enterprise")
NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
HOST = f"https://{NAME}"
PRIVATE_ADDRESS = "http://10.0.0.5:8000/v1"
INSTALL_ADDRESS = "http://install-server:8000/v1"
INSTALL_KEY = "install-" + "only-example"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
CALL_TIMEOUT = 42
PRIVATE_IP = "10.0.0.5"
COMPLETION = {
    "id": "c-1", "object": "chat.completion", "created": 0, "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
def dns(monkeypatch):
    """``dns(ip)``: the workspace's server name resolves to ``ip`` from now on."""
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)

    def _point(ip: str) -> None:
        fake_dns(monkeypatch, {NAME: ip})

    _point(PUBLIC_IP)
    return _point


@pytest.fixture
def install(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")


@pytest.fixture(params=GUARDED)
def guarded(monkeypatch, request, install):
    monkeypatch.setattr(config, "AUTH_EDITION", request.param)
    return request.param


@pytest.fixture
def local(monkeypatch, install):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def server(monkeypatch):
    """Below the pin: records each request the pin sends on and answers a completion (or ``answer``)."""
    sent = []
    reply = {"response": lambda: httpx.Response(200, json=COMPLETION)}

    def _send(_transport, request):
        sent.append(request)
        return reply["response"]()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _send)
    return SimpleNamespace(sent=sent, reply=reply)


@pytest.fixture
def no_retries(monkeypatch):
    """The real SDK with the client's own arguments (the pinned ``http_client`` included), no retries; the
    client's own ``max_retries``, where it gives one, is kept."""
    monkeypatch.setattr(oc, "OpenAI", lambda **kwargs: openai.OpenAI(**{"max_retries": 0, **kwargs}))


def _workspace_call(key=WORKSPACE_KEY, address=ADDRESS) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=key, base_url=address,
                     endpoint_from_key=True, timeout=CALL_TIMEOUT)


def _built_with(monkeypatch, llm_config) -> dict:
    """The arguments the client gives the SDK for ``llm_config``."""
    built = []
    monkeypatch.setattr(oc, "OpenAI", lambda **kwargs: built.append(kwargs) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))
    OpenAICompatibleProvider(llm_config)
    assert len(built) == 1
    return built[0]


# ── (a) at save, on a guarded edition ───────────────────────────────────────


def test_at_save_an_address_that_resolves_privately_is_refused_with_the_sentence(guarded, dns, caplog):
    dns(PRIVATE_IP)
    with caplog.at_level("INFO", logger=be.logger.name), pytest.raises(be.EndpointRefused) as refused:
        be.clean_endpoint(OWN, ADDRESS)
    # One general sentence for this provider; how the name resolved is in the server log only.
    assert str(refused.value) == be.OWN_ADDRESS_REFUSED
    assert "blocked range" not in str(refused.value) and "blocked range" in caplog.text
    with pytest.raises(HTTPException) as answered:
        uak._key_endpoint(OWN, ADDRESS)
    assert (answered.value.status_code, answered.value.detail) == (400, be.OWN_ADDRESS_REFUSED)


@pytest.mark.parametrize("address", ["http://models.example.com/v1", PRIVATE_ADDRESS])
def test_at_save_a_plain_http_address_is_refused_with_the_sentence(guarded, dns, address):
    with pytest.raises(HTTPException) as answered:
        uak._key_endpoint(OWN, address)
    assert (answered.value.status_code, answered.value.detail) == (400, "The address must start with https://.")


@pytest.mark.parametrize("address", ["https://169.254.169.254/v1", "https://127.0.0.1:8000/v1",
                                     "https://10.0.0.5:8000/v1"])
def test_at_save_the_metadata_loopback_and_private_ranges_are_refused(guarded, dns, address):
    with pytest.raises(be.EndpointRefused) as refused:
        be.clean_endpoint(OWN, address)
    assert str(refused.value) == be.OWN_ADDRESS_REFUSED


def test_at_save_a_public_https_address_is_kept_as_typed_and_one_is_required(guarded, dns):
    assert be.clean_endpoint(OWN, f"  {ADDRESS}  ") == ADDRESS
    assert be.endpoint_required(OWN) is True   # the install's own address never stands in here


def test_azures_sentences_still_say_endpoint(guarded, dns):
    dns(PRIVATE_IP)
    with pytest.raises(be.EndpointRefused, match="^The endpoint can't be used: .*blocked range"):
        be.clean_endpoint("azure", f"https://{NAME}")
    with pytest.raises(be.EndpointRefused, match="^The endpoint must start with https://"):
        be.clean_endpoint("azure", f"http://{NAME}")


# ── (b) at call, on a guarded edition ───────────────────────────────────────


def test_the_client_for_a_workspaces_address_is_built_on_the_pinned_transport(monkeypatch, guarded):
    built = _built_with(monkeypatch, _workspace_call())
    client = built["http_client"]
    assert isinstance(client._transport, PinnedTransport) and client.follow_redirects is False
    assert built["timeout"] == float(CALL_TIMEOUT) and client.timeout == httpx.Timeout(float(CALL_TIMEOUT))
    assert built["base_url"] == ADDRESS and built["api_key"] == WORKSPACE_KEY


def test_every_request_of_the_client_goes_through_that_one_pinned_client(monkeypatch, guarded):
    # The web-search wrapper (F264) and the streamed path use the one SDK client built above.
    monkeypatch.setattr(oc, "OpenAI", lambda **kwargs: openai.OpenAI(**{"max_retries": 0, **kwargs}))
    provider = OpenAICompatibleProvider(_workspace_call())
    assert isinstance(provider.client._client._client._transport, PinnedTransport)


def test_a_name_public_at_save_and_private_at_call_is_refused_before_any_connection(guarded, dns, server,
                                                                                    no_retries):
    assert be.clean_endpoint(OWN, ADDRESS) == ADDRESS   # public when saved
    dns(PRIVATE_IP)                                     # private when called
    provider = OpenAICompatibleProvider(_workspace_call())

    with pytest.raises(OwnServerCallFailed) as refused:
        provider.generate_response_sync(MESSAGES)

    assert server.sent == []
    assert refused.value.reason == own_server_errors.ADDRESS_REFUSED
    assert str(refused.value) == endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=HOST)


def test_the_streamed_and_the_async_calls_are_refused_the_same_way(guarded, dns, server, no_retries):
    dns(PRIVATE_IP)
    provider = OpenAICompatibleProvider(_workspace_call())
    for call in (lambda: provider.stream_response(MESSAGES), lambda: provider.generate_response(MESSAGES)):
        with pytest.raises(OwnServerCallFailed) as refused:
            asyncio.run(call())
        assert refused.value.reason == own_server_errors.ADDRESS_REFUSED
    assert server.sent == []


def test_a_public_name_is_called_at_the_checked_address_with_the_workspaces_key(guarded, dns, server, no_retries):
    response = OpenAICompatibleProvider(_workspace_call(key=None)).generate_response_sync(MESSAGES)

    assert response.content == "ok" and len(server.sent) == 1
    request = server.sent[0]
    assert request.url.host == PUBLIC_IP and request.url.path == "/v1/chat/completions"
    assert request.headers["Host"] == NAME and request.extensions["sni_hostname"] == NAME
    # The key is optional: no key sends the placeholder, never the install's key (§5.2, §5.3).
    assert request.headers["authorization"] == f"Bearer {registry.NO_KEY_PLACEHOLDER}"


def test_a_plain_http_address_saved_before_the_guard_is_never_called_in_clear(guarded, dns, server, no_retries):
    # A row saved on local and read now: http to a public name is still refused by the pin.
    provider = OpenAICompatibleProvider(_workspace_call(address=f"http://{NAME}/v1"))
    with pytest.raises(OwnServerCallFailed) as refused:
        provider.generate_response_sync(MESSAGES)
    assert server.sent == [] and refused.value.reason == own_server_errors.ADDRESS_REFUSED


# ── (c) redirects are off ───────────────────────────────────────────────────


def test_a_redirect_from_the_server_is_never_followed(guarded, dns, server, no_retries):
    server.reply["response"] = lambda: httpx.Response(
        302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})

    with pytest.raises(openai.APIError):
        OpenAICompatibleProvider(_workspace_call()).generate_response_sync(MESSAGES)

    assert len(server.sent) == 1 and server.sent[0].url.host == PUBLIC_IP


# ── (d) local: nothing pinned, any address as typed; the install's address is never pinned ──


def test_on_local_nothing_is_pinned_and_any_address_is_kept_as_typed(monkeypatch, local):
    assert be.clean_endpoint(OWN, PRIVATE_ADDRESS) == PRIVATE_ADDRESS
    assert "http_client" not in _built_with(monkeypatch, _workspace_call(address=PRIVATE_ADDRESS))
    assert be.endpoint_http_client(15.0) is None


def test_the_installs_own_address_is_never_pinned(monkeypatch, guarded):
    built = _built_with(monkeypatch, LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=None))
    assert "http_client" not in built
    assert (built["base_url"], built["api_key"]) == (INSTALL_ADDRESS, INSTALL_KEY)


# ── the refusal is found behind the SDK's own error ─────────────────────────


def test_the_pins_refusal_is_found_behind_the_sdks_error_and_nothing_else_is():
    request = httpx.Request("GET", ADDRESS)
    refusal = AddressRefused("blocked", request=request)
    try:
        try:
            raise refusal
        except AddressRefused as inner:
            raise openai.APIConnectionError(request=request) from inner
    except openai.APIConnectionError as outer:
        assert refused_by_the_pin(outer)
    assert not refused_by_the_pin(httpx.ConnectError("connection refused", request=request))
    assert not refused_by_the_pin(None)


def test_the_sentence_fits_a_chat_turns_error_with_a_long_host():
    from consumers.chatbot.turn_errors import RAW_MESSAGE_CHARS

    long_host = "https://" + "m" * 32   # a 40-character host, as the other sentences are measured
    assert len(endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=long_host)) < RAW_MESSAGE_CHARS


# ── every other path that calls a workspace's address ───────────────────────


def test_the_key_check_and_the_test_button_go_through_the_pinned_client(monkeypatch, guarded):
    from core.llm.clients import models_list

    handed = []
    monkeypatch.setattr(models_list, "fetch_model_list",
                        lambda address, key, timeout, http_client=None: handed.append((address, http_client))
                        or SimpleNamespace(data=[]))

    result = asyncio.run(uak.validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS))

    assert result.valid is True
    ((address, client),) = handed
    assert address == ADDRESS and isinstance(client._transport, PinnedTransport)
    assert client.timeout == httpx.Timeout(key_check.AZURE_CHECK_TIMEOUT_SECONDS)


def test_the_key_check_of_a_private_address_says_what_the_pin_did(guarded, dns, server):
    dns(PRIVATE_IP)
    result = asyncio.run(uak.validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS))
    assert result.valid is False and server.sent == []
    assert result.message == endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=HOST)


def test_the_models_list_goes_through_the_pinned_client(monkeypatch, guarded):
    import api.own_server_models as osm

    handed = []

    def _list(address, key, timeout, http_client=None):
        handed.append(http_client)
        raise endpoint_check.KeyCheckFailed("stopped here: only the client handed over is looked at")

    monkeypatch.setattr(osm, "_workspace", lambda _ctx: "ws-1")
    monkeypatch.setattr(osm, "_workspace_server", lambda _db, _ws: (ADDRESS, WORKSPACE_KEY))
    monkeypatch.setattr(osm.endpoint_check, "list_models_at", _list)

    with pytest.raises(HTTPException):
        osm.available_models(ctx=SimpleNamespace(), db=None)

    assert isinstance(handed[0]._transport, PinnedTransport)
    assert handed[0].timeout == httpx.Timeout(osm.LIST_TIMEOUT_SECONDS)


def test_a_byok_manager_marks_the_saved_address_and_its_client_is_pinned(monkeypatch, guarded):
    # The chat, mission and spoken-turn paths build an LLMManager from the workspace's key alone.
    monkeypatch.setattr(kr, "byok_endpoint", lambda provider, _ws: ADDRESS if provider == OWN else None)
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY),
                         workspace_id="ws-1", is_byok=True)

    assert (manager.config.base_url, manager.config.endpoint_from_key) == (ADDRESS, True)
    assert isinstance(_built_with(monkeypatch, manager.config)["http_client"]._transport, PinnedTransport)


@pytest.mark.parametrize("service", ["decision_adapter", "memory_integration"])
def test_the_settings_path_never_reads_a_workspaces_address(monkeypatch, guarded, service):
    # The decision engine and memory distilling run through ``create_llm_manager``: the install's server,
    # the install's key, never a workspace's address (PRD-285 W3, settings tiers).
    from core.llm import manager as llm_manager

    monkeypatch.setattr(llm_manager, "get_system_setting", lambda _c, _k, default=None: default)
    monkeypatch.setattr(kr, "byok_endpoint", lambda *_a: pytest.fail("a workspace's address was read"))
    monkeypatch.setattr(kr, "own_key_row", lambda *_a: pytest.fail("a workspace's key was read"))

    built = LLMManager(service_name=service, provider=OWN, model=MODEL, workspace_id="ws-1").config

    assert (built.base_url, built.api_key, built.endpoint_from_key) == (INSTALL_ADDRESS, INSTALL_KEY, False)
    assert "http_client" not in _built_with(monkeypatch, built)
