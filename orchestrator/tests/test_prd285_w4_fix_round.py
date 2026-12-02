"""PRD-285 US-401 (§5.6, §5.12): how a call to a workspace's own model server behaves on a shared install.

- **A refused address is said once.** Before each model call to a workspace's own server on a guarded
  edition, its address is looked up once; one the guard refuses is never sent, and the SDK never tries it
  again. A real failure to connect to a public address keeps the SDK's own retries.
- **One helper** (``byok_endpoint.pinned_kwargs``) hands the pinned client to Azure's client and to this
  provider's; Azure's gets no call limits.
- **The short calls close their client**: the key check, the Test button and the models list.
- **The address check at save runs off the event loop**, in the request's context.
- **One general sentence at save** for this provider when the guard refuses the name; the reason is in
  the server log. Azure's sentences are word for word as before.
- **A workspace key that cannot be read for its address** refuses the call with the key-unreadable
  sentence; the call never goes to the install's server. A key saved with no address on purpose keeps
  using the install's server, and Azure keeps its config as it is.

No network: DNS is faked through ``web_access._getaddrinfo`` and the transport below the pin is replaced.
"""
from __future__ import annotations

import asyncio
import contextvars
import threading
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi import HTTPException

import api.user_api_keys as uak
import core.llm.byok_endpoint as be
import core.llm.key_resolver as kr
import core.security.web_access as web_access
from config import config
from core.llm import endpoint_check, own_server_errors, own_server_limits
from core.llm.clients import azure_client
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.llm.manager import LLMManager
from core.llm.own_server_errors import OwnServerCallFailed
from core.llm.own_server_models import KEY_UNREADABLE
from core.security.pinned_http import PinnedTransport
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns

OWN = "own_server"
NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
HOST = f"https://{NAME}"
AZURE_V1 = "https://contoso.openai.azure.com/openai/v1/"
INSTALL_ADDRESS = "http://install-server:8000/v1"
INSTALL_KEY = "install-" + "only-example"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
PRIVATE_IP = "10.0.0.5"
MESSAGES = [{"role": "user", "content": "hi"}]
COMPLETION = {
    "id": "c-1", "object": "chat.completion", "created": 0, "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}


@pytest.fixture
def install(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)


@pytest.fixture(params=("saas", "enterprise"))
def guarded(monkeypatch, request, install):
    monkeypatch.setattr(config, "AUTH_EDITION", request.param)
    return request.param


@pytest.fixture
def lookups(monkeypatch):
    """``lookups.point(ip)`` resolves the server's name to ``ip``; ``lookups.names`` lists each lookup."""
    names = []

    def _point(ip: str) -> None:
        fake_dns(monkeypatch, {NAME: ip})
        answer = web_access._getaddrinfo
        monkeypatch.setattr(web_access, "_getaddrinfo", lambda host, *a, **k: names.append(host) or answer(host, *a, **k))

    _point(PUBLIC_IP)
    return SimpleNamespace(point=_point, names=names)


@pytest.fixture
def server(monkeypatch):
    sent = []
    reply = {"answer": lambda: httpx.Response(200, json=COMPLETION)}

    def _send(_transport, request):
        sent.append(request)
        return reply["answer"]()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _send)
    monkeypatch.setattr(openai._base_client.SyncAPIClient, "_sleep_for_retry", lambda *_a, **_k: None)
    return SimpleNamespace(sent=sent, reply=reply)


def _workspace_call(address: str = ADDRESS) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY, base_url=address,
                     endpoint_from_key=True)


# ── a refused address is said once, and never retried by the SDK ───────────


def test_a_refused_address_is_looked_up_once_and_nothing_is_sent_with_the_sdks_own_retries(guarded, lookups,
                                                                                           server):
    provider = OpenAICompatibleProvider(_workspace_call())   # the real SDK, its default retries kept
    assert provider.client._client.max_retries > 0
    lookups.point(PRIVATE_IP)
    lookups.names.clear()

    for call in (lambda: provider.generate_response_sync(MESSAGES),
                 lambda: asyncio.run(provider.generate_response(MESSAGES)),
                 lambda: asyncio.run(provider.stream_response(MESSAGES))):
        with pytest.raises(OwnServerCallFailed) as refused:
            call()
        assert refused.value.reason == own_server_errors.ADDRESS_REFUSED
        assert str(refused.value) == endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=HOST)
        assert lookups.names == [NAME] and server.sent == []
        lookups.names.clear()


def test_a_public_server_that_does_not_answer_keeps_the_sdks_retries(guarded, lookups, server):
    def _refused():
        raise httpx.ConnectError("connection refused")

    server.reply["answer"] = _refused
    provider = OpenAICompatibleProvider(_workspace_call())

    with pytest.raises(OwnServerCallFailed) as failed:
        provider.generate_response_sync(MESSAGES)

    assert failed.value.reason == own_server_errors.CANNOT_CONNECT
    assert len(server.sent) == provider.client._client.max_retries + 1


# ── one helper hands the pinned client to both providers ────────────────────


def test_azure_and_your_own_server_take_the_pinned_client_from_one_helper(monkeypatch, guarded):
    asked = []
    real = be.pinned_kwargs
    monkeypatch.setattr(be, "pinned_kwargs", lambda *a, **k: asked.append((a, k)) or real(*a, **k))
    fake = lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace()))  # noqa: E731
    monkeypatch.setattr(azure_client, "OpenAI", fake)
    monkeypatch.setattr(oc, "OpenAI", fake)

    azure_client.AzureProvider(LLMConfig(provider=LLMProvider.AZURE, model="prod-chat", api_key="k",
                                         base_url=AZURE_V1, endpoint_from_key=True))
    OpenAICompatibleProvider(_workspace_call())

    (azure_args, azure_kwargs), (own_args, own_kwargs) = asked
    assert azure_args[0] is True and azure_kwargs == {}
    assert own_args[0] is True and own_kwargs["limits"] == own_server_limits.workspace_call_limits()
    assert not hasattr(azure_client.AzureProvider, "_pinned") and not hasattr(OpenAICompatibleProvider, "_pinned")


# ── the short calls close their client ──────────────────────────────────────


def test_the_key_check_and_the_test_button_close_their_pinned_client(monkeypatch, guarded):
    from core.llm.clients import models_list

    handed = []
    monkeypatch.setattr(models_list, "fetch_model_list",
                        lambda _address, _key, _timeout, http_client=None: handed.append(http_client)
                        or SimpleNamespace(data=[]))

    assert asyncio.run(uak._validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS)).valid is True

    (client,) = handed
    assert isinstance(client._transport, PinnedTransport) and client.is_closed
    assert client._transport.limits == own_server_limits.check_limits()


def test_the_models_list_closes_its_pinned_client(monkeypatch, guarded):
    import api.own_server_models as osm

    handed = []
    monkeypatch.setattr(osm, "_workspace", lambda _ctx: "ws-1")
    monkeypatch.setattr(osm, "_workspace_server", lambda _db, _ws: (ADDRESS, WORKSPACE_KEY))
    monkeypatch.setattr(osm.endpoint_check, "list_models_at",
                        lambda _address, _key, _timeout, http_client: handed.append(http_client) or [])
    monkeypatch.setattr(osm.own, "added_names", lambda _db, _ws: set())

    assert osm.available_models(ctx=SimpleNamespace(), db=None)["models"] == []

    (client,) = handed
    assert isinstance(client._transport, PinnedTransport) and client.is_closed
    assert client._transport.limits == own_server_limits.check_limits()


# ── the address check at save runs off the event loop ───────────────────────


def test_saving_a_key_checks_its_address_off_the_event_loop_in_the_requests_context(monkeypatch, guarded):
    request_marker = contextvars.ContextVar("prd285_w4_request_marker", default=None)
    seen = []

    def _checked(provider, raw):
        seen.append((threading.get_ident(), request_marker.get(), provider, raw))
        raise HTTPException(400, "stopped after the address check")

    monkeypatch.setattr(uak, "_key_endpoint", _checked)
    body = uak.ApiKeyCreate(provider=OWN, api_key="", base_url=ADDRESS)

    async def _save():
        request_marker.set("this request")
        return await uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=None)

    with pytest.raises(HTTPException):
        asyncio.run(_save())

    ((thread, marker, provider, raw),) = seen
    assert thread != threading.get_ident() and marker == "this request" and (provider, raw) == (OWN, ADDRESS)


# ── one general sentence at save for this provider ──────────────────────────


def test_a_refused_name_gets_one_general_sentence_and_the_reason_goes_to_the_log(guarded, lookups, caplog):
    lookups.point(PRIVATE_IP)
    with caplog.at_level("INFO", logger=be.logger.name):
        with pytest.raises(HTTPException) as refused:
            uak._key_endpoint(OWN, ADDRESS)
    assert refused.value.detail == be.OWN_ADDRESS_REFUSED == (
        "The address can't be used: this install calls only a public https:// address it can look up.")
    assert "blocked range" in caplog.text
    with pytest.raises(HTTPException) as unknown:   # a name with no answer at all reads the same
        uak._key_endpoint(OWN, f"https://unknown.{NAME}/v1")
    assert unknown.value.detail == be.OWN_ADDRESS_REFUSED
    with pytest.raises(HTTPException) as plain_http:   # plain http keeps its own sentence
        uak._key_endpoint(OWN, f"http://{NAME}/v1")
    assert plain_http.value.detail == "The address must start with https://."


def test_azures_save_sentences_are_word_for_word_as_before(guarded, lookups):
    lookups.point(PRIVATE_IP)
    with pytest.raises(be.EndpointRefused) as refused:
        be.clean_endpoint("azure", f"https://{NAME}")
    assert str(refused.value).startswith("The endpoint can't be used: ") and "blocked range" in str(refused.value)


# ── a workspace key that cannot be read for its address ─────────────────────


@pytest.fixture
def no_database(monkeypatch):
    import core.database.database as database

    monkeypatch.setattr(database, "SessionLocal", lambda: SimpleNamespace(close=lambda: None))


def _read_as(monkeypatch, provider: str, answer) -> None:
    """The workspace's own key for ``provider``, read for its address, gives ``answer``."""
    monkeypatch.setattr(kr, "_byok_key", lambda _db, name, _ws: answer if name == provider else None)


def _byok_manager(provider: LLMProvider) -> LLMManager:
    return LLMManager(config=LLMConfig(provider=provider, model=MODEL, api_key=WORKSPACE_KEY), workspace_id="ws-1",
                      is_byok=True)


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_an_unreadable_key_refuses_the_call_and_never_sends_it_to_the_installs_server(monkeypatch, install,
                                                                                     no_database, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    _read_as(monkeypatch, OWN, kr.OwnKeyLookupFailed(provider=OWN))
    monkeypatch.setattr(oc, "OpenAI", lambda **_kw: pytest.fail("a client was built for some address"))

    manager = _byok_manager(LLMProvider.OWN_SERVER)
    assert (manager.config.base_url, manager.config.endpoint_from_key) == (None, True)

    provider = OpenAICompatibleProvider(manager.config)
    for call in (lambda: provider.generate_response_sync(MESSAGES),
                 lambda: asyncio.run(provider.generate_response(MESSAGES)),
                 lambda: asyncio.run(provider.stream_response(MESSAGES))):
        with pytest.raises(OwnServerCallFailed) as refused:
            call()
        assert (str(refused.value), refused.value.reason) == (KEY_UNREADABLE, own_server_errors.KEY_UNREADABLE)


def test_a_key_saved_with_no_address_still_uses_the_installs_server(monkeypatch, install, no_database):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _read_as(monkeypatch, OWN, kr.ResolvedKey(api_key=WORKSPACE_KEY, source="byok", is_byok=True, provider=OWN))
    built = []
    monkeypatch.setattr(oc, "OpenAI", lambda **kwargs: built.append(kwargs) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))

    manager = _byok_manager(LLMProvider.OWN_SERVER)
    OpenAICompatibleProvider(manager.config)

    assert (manager.config.base_url, manager.config.endpoint_from_key) == (None, False)
    assert (built[0]["base_url"], built[0]["api_key"]) == (INSTALL_ADDRESS, WORKSPACE_KEY)


def test_azure_keeps_its_config_when_its_key_cannot_be_read_for_its_endpoint(monkeypatch, guarded, no_database):
    _read_as(monkeypatch, "azure", kr.OwnKeyLookupFailed(provider="azure"))

    manager = _byok_manager(LLMProvider.AZURE)

    assert (manager.config.base_url, manager.config.endpoint_from_key) == (None, False)
    assert kr.byok_endpoint("azure", "ws-1") is None
