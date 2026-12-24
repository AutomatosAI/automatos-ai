"""With ``LLM_CLIENT_REUSE`` on, the clients that call through the OpenAI SDK share one SDK client
per key and address, as the Anthropic client does. Each provider object built its own before, so
every new manager's first call opened a new connection.

The SDK is a stand-in: no network, no database.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import core.llm.clients.shared_clients as sc
from config import config
from core.llm.clients import azure_client, grok_client, openai_client, openai_compatible_client
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_shared import openai_client as shared_openai_client
from core.llm.clients.search_recovery import SearchRecoveringClient

KEY, OTHER_KEY = "sk-test-one", "sk-test-two"


@pytest.fixture
def built(monkeypatch):
    """Reuse on; what each SDK client was built with, in order."""
    made = []

    def sdk(**kwargs):
        made.append(kwargs)
        return NS(chat=NS(completions=NS()), kwargs=kwargs)

    for module in (azure_client, grok_client, openai_client, openai_compatible_client):
        monkeypatch.setattr(module, "OpenAI", sdk)
    monkeypatch.setattr(config, "LLM_CLIENT_REUSE", True)
    monkeypatch.setattr(config, "LLM_CLIENT_KEEPALIVE_SECONDS", 0.0)
    sc.forget_clients()
    yield made
    sc.forget_clients()


def _openai(**kw):
    return openai_client.OpenAIProvider(LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o", **kw))


def _openrouter(**kw):
    return openai_compatible_client.OpenAICompatibleProvider(
        LLMConfig(provider=LLMProvider.OPENROUTER, model="acme/small", **kw))


def _grok(**kw):
    return grok_client.GrokProvider(LLMConfig(provider=LLMProvider.GROK, model="grok-4", **kw))


def _azure(**kw):
    return azure_client.AzureProvider(LLMConfig(
        provider=LLMProvider.AZURE, model="prod-chat", base_url="https://contoso.openai.azure.com", **kw))


MAKERS = pytest.mark.parametrize("make", [_openai, _openrouter, _grok, _azure])


@MAKERS
def test_two_providers_on_one_key_share_one_client(built, make):
    make(api_key=KEY)
    make(api_key=KEY)
    assert len(built) == 1

    make(api_key=OTHER_KEY)
    make(api_key=KEY, timeout=30)          # another time limit is another client
    assert [kwargs["api_key"] for kwargs in built] == [KEY, OTHER_KEY, KEY]


@MAKERS
def test_with_reuse_off_each_provider_builds_its_own(built, monkeypatch, make):
    monkeypatch.setattr(config, "LLM_CLIENT_REUSE", False)
    make(api_key=KEY)
    make(api_key=KEY)
    assert len(built) == 2 and not sc._clients


def test_each_provider_keeps_its_own_wrapper_around_the_shared_client(built):
    first, second = _openrouter(api_key=KEY), _openrouter(api_key=KEY)
    assert isinstance(first.client, SearchRecoveringClient) and first.client is not second.client
    assert first.client._client is second.client._client


def test_a_client_built_on_its_own_http_client_is_never_shared(built):
    """A call to an address a workspace saved goes out on a client pinned to that address."""
    def sdk(**kwargs):
        return NS(kwargs=kwargs)

    pinned = {"api_key": KEY, "base_url": "https://models.example.com/v1", "http_client": object()}
    assert shared_openai_client(sdk, **pinned) is not shared_openai_client(sdk, **pinned)
    assert not sc._clients


def test_a_token_function_is_shared_under_its_name():
    def sdk(**kwargs):
        return NS(kwargs=kwargs)

    def ask(name):
        return shared_openai_client(sdk, credential=name, api_key=lambda: "token", base_url="https://a.example/")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "LLM_CLIENT_REUSE", True)
        sc.forget_clients()
        try:
            assert ask("entra") is ask("entra")
            assert callable(ask("entra").kwargs["api_key"])
            assert ask(None) is not ask(None)
        finally:
            sc.forget_clients()


def test_the_keepalive_setting_lengthens_the_pools_idle_time(built, monkeypatch):
    monkeypatch.setattr(config, "LLM_CLIENT_KEEPALIVE_SECONDS", 90.0)
    _openai(api_key=KEY)

    pool = built[0]["http_client"]._transport._pool
    assert (pool._keepalive_expiry, pool._max_connections, pool._max_keepalive_connections) == (90.0, 1000, 100)
