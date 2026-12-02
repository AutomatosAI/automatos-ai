"""PRD-287 Wave 1 fix round: a key check nobody watches is bounded, and leaves nothing open.

* Every key check closes the SDK client it built when the check ends, pass or fail: OpenAI's,
  Anthropic's, the OpenAI-compatible providers', Azure's (and the pinned HTTP client of a key's own
  Azure endpoint), and the models list a server's address is asked for. (Google's check already closes
  its client: ``test_1169_google_genai_sdk``.)
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from core.llm import key_check

RAW_KEY = "sk-prd287-bounded-example-0000"
AZURE_RESOURCE = "https://example.openai.azure.com"


class _Refused(Exception):
    def __init__(self, status: int):
        super().__init__(f"Error code: {status}")
        self.status_code = status


class _Client:
    """An SDK client: ``models.list`` answers or raises; ``close`` is counted."""

    built: list = []
    fails = False

    def __init__(self, **kwargs):
        self.kwargs, self.closed = kwargs, 0
        self.models = SimpleNamespace(list=self._list)
        _Client.built.append(self)

    def _list(self):
        if _Client.fails:
            raise _Refused(401)
        return SimpleNamespace(data=[])

    def close(self):
        self.closed += 1


@pytest.fixture
def sdk(monkeypatch):
    """Fake ``openai`` and ``anthropic`` modules whose clients are ``_Client``."""
    monkeypatch.setattr(_Client, "built", [])
    monkeypatch.setattr(_Client, "fails", False)
    openai_module = types.ModuleType("openai")
    openai_module.OpenAI = _Client
    anthropic_module = types.ModuleType("anthropic")
    anthropic_module.Anthropic = _Client
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setitem(sys.modules, "anthropic", anthropic_module)
    return _Client


def _run(check, provider: str, base_url=None, fails: bool = False):
    _Client.fails = fails
    if fails:
        with pytest.raises(_Refused):
            check(provider, RAW_KEY, base_url)
        return None
    return check(provider, RAW_KEY, base_url)


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
@pytest.mark.parametrize("check, provider", [
    (key_check._check_openai, "openai"),
    (key_check._check_anthropic, "anthropic"),
    (key_check._check_openai_compatible, "openrouter"),
])
def test_each_check_closes_the_sdk_client_it_built(sdk, check, provider, fails):
    answer = _run(check, provider, fails=fails)
    assert answer in (None, key_check.KEY_VALID)
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_azure_check_of_the_installs_endpoint_closes_its_client(sdk, monkeypatch, fails):
    monkeypatch.setattr(key_check.config, "AZURE_OPENAI_ENDPOINT", AZURE_RESOURCE)
    _run(key_check._check_azure, "azure", fails=fails)
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_azure_check_of_a_keys_own_endpoint_closes_the_pinned_client_too(sdk, monkeypatch, fails):
    from core.llm import byok_endpoint

    pinned = SimpleNamespace(closed=0)
    pinned.close = lambda: setattr(pinned, "closed", pinned.closed + 1)
    monkeypatch.setattr(byok_endpoint, "endpoint_http_client", lambda timeout, guarded=None, limits=None: pinned)

    _run(key_check._check_azure, "azure", base_url=AZURE_RESOURCE, fails=fails)

    assert sdk.built[0].kwargs["http_client"] is pinned
    assert sdk.built[0].closed >= 1 and pinned.closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_models_list_a_servers_address_is_asked_for_closes_its_client(sdk, fails):
    from core.llm.clients.models_list import fetch_model_list

    _Client.fails = fails
    if fails:
        with pytest.raises(_Refused):
            fetch_model_list("https://models.example.com/v1", RAW_KEY, 5.0)
    else:
        assert fetch_model_list("https://models.example.com/v1", RAW_KEY, 5.0).data == []
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1
