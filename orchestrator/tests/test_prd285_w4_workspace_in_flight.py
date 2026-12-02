"""PRD-285 §5.12 (US-401): the calls in flight to a workspace's own model server are counted per workspace.

- The count is kept for the workspace that owns the address: two workspaces calling one address are
  counted apart, and one workspace calling two addresses is counted once.
- The workspace rides with the address: ``byok_endpoint.with_key_endpoint`` sets ``endpoint_owner`` beside
  ``endpoint_from_key``, and the provider's limits carry it. The key check and the Test button name their
  workspace (``own_server_limits.checks_for``), and the models list passes its own.
- One workspace's limit is ``OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT`` (4), never more than a quarter of the
  ``OWN_MODEL_WORKSPACE_CALL_THREADS`` pool (16).

No network: DNS is faked and the transport below the pin is replaced.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

import api.user_api_keys as uak
import core.llm.key_resolver as kr
from config import config
from core.llm import own_server_limits
from core.llm.byok_endpoint import with_key_endpoint
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.security import pinned_http
from core.security.call_limits import CallLimits, TooManyCalls
from tests.helpers_outbound_dns import PUBLIC_IP, fake_dns
from tests.helpers_own_server_calls import Chunks

OWN = "own_server"
NAME = "models.example.com"
ADDRESS = f"https://{NAME}/v1"
OTHER_ADDRESS = "https://93.184.216.35/v1"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
ONE, TWO = "ws-one", "ws-two"


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)
    fake_dns(monkeypatch, {NAME: PUBLIC_IP})


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda _transport, _request: httpx.Response(200, stream=Chunks([b"{}"])))


def _client(owner: str) -> httpx.Client:
    return pinned_http.pinned_client(15.0, limits=CallLimits(max_seconds=30.0, max_bytes=1024, in_flight=1,
                                                             owner=owner))


def _held(client: httpx.Client, address: str) -> httpx.Response:
    """A call still answering: its headers are in, its body unread."""
    return client.send(client.build_request("GET", f"{address}/models"), stream=True)


# ── counted per workspace ───────────────────────────────────────────────────


def test_two_workspaces_calling_one_address_are_counted_apart(guarded, server):
    one, two = _client(ONE), _client(TWO)
    answering = _held(one, ADDRESS)
    try:
        with pytest.raises(TooManyCalls):
            one.get(f"{ADDRESS}/models")
        assert two.get(f"{ADDRESS}/models").status_code == 200
    finally:
        answering.close()
    assert one.get(f"{ADDRESS}/models").status_code == 200


def test_one_workspace_calling_two_addresses_is_counted_once(guarded, server):
    one = _client(ONE)
    answering = _held(one, ADDRESS)
    try:
        with pytest.raises(TooManyCalls):
            one.get(f"{OTHER_ADDRESS}/models")
        assert pinned_http.IN_FLIGHT.taken(pinned_http.slot_key(one._transport.limits, httpx.URL(OTHER_ADDRESS))) == 1
    finally:
        answering.close()
    assert pinned_http.IN_FLIGHT.taken(pinned_http.slot_key(one._transport.limits, httpx.URL(ADDRESS))) == 0


# ── the workspace rides with the address ────────────────────────────────────


def _own_config(**changes) -> LLMConfig:
    return replace(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=WORKSPACE_KEY), **changes)


def test_a_workspaces_address_carries_its_workspace(monkeypatch):
    monkeypatch.setattr(kr, "byok_endpoint", lambda _provider, _ws: ADDRESS)
    found = with_key_endpoint(_own_config(), ONE)
    assert (found.base_url, found.endpoint_from_key, found.endpoint_owner) == (ADDRESS, True, ONE)

    def _unreadable(provider, _ws):
        raise kr.OwnKeyUnreadable(provider)

    monkeypatch.setattr(kr, "byok_endpoint", _unreadable)
    unreadable = with_key_endpoint(_own_config(), ONE)
    assert (unreadable.base_url, unreadable.endpoint_from_key, unreadable.endpoint_owner) == (None, True, ONE)

    monkeypatch.setattr(kr, "byok_endpoint", lambda _provider, _ws: None)   # no address of its own
    assert with_key_endpoint(_own_config(), ONE).endpoint_owner is None


def test_a_model_calls_limits_are_counted_for_its_workspace(monkeypatch, guarded):
    built = []
    monkeypatch.setattr(oc, "OpenAI", lambda **kwargs: built.append(kwargs) or SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace())))

    OpenAICompatibleProvider(_own_config(base_url=ADDRESS, endpoint_from_key=True, endpoint_owner=ONE))

    assert built[0]["http_client"]._transport.limits.owner == ONE


def _checked_owner(monkeypatch) -> list:
    """The owner each key check's pinned client counts against, recorded where the list is fetched."""
    from core.llm.clients import models_list

    owners = []
    monkeypatch.setattr(models_list, "fetch_model_list", lambda _address, _key, _timeout, http_client=None: (
        owners.append(http_client._transport.limits.owner) or SimpleNamespace(data=[])))
    return owners


def test_a_key_check_counts_against_the_workspace_it_is_made_for(monkeypatch, guarded):
    owners = _checked_owner(monkeypatch)

    async def _check():
        with own_server_limits.checks_for(ONE):   # the check runs on another thread, the workspace with it
            return await uak._validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS)

    assert asyncio.run(_check()).valid is True
    assert asyncio.run(uak._validate_provider_key(OWN, WORKSPACE_KEY, ADDRESS)).valid is True
    assert owners == [ONE, None]   # with no workspace named: counted by address


class _Stop(Exception):
    """Ends a route once its key check has started."""


def _check_records_owner(monkeypatch) -> list:
    owners = []

    async def _validate(*_args, **_kwargs):
        owners.append(own_server_limits.check_limits().owner)
        raise _Stop()

    monkeypatch.setattr(uak, "_validate_provider_key", _validate)
    monkeypatch.setattr(uak, "_enforce_install_provider", lambda _provider: None)
    return owners


def test_saving_a_key_checks_it_for_the_requests_workspace(monkeypatch, guarded):
    owners = _check_records_owner(monkeypatch)
    monkeypatch.setattr(uak, "_key_endpoint", lambda _provider, _address: ADDRESS)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(encrypt=lambda raw: raw))
    body = uak.ApiKeyCreate(provider=OWN, api_key=WORKSPACE_KEY, base_url=ADDRESS)

    with pytest.raises(_Stop):
        asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id=ONE), db=None))

    assert owners == [ONE] and own_server_limits.check_limits().owner is None


def test_the_test_button_checks_a_key_for_the_requests_workspace(monkeypatch, guarded):
    owners = _check_records_owner(monkeypatch)
    row = SimpleNamespace(provider=OWN, encrypted_key=WORKSPACE_KEY, base_url=ADDRESS, provider_workspace_id=None)
    query = SimpleNamespace(filter=lambda *_a: SimpleNamespace(first=lambda: row))
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(decrypt=lambda raw: raw))
    db = SimpleNamespace(query=lambda _model: query)

    with pytest.raises(_Stop):
        asyncio.run(uak.test_api_key(7, ctx=SimpleNamespace(workspace_id=TWO), db=db))

    assert owners == [TWO]


def test_the_models_list_counts_against_its_workspace(monkeypatch, guarded):
    import api.own_server_models as osm

    owners = []
    monkeypatch.setattr(osm, "_workspace", lambda _ctx: ONE)
    monkeypatch.setattr(osm, "_workspace_server", lambda _db, _ws: (ADDRESS, WORKSPACE_KEY))
    monkeypatch.setattr(osm.endpoint_check, "list_models_at", lambda _address, _key, _timeout, http_client: (
        owners.append(http_client._transport.limits.owner) or []))
    monkeypatch.setattr(osm.own, "added_names", lambda _db, _ws: set())

    osm.available_models(ctx=SimpleNamespace(), db=None)

    assert owners == [ONE]


# ── one workspace's share of the pool ───────────────────────────────────────


@pytest.mark.parametrize("setting, threads, most", [(4, 16, 4), (10, 16, 4), (2, 16, 2), (4, 2, 1), (4, 40, 4)])
def test_one_workspace_has_at_most_a_quarter_of_the_pool(monkeypatch, setting, threads, most):
    monkeypatch.setattr(config, "OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT", setting, raising=False)
    monkeypatch.setattr(config, "OWN_MODEL_WORKSPACE_CALL_THREADS", threads, raising=False)

    assert own_server_limits.in_flight_per_workspace() == most
    assert own_server_limits.workspace_call_limits(ONE).in_flight == most
    assert own_server_limits.check_limits(ONE).in_flight == most


def test_the_defaults_give_one_workspace_a_quarter_of_the_pool():
    import config as config_module

    assert config_module.OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT_DEFAULT == 4
    assert config_module.OWN_MODEL_WORKSPACE_CALL_THREADS_DEFAULT == 16
    assert (config_module.OWN_MODEL_WORKSPACE_CALL_THREADS_DEFAULT // own_server_limits.POOL_SHARE_PER_WORKSPACE
            == config_module.OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT_DEFAULT)
