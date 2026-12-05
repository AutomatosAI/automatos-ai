"""PRD-285 US-102 — your own model server's address and key.

The install names its server in ``OWN_MODEL_BASE_URL`` (and ``OWN_MODEL_API_KEY`` when it has one).
On the ``local`` edition a workspace saves its own server in Settings → Models, with an address
kept exactly as typed and a key that may be left empty. What is pinned here:

- the address is stored as typed (``http://10.0.0.5:8000/v1`` stays so), never rewritten for Azure;
- on ``saas`` and ``enterprise`` (Wave 4, §5.12) a workspace's own server is offered and saved too, but
  only at a public https:// address: the guard at save refuses ``http://`` and a private address, and
  the registry's example and note say so (the pin at call: ``test_prd285_w4_own_address_pinned.py``);
- an empty key is saved for ``own_server`` (as the no-key placeholder, never shown as a key) and
  still fails with 422 for every provider whose key is not optional;
- the key check asks the address saved with the key, and a failure is a plain sentence naming the
  host, not "Invalid key";
- a call to an address a workspace saved never carries the install's ``OWN_MODEL_API_KEY``;
- with no address anywhere, no client is built and the error names your own model server;
- the install's server resolves with no key (the placeholder) and with its key.

Pure tests: the database, encryption and the platform key tiers are faked. The OpenAI SDK is either
stubbed (the key check, as in ``test_873_azure_key_carries_its_endpoint.py``) or real with an httpx
mock transport standing in for the server (the client), so the bearer each address receives is seen.
"""
from __future__ import annotations

import asyncio
import sys
import types
from datetime import datetime
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.user_api_keys as uak
import core.llm.byok_endpoint as be
import core.llm.key_resolver as kr
from api.user_api_keys import ApiKeyCreate, ApiKeyValidation, validate_provider_key
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import key_check
from core.llm import providers as registry
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from tests.helpers_prd285_w1_own_server import permitted_context

OWN = "own_server"
SAVED = "http://10.0.0.5:8000/v1"
SAVED_HOST = "http://10.0.0.5:8000"
INSTALL_ADDRESS = "http://install-server:8000/v1"
INSTALL_KEY = "install-" + "only-example"
WORKSPACE_KEY = "workspace-" + "own-example"
MODEL = "gpt-oss-20b"
PUBLIC = "https://models.example.com/v1"
COMPLETION = {
    "id": "c-1", "object": "chat.completion", "created": 0, "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def edition(monkeypatch):
    def _set(name):
        monkeypatch.setattr(config, "AUTH_EDITION", name)
    return _set


@pytest.fixture
def install_server(monkeypatch):
    """``install_server(address, key)``: the install's own model server settings."""
    def _set(address="", key=None):
        monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", address)
        monkeypatch.setattr(config, "OWN_MODEL_API_KEY", key)
    _set()
    return _set


# ── the address is kept as typed ───────────────────────────────────────────


def test_the_address_is_stored_exactly_as_typed_on_local(edition):
    edition("local")
    assert be.clean_endpoint(OWN, SAVED) == SAVED
    assert be.clean_endpoint(OWN, f"  {SAVED}  ") == SAVED
    assert be.clean_endpoint(OWN, "http://model-server:8000") == "http://model-server:8000"  # no /v1 added
    # Azure keeps its own normaliser.
    assert be.clean_endpoint("azure", "https://contoso.openai.azure.com") == "https://contoso.openai.azure.com/openai/v1/"


@pytest.mark.parametrize("raw", ["model-server:8000/v1", "ftp://model-server/v1", "http://", "http:///v1"])
def test_an_address_without_a_scheme_or_a_host_is_refused(edition, raw):
    edition("local")
    with pytest.raises(be.EndpointRefused, match="http:// or https://"):
        be.clean_endpoint(OWN, raw)


def test_a_credential_in_the_address_is_still_refused(edition):
    edition("local")
    with pytest.raises(be.EndpointRefused, match="key field"):
        be.clean_endpoint(OWN, "http://user:secret@10.0.0.5:8000/v1")


def test_an_address_is_required_from_a_workspace_unless_the_install_has_one(install_server):
    assert be.endpoint_required(OWN, False) is True
    install_server(INSTALL_ADDRESS)
    assert be.endpoint_required(OWN, False) is False
    assert be.endpoint_required(OWN, True) is True


def test_the_missing_address_message_names_the_servers_own_example(edition, install_server):
    edition("local")
    with pytest.raises(HTTPException) as missing:
        uak._key_endpoint(OWN, "")
    assert missing.value.status_code == 400
    assert "http://model-server:8000/v1" in missing.value.detail and "azure" not in missing.value.detail


# ── the save ───────────────────────────────────────────────────────────────


class _KeysDB:
    def __init__(self):
        self.added = []

    def query(self, *_entities):
        """``get`` finds no row, and the read of who saved a key (PRD-293 US-210) finds no person."""
        nobody = SimpleNamespace(all=lambda: [])
        return SimpleNamespace(get=lambda _id: None, filter=lambda *_criteria: nobody)

    def add(self, row):
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        pass

    def refresh(self, _row):
        pass


@pytest.fixture
def save(monkeypatch):
    """Encryption that shows what it stored, and a key check that records where it asked."""
    asked = []

    async def _check(provider, key, base_url=None, workspace_id=None):
        asked.append({"provider": provider, "key": key, "base_url": base_url})
        return ApiKeyValidation(valid=True, message=key_check.KEY_VALID, tested_at=datetime.utcnow())

    monkeypatch.setattr(uak, "validate_provider_key", _check)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(
        encrypt=lambda s: f"enc::{s}", decrypt=lambda s: s[5:]))
    return asked


def test_a_local_save_stores_the_address_as_typed_and_checks_the_key_there(edition, install_server, save):
    edition("local")
    db = _KeysDB()
    body = ApiKeyCreate(provider=OWN, api_key="", base_url=SAVED)

    out = asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))

    assert db.added[0].base_url == SAVED
    assert save == [{"provider": OWN, "key": registry.NO_KEY_PLACEHOLDER, "base_url": SAVED}]
    assert db.added[0].encrypted_key == f"enc::{registry.NO_KEY_PLACEHOLDER}"
    assert out.masked_key == ""


@pytest.mark.parametrize("name", ["saas", "enterprise"])
def test_a_guarded_edition_saves_a_public_https_address_and_checks_the_key_there(monkeypatch, edition, save, name):
    # Wave 4 (§5.12): the refusal of Waves 1 to 3 is gone; the guard at save is the rule.
    from tests.helpers_outbound_dns import public_dns

    edition(name)
    public_dns(monkeypatch, "models.example.com")
    monkeypatch.setattr(config, "WEB_ACCESS_DENY", (), raising=False)
    db = _KeysDB()

    asyncio.run(uak.add_api_key(ApiKeyCreate(provider=OWN, api_key=WORKSPACE_KEY, base_url=PUBLIC),
                                ctx=SimpleNamespace(workspace_id="ws-1"), db=db))

    assert db.added[0].base_url == PUBLIC
    assert save == [{"provider": OWN, "key": WORKSPACE_KEY, "base_url": PUBLIC}]


@pytest.mark.parametrize("name", ["saas", "enterprise"])
@pytest.mark.parametrize("address, detail", [
    (SAVED, "The address must start with https://."),
    ("", f"Enter the address for this key, e.g. {PUBLIC}"),
])
def test_a_guarded_edition_refuses_a_plain_http_or_a_missing_address(monkeypatch, edition, save, name, address,
                                                                      detail):
    edition(name)
    db = _KeysDB()
    body = ApiKeyCreate(provider=OWN, api_key=WORKSPACE_KEY, base_url=address)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))

    assert (refused.value.status_code, refused.value.detail) == (400, detail)
    assert db.added == [] and save == []


@pytest.mark.parametrize("name, guarded", [("local", False), ("saas", True), ("enterprise", True)])
def test_the_registry_offers_a_workspace_key_for_own_server_on_every_edition(edition, name, guarded):
    edition(name)
    providers = {p["slug"]: p for p in registry.public_registry()["providers"]}
    assert all(p["byok"] is True for p in providers.values())
    assert providers[OWN]["key_optional"] is True
    assert providers[OWN]["endpoint_placeholder"] == (PUBLIC if guarded else "http://model-server:8000/v1")
    assert (providers[OWN]["endpoint_note"] == registry.PUBLIC_ENDPOINT_NOTE) is guarded
    assert (providers["azure"]["endpoint_note"] == registry.PUBLIC_ENDPOINT_NOTE) is guarded
    assert providers["azure"]["endpoint_placeholder"] == "https://<resource>.openai.azure.com"
    assert providers["openai"]["endpoint_note"] is None and providers["openai"]["endpoint_placeholder"] is None


# ── the key may be empty for own_server, and only for it ───────────────────


def _client(db) -> TestClient:
    app = FastAPI()
    app.include_router(uak.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context("ws-1")
    return TestClient(app)


def test_a_save_with_an_empty_key_succeeds_for_own_server(edition, install_server, save):
    edition("local")
    db = _KeysDB()
    answer = _client(db).post("/api/keys", json={"provider": OWN, "api_key": "", "base_url": SAVED})
    assert answer.status_code == 201, answer.text
    assert answer.json()["masked_key"] == ""
    assert db.added[0].encrypted_key == f"enc::{registry.NO_KEY_PLACEHOLDER}"


@pytest.mark.parametrize("key", ["", "short07"])
def test_a_save_with_a_short_key_still_fails_with_422_for_openrouter(edition, save, key):
    edition("local")
    db = _KeysDB()
    answer = _client(db).post("/api/keys", json={"provider": "openrouter", "api_key": key})
    assert answer.status_code == 422
    assert db.added == [] and save == []


def test_the_key_rule_lives_on_the_model():
    assert ApiKeyCreate(provider=OWN, api_key="").api_key == ""
    assert ApiKeyCreate(provider="Own_Server", api_key="abc").api_key == "abc"
    assert ApiKeyCreate(provider="openrouter", api_key="sk-or-fake-0000").api_key == "sk-or-fake-0000"
    for provider in ("openrouter", "OpenAI", "azure", "nvidia"):
        with pytest.raises(ValidationError):
            ApiKeyCreate(provider=provider, api_key="1234567")


def test_the_placeholder_is_never_shown_and_a_short_key_is_masked_whole():
    assert uak._mask_key(registry.NO_KEY_PLACEHOLDER) == ""
    assert uak._mask_key("abc") == uak.MASK_WHOLE and "abc" not in uak._mask_key("abc")
    assert uak._mask_key("sk-fake-0000") == "sk-...00"  # eight or more: as before


# ── the check asks the saved address ───────────────────────────────────────


class _Unreachable(Exception):
    """Stands in for the SDK's connection error."""


class _Refused(Exception):
    def __init__(self, code):
        super().__init__(f"Error code: {code}")
        self.status_code = code


def _server_at(monkeypatch, address, *, refuse=None, answer=None):
    """A stubbed SDK with a model server at ``address`` only. Returns each client's arguments."""
    calls = []

    class _Models:
        def __init__(self, base_url):
            self._base_url = base_url

        def list(self):
            if self._base_url != address:
                raise _Unreachable(f"nothing at {self._base_url}")
            if refuse:
                raise _Refused(refuse)
            return SimpleNamespace(data=[]) if answer is None else answer

    class OpenAI:  # noqa: N801 - mirrors the SDK's name
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.models = _Models(kwargs.get("base_url"))

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    module.APIConnectionError = _Unreachable
    monkeypatch.setitem(sys.modules, "openai", module)
    return calls


def test_the_check_calls_the_saved_address_not_the_installs(monkeypatch, edition, install_server):
    edition("local")
    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    calls = _server_at(monkeypatch, SAVED)

    result = asyncio.run(validate_provider_key(OWN, registry.NO_KEY_PLACEHOLDER, SAVED))

    assert result.valid is True and result.message == key_check.KEY_VALID
    assert [c["base_url"] for c in calls] == [SAVED]
    assert calls[0]["api_key"] == registry.NO_KEY_PLACEHOLDER
    assert calls[0]["max_retries"] == 0 and calls[0]["timeout"] == key_check.AZURE_CHECK_TIMEOUT_SECONDS


def test_with_no_saved_address_the_check_asks_the_installs_server(monkeypatch, edition, install_server):
    edition("local")
    install_server(INSTALL_ADDRESS)
    calls = _server_at(monkeypatch, INSTALL_ADDRESS)
    assert asyncio.run(validate_provider_key(OWN, WORKSPACE_KEY)).valid is True
    assert [c["base_url"] for c in calls] == [INSTALL_ADDRESS]


def test_with_no_address_anywhere_the_check_claims_nothing(monkeypatch, install_server):
    calls = _server_at(monkeypatch, SAVED)
    result = asyncio.run(validate_provider_key(OWN, WORKSPACE_KEY))
    assert result.valid is True and "no address" in result.message and calls == []


@pytest.mark.parametrize("server, expected", [
    ({"address": INSTALL_ADDRESS}, f"Could not connect to the model server at {SAVED_HOST}."),
    ({"address": SAVED, "refuse": 401}, f"The model server at {SAVED_HOST} refused the key (HTTP 401)."),
    ({"address": SAVED, "refuse": 404}, f"The model server at {SAVED_HOST} did not answer with a model list (HTTP 404)."),
    ({"address": SAVED, "answer": "<html>"}, f"The model server at {SAVED_HOST} did not answer with a model list."),
])
def test_a_failed_check_is_a_plain_sentence_naming_the_host(monkeypatch, edition, install_server, server, expected):
    edition("local")
    _server_at(monkeypatch, server["address"], refuse=server.get("refuse"), answer=server.get("answer"))
    result = asyncio.run(validate_provider_key(OWN, WORKSPACE_KEY, SAVED))
    assert result.valid is False and result.message == expected
    assert not result.message.startswith("Invalid key") and "/v1" not in result.message


# ── the call: the install's key stays with the install's server ────────────


def _server(monkeypatch):
    """The real SDK with an httpx mock transport for every address: records (url, bearer)."""
    seen = []

    def handle(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json=COMPLETION)

    def build(**kwargs):
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)), max_retries=0)

    monkeypatch.setattr(oc, "OpenAI", build)
    return seen


def _ask(llm_config):
    OpenAICompatibleProvider(llm_config).generate_response_sync([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("key, bearer", [
    (None, registry.NO_KEY_PLACEHOLDER), ("", registry.NO_KEY_PLACEHOLDER), (WORKSPACE_KEY, WORKSPACE_KEY),
])
def test_a_call_to_a_saved_address_never_carries_the_installs_key(monkeypatch, install_server, key, bearer):
    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    seen = _server(monkeypatch)

    _ask(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=key, base_url=SAVED, endpoint_from_key=True))

    assert len(seen) == 1
    url, sent = seen[0]
    assert url.startswith(SAVED) and sent == f"Bearer {bearer}"
    assert INSTALL_KEY not in sent


def test_the_installs_key_goes_to_the_installs_own_server(monkeypatch, install_server):
    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    seen = _server(monkeypatch)
    _ask(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=None))
    assert seen == [(f"{INSTALL_ADDRESS}/chat/completions", f"Bearer {INSTALL_KEY}")]


def test_a_byok_manager_marks_the_saved_address_as_the_keys_own(monkeypatch, install_server):
    """The chat and mission paths build the manager from the key alone; the address saved with it is
    added there, marked ``endpoint_from_key``, so the install's key is never sent to it."""
    from core.llm.manager import LLMManager

    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    monkeypatch.setattr(kr, "byok_endpoint", lambda provider, workspace: SAVED if provider == OWN else None)
    seen = _server(monkeypatch)
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL,
                                          api_key=registry.NO_KEY_PLACEHOLDER),
                         workspace_id="ws-1", is_byok=True)

    assert (manager.config.base_url, manager.config.endpoint_from_key) == (SAVED, True)
    _ask(manager.config)
    assert seen[0][0].startswith(SAVED) and seen[0][1] == f"Bearer {registry.NO_KEY_PLACEHOLDER}"


def test_with_no_address_anywhere_no_client_is_built_and_the_error_names_your_own_server(monkeypatch,
                                                                                           install_server):
    monkeypatch.setattr(oc, "OpenAI", lambda **_kw: pytest.fail("a client was built"))
    provider = OpenAICompatibleProvider(LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=None))

    assert provider.client is None
    with pytest.raises(ValueError) as refused:
        provider.generate_response_sync([{"role": "user", "content": "hi"}])
    assert "your own model server" in str(refused.value).lower() and "OWN_MODEL_BASE_URL" in str(refused.value)
    with pytest.raises(ValueError, match="Your own model server"):
        asyncio.run(provider.generate_response([{"role": "user", "content": "hi"}]))


# ── the install's own server resolves with and without a key ───────────────


@pytest.fixture
def platform_tiers_stubbed(monkeypatch):
    """No operator-workspace key and no credential-store key: only the env tier can answer."""
    monkeypatch.setattr("core.llm.install_credentials.install_credential_data", lambda _name: {})
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))


def test_the_installs_server_with_no_key_resolves_to_the_placeholder(edition, install_server, platform_tiers_stubbed):
    edition("local")
    install_server(INSTALL_ADDRESS)
    resolved = kr.resolve_provider_key(None, OWN, agent_name="agent")
    assert (resolved.api_key, resolved.source, resolved.is_byok) == (registry.NO_KEY_PLACEHOLDER, "env", False)
    assert kr.carries_calls(resolved)


def test_the_installs_server_with_a_key_resolves_that_key(edition, install_server, platform_tiers_stubbed):
    edition("enterprise")
    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    resolved = kr.resolve_provider_key(None, OWN, agent_name="agent")
    assert (resolved.api_key, resolved.source, resolved.is_byok) == (INSTALL_KEY, "env", False)


def test_no_install_address_or_a_billing_edition_resolves_nothing(edition, install_server, platform_tiers_stubbed):
    edition("local")
    assert kr.resolve_provider_key(None, OWN, agent_name="agent") is None
    edition("saas")  # byok_only: Automatos bills here, so the install holds no server for workspaces
    install_server(INSTALL_ADDRESS, INSTALL_KEY)
    assert kr.resolve_provider_key(None, OWN, agent_name="agent") is None
