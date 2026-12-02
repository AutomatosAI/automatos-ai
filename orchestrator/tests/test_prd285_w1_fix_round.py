"""PRD-285 Wave 1 fix round: your own model server's key, address, sizes, names and seed.

What is pinned here, one block per finding:

- the models-list client is built in ``core/llm/clients/`` (PRD-284's SDK rule), not in ``endpoint_check``;
- the operator workspace's key is never your own server's, on any path (``get_platform_workspace_key``);
- the install's key for your own server is ``OWN_MODEL_API_KEY`` only: no credential-store tier, no
  ``PUT /api/keys/platform``, not offered on the platform keys card;
- a workspace's own key saved on ``local`` is used once the install runs as ``enterprise`` or ``saas``
  (Wave 4, §5.12), and its Test and its models list reach a private ``http://`` address never: the pin
  refuses it before connecting, with a sentence that says where to change it;
- a save with neither a key nor an address is refused; the key check runs off the event loop;
- a malformed address, or one with a ``?`` or ``#`` part, is a plain refusal;
- sizes have an upper bound; a model name with a control character is refused; an over-long name from
  the server is left out of the list;
- the provider count holds the install's own rows only; removing a model reads only names and configs;
- a seed with no models asks nothing per workspace; the two size settings are in the seed fingerprint.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import types
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import api.llm_marketplace as mp
import api.own_server_models as osm
import api.user_api_keys as uak
import core.llm.byok_endpoint as be
import core.llm.key_resolver as kr
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import endpoint_check, key_check
from core.llm import own_server_models as own
from core.llm import providers as registry
from core.llm.own_server_catalog import sync_own_server_catalog
from core.seeds import fingerprint as fp
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    OWN,
    SAVED,
    SAVED_HOST,
    add_install_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)
from tests.test_prd284_no_direct_llm_sdks import direct_sdk_instantiations

ORCH = Path(__file__).resolve().parents[1]
MODELS = "/api/marketplace/llm/own-server/models"
MODEL = "gpt-oss-20b"
PAID = "openrouter"
OPERATOR_KEY = "operator-key-example"
INSTALL_KEY = "install-key-example"
GUARDED = ("enterprise", "saas")


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    for module in (mp, osm):
        monkeypatch.setattr(module, "callable_providers", lambda _db, _ws: {OWN})
    return sqlite_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _client(sessions, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(osm.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


# ── A1: the models-list client lives with the other SDK clients ────────────


def test_the_models_list_client_is_built_in_the_clients_folder_not_in_the_key_check():
    check = (ORCH / "core/llm/endpoint_check.py").read_text(encoding="utf-8")
    client = (ORCH / "core/llm/clients/models_list.py").read_text(encoding="utf-8")
    assert direct_sdk_instantiations(check) == []
    assert [hit[1:] for hit in direct_sdk_instantiations(client)] == [("fetch_model_list", "OpenAI")]


# ── B3: the operator workspace's key is never your own server's ────────────


@pytest.fixture
def operator_key_store(monkeypatch):
    """The operator workspace's key store holds a key for every provider (its session and decryption faked)."""
    session = MagicMock()
    session.query.return_value.filter.return_value.order_by.return_value.first.return_value = SimpleNamespace(
        encrypted_key="enc-example")
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "operator-workspace")
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: session)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda _blob: OPERATOR_KEY))


def test_the_operator_workspace_key_is_none_for_own_server_and_kept_for_others(operator_key_store):
    from core.llm.workspace_keys import get_platform_workspace_key

    assert get_platform_workspace_key(OWN) is None
    assert get_platform_workspace_key(PAID) == OPERATOR_KEY


@pytest.mark.parametrize("install_key", [INSTALL_KEY, None])
def test_the_settings_tier_sends_the_installs_key_never_the_operator_workspaces(operator_key_store, monkeypatch,
                                                                                 install_key):
    from core.llm.clients.base import LLMProvider
    from core.llm.manager import _CredentialFields, _with_platform_keys

    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", install_key)
    assert _with_platform_keys(LLMProvider.OWN_SERVER, _CredentialFields()).api_key == install_key


def test_the_vendor_fit_finds_no_key_for_own_server_from_the_operator_workspace(operator_key_store, monkeypatch):
    from core.llm import manager, vendor_fit

    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(manager, "get_credential_data", lambda *_a, **_k: {})
    assert vendor_fit._has_key(OWN, "chatbot") is False
    assert vendor_fit._has_key(PAID, "chatbot") is True


# ── B4: the install's key is OWN_MODEL_API_KEY and nothing else ────────────


@pytest.fixture
def credential_store_holds_everything(monkeypatch):
    monkeypatch.setitem(sys.modules, "core.credentials.resolver", types.SimpleNamespace(
        get_credential_resolver=lambda: SimpleNamespace(get_credential_field=lambda *_a, **_k: "stored-key-example")))
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)


def test_the_credential_store_is_never_read_for_own_server(credential_store_holds_everything, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    assert (kr._platform_key(OWN, "agent").api_key, kr._platform_key(OWN, "agent").source) == (INSTALL_KEY, "env")
    assert kr._platform_key(PAID, "agent").source == "platform"  # other providers: as before
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    assert kr._platform_key(OWN, "agent").api_key == registry.NO_KEY_PLACEHOLDER


def test_a_platform_key_for_own_server_is_refused_with_the_setting_named(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    with pytest.raises(HTTPException) as refused:
        uak._set_platform_key_provider(uak.PlatformKeyCreate(provider=OWN, api_key="install-key-example"))
    assert refused.value.status_code == 400 and "OWN_MODEL_API_KEY" in refused.value.detail
    assert uak._set_platform_key_provider(uak.PlatformKeyCreate(provider=PAID, api_key="sk-or-example")) == PAID


@pytest.mark.parametrize("name", ["local", "enterprise", "saas"])
def test_the_platform_keys_card_never_offers_own_server(monkeypatch, name):
    monkeypatch.setattr(config, "AUTH_EDITION", name)
    providers = {p["slug"]: p for p in registry.public_registry()["providers"]}
    assert providers[OWN]["platform_key"] is False
    assert registry.platform_key_allowed(OWN) is (name != "saas")  # the resolver's rule is unchanged


# ── B5: a key saved on local, once the install is guarded ──────────────────
# Waves 1 to 3 ignored it. From Wave 4 (§5.12) it is used, and every call to its address is pinned, so a
# private or http:// address saved on local is refused at the call, never reached.


@pytest.fixture
def nothing_connects(monkeypatch):
    """Any connection attempt fails the test: the pin must refuse before one is opened."""
    import httpx

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *_a: pytest.fail("a connection was opened"))


@pytest.mark.parametrize("name", GUARDED)
def test_a_workspace_own_server_row_saved_on_local_is_used_on_a_guarded_edition(monkeypatch, db, name):
    workspace = add_workspace(db, own_server=True)
    assert kr.own_key_row(db, OWN, workspace) is not None  # local: used
    monkeypatch.setattr(config, "AUTH_EDITION", name)
    assert kr.own_key_row(db, OWN, workspace) is not None
    resolved = kr.resolve_provider_key(db, OWN, workspace_id=workspace, own_keys_only=True)
    assert (resolved.base_url, resolved.is_byok) == (SAVED, True)
    assert own.serving_workspace(db, workspace) == workspace


class _OneKey:
    """A session holding one saved key row."""

    def __init__(self, row):
        self.row = row

    def query(self, _model):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.row

    def commit(self):
        pytest.fail("nothing is saved for a key that was not tested")


@pytest.mark.parametrize("name", GUARDED)
def test_the_key_test_of_a_private_address_saved_on_local_is_refused_by_the_pin(monkeypatch, nothing_connects,
                                                                                name):
    monkeypatch.setattr(config, "AUTH_EDITION", name)
    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(decrypt=lambda stored: stored))
    row = SimpleNamespace(provider=OWN, encrypted_key=registry.NO_KEY_PLACEHOLDER, base_url=SAVED,
                          provider_workspace_id=None)

    result = asyncio.run(uak.test_api_key(key_id=1, ctx=SimpleNamespace(workspace_id="ws-1"), db=_OneKey(row)))

    assert result.valid is False
    assert result.message == endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=SAVED_HOST)


@pytest.mark.parametrize("name", GUARDED)
def test_the_models_list_of_a_private_address_saved_on_local_is_refused_by_the_pin(monkeypatch, sessions, db,
                                                                                    nothing_connects, name):
    workspace = add_workspace(db, own_server=True)
    monkeypatch.setattr(config, "AUTH_EDITION", name)
    client = _client(sessions, workspace)

    listed = client.get(f"{MODELS}/available")
    added = client.post(MODELS, json={"model_id": MODEL, "context_window": 32_768})

    assert listed.status_code == 502
    assert listed.json()["detail"] == endpoint_check.ADDRESS_REFUSED_SENTENCE.format(host=SAVED_HOST)
    assert added.status_code == 201, added.text  # a row is no call: the routes are open on every edition


# ── B6, B7: a save with neither key nor address; the check off the loop ────


class _KeysDB:
    def __init__(self):
        self.added = []

    def query(self, _model):
        return SimpleNamespace(get=lambda _id: None)

    def add(self, row):
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        pass

    def refresh(self, _row):
        pass


@pytest.fixture
def save(monkeypatch):
    async def _valid(*_a, **_k):
        return uak.ApiKeyValidation(valid=True, message=key_check.KEY_VALID, tested_at=datetime.utcnow())

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(uak, "validate_provider_key", _valid)
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(
        encrypt=lambda s: f"enc::{s}", decrypt=lambda s: s[5:]))


def test_an_own_server_save_with_neither_key_nor_address_is_refused(save):
    db = _KeysDB()
    body = uak.ApiKeyCreate(provider=OWN, api_key="  ")
    with pytest.raises(HTTPException) as refused:
        asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))
    assert (refused.value.status_code, refused.value.detail) == (400, uak.NO_KEY_NO_ADDRESS)
    assert db.added == []


def test_an_own_server_save_with_a_key_and_no_address_is_kept(save):
    db = _KeysDB()
    body = uak.ApiKeyCreate(provider=OWN, api_key="workspace-key-example")
    asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))
    assert db.added[0].encrypted_key == "enc::workspace-key-example" and db.added[0].base_url is None


def test_the_key_check_runs_in_a_worker_thread(monkeypatch):
    ran_on = []

    def _check(*_a):
        ran_on.append(threading.get_ident())
        return key_check.KEY_VALID

    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: _check)
    result = asyncio.run(uak.validate_provider_key(PAID, "sk-or-example"))
    assert result.valid is True and ran_on and ran_on[0] != threading.get_ident()


# ── B8: the address parser ─────────────────────────────────────────────────


@pytest.mark.parametrize("address, sentence", [
    ("http://[::1", be.MALFORMED_ADDRESS),
    ("http://10.0.0.5:8000/v1?api_key=example", be.QUERY_REFUSED),
    ("http://10.0.0.5:8000/v1#example", be.QUERY_REFUSED),
])
def test_a_malformed_address_or_one_with_a_query_is_a_plain_refusal(address, sentence):
    with pytest.raises(be.EndpointRefused) as refused:
        be.clean_endpoint(OWN, address, guarded=False)
    assert str(refused.value) == sentence


def test_the_key_save_answers_a_malformed_address_with_400(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    with pytest.raises(HTTPException) as refused:
        uak._key_endpoint(OWN, "http://[::1")
    assert (refused.value.status_code, refused.value.detail) == (400, be.MALFORMED_ADDRESS)


# ── B9, B10: sizes have a ceiling; names have no control characters ────────


def test_a_size_above_the_ceiling_is_refused_with_a_sentence():
    assert "10,000,000" in own.size_refusal(own.MAX_SIZE_TOKENS + 1, 4_096)
    assert "10,000,000" in own.size_refusal(32_768, own.MAX_SIZE_TOKENS + 1)
    assert own.size_refusal(own.MAX_SIZE_TOKENS, 4_096) is None


def test_a_huge_window_is_422_on_the_route_with_the_sentence(sessions, db):
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 10 ** 12})
    assert answer.status_code == 422 and "10,000,000" in answer.json()["detail"]


def test_a_name_with_a_control_character_is_422_on_the_route(sessions, db):
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": "gpt\nfake", "context_window": 32_768})
    assert answer.status_code == 422 and answer.json()["detail"] == own.NAME_HAS_CONTROL_CHARACTERS


def test_the_seed_skips_and_logs_a_huge_size_and_a_control_character(db, caplog):
    raw = json.dumps([
        {"model_id": "huge", "context_window": 10 ** 12},
        {"model_id": "tab\tname", "context_window": 32_768},
        {"model_id": "good", "context_window": 32_768},
    ])
    with caplog.at_level(logging.WARNING, logger="core.llm.own_server_catalog"):
        counts = sync_own_server_catalog(db, raw)
    assert counts["upserted"] == 1 and counts["skipped"] == 2
    assert "10,000,000" in caplog.text and own.NAME_HAS_CONTROL_CHARACTERS in caplog.text


def test_an_over_long_name_from_the_server_is_left_out_of_the_list(monkeypatch, sessions, db):
    workspace = add_workspace(db, own_server=True)
    too_long = "m" * (osm.MAX_NAME_LENGTH + 1)

    class OpenAI:  # noqa: N801 - mirrors the SDK's name
        def __init__(self, **_kwargs):
            self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=too_long),
                                                                             SimpleNamespace(id=MODEL)]))

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", module)

    answer = _client(sessions, workspace).get(f"{MODELS}/available")

    assert answer.status_code == 200, answer.text
    assert [model["model_id"] for model in answer.json()["models"]] == [MODEL]


# ── B11: the provider count holds the install's rows only ──────────────────


def test_the_provider_count_leaves_out_other_workspaces_own_models(db):
    add_install_model(db, "install-model")
    add_workspace_model(db, add_workspace(db, own_server=True), "their-model")
    counts = {item["provider"]: item["count"] for item in mp.list_providers(db=db)}
    assert counts[OWN] == 1


# ── B12: removing a model reads names and configs only ─────────────────────


def test_the_in_use_check_reads_only_each_agents_name_and_model_config(monkeypatch, db):
    workspace = add_workspace(db, own_server=True)
    asked = []
    real_query = db.query
    monkeypatch.setattr(db, "query", lambda *entities: asked.append(entities) or real_query(*entities))
    own.agents_using(db, workspace, MODEL)
    assert [[str(entity) for entity in entities] for entities in asked] == [["Agent.name", "Agent.model_config"]]


# ── B13: the seed ──────────────────────────────────────────────────────────


def test_a_seed_with_no_models_asks_nothing_per_workspace(monkeypatch, db):
    import core.llm.bedrock_catalog as bedrock_catalog

    monkeypatch.setattr(bedrock_catalog, "_active_workspace_ids",
                        lambda *_a, **_k: pytest.fail("the workspaces were looked up"))
    assert sync_own_server_catalog(db, "")["workspace_installed"] == 0


@pytest.mark.parametrize("name", ["CONTEXT_FIT_MARGIN", "OWN_MODEL_MIN_INPUT_TOKENS"])
def test_a_change_to_a_size_setting_runs_the_seed_again(name):
    settings = {setting: f"value-of-{setting}" for setting in fp.CONFIG_NAMES}
    assert name in fp.CONFIG_NAMES
    assert fp.seed_fingerprint(fp.LEADER, settings={**settings, name: "another"}) != fp.seed_fingerprint(
        fp.LEADER, settings=settings)
