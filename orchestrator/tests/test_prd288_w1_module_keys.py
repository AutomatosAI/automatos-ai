"""PRD-288 Wave 1 (§4.4, §9.3, D17; US-104): a module's key.

* ``add_module_key`` makes one server key named for its module, with exactly the manifest's scopes and
  the module's id, through ``ApiKeyService``'s own key material; a manifest with no scopes gets none.
* ``revoke_module_keys`` revokes every active key of that module in that workspace, and no other.
* The key list carries ``module_id`` (null for an ordinary key), in the service and on
  ``GET /api/api-keys``.
* Provisioning that reuses a workspace's active key never takes a module's key for one.
* A module's key is not revoked on its own: ``ApiKeyService.revoke_api_key`` refuses it,
  ``DELETE /api/api-keys/{key_id}`` answers 409 with the "switch the module off" sentence, and Auto's
  ``platform_revoke_api_key`` handler answers the same sentence. The key stays active each time. An
  ordinary key is revoked as before.

Real Postgres, in a transaction rolled back at the end; the request context stands in for the caller.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import api_keys as api_keys_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.sdk_api_keys import SdkApiKey
from core.services.api_key_service import (
    MODULE_KEY_REVOKE_REFUSED, SERVER_KEY_PREFIX, ApiKeyService, ModuleKeyRevokeRefused,
)
from modules.tools.discovery import handlers_api_keys
from services.module_host import entitlement, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.manifest import parse_manifest
from services.module_host.module_keys import MODULE_KEY_NAME, add_module_key, module_tag, revoke_module_keys
from services.module_host.packages import Actor, PackageRequest, add_package
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(api_keys_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _module_on(db, ws):
    """A data-only module switched on in ``ws``: ``(module_id, minted key)``."""
    raw = h.manifest(h.module_id())
    actor = Actor(workspace_id=ws, user_id=None)
    package = add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                             files=h.files_of(raw, h.ALL_TEXTS)), actor)
    switched = switching.switch_on(db, actor, package, h.SCOPES)
    return package.module_id, switched.key


def _ordinary_key(db, ws):
    return ApiKeyService.create_api_key(db, ws, "acme backend", key_type="server", permissions=list(h.SCOPES))


def _stored(db, key_id):
    db.expire_all()
    return db.get(SdkApiKey, uuid.UUID(str(key_id)))


# --------------------------------------------------------------------------- minting and revoking


def test_a_module_key_is_a_server_key_named_for_its_module_with_exactly_its_scopes(db, ws):
    mid = h.module_id()
    manifest = parse_manifest(h.manifest(mid, scopes=("tasks:write", "memory:read")))
    minted = add_module_key(db, ws, manifest)
    db.commit()

    stored = _stored(db, minted.id)
    assert stored.name == MODULE_KEY_NAME.format(module_id=mid) and stored.key_type == "server"
    assert list(stored.permissions) == ["tasks:write", "memory:read"] and stored.module_id == mid
    assert minted.secret.startswith(SERVER_KEY_PREFIX) and minted.prefix == stored.key_prefix
    assert minted.secret.startswith(minted.prefix) and stored.key_hash != minted.secret
    assert ApiKeyService.validate_api_key(db, minted.secret).id == stored.id
    assert minted.as_answer() == {"id": minted.id, "prefix": minted.prefix, "secret": minted.secret}
    assert module_tag(mid) == f"module:{mid}"


def test_a_manifest_with_no_scopes_gets_no_key(db, ws):
    mid = h.module_id()
    assert add_module_key(db, ws, parse_manifest(h.manifest(mid, scopes=()))) is None
    db.commit()
    assert db.query(SdkApiKey).filter(SdkApiKey.workspace_id == ws, SdkApiKey.module_id == mid).count() == 0


def test_revoking_a_module_s_keys_touches_only_that_module_in_that_workspace(db, ws):
    mid = h.module_id()
    manifest = parse_manifest(h.manifest(mid))
    other_ws = h.workspace(db)
    mine, theirs = add_module_key(db, ws, manifest), add_module_key(db, other_ws, manifest)
    ordinary = _ordinary_key(db, ws)
    db.commit()

    assert revoke_module_keys(db, ws, mid) == 1
    db.commit()
    assert not _stored(db, mine.id).is_active
    assert _stored(db, theirs.id).is_active and _stored(db, ordinary["id"]).is_active


# --------------------------------------------------------------------------- the key list


def test_the_key_list_names_the_module_a_key_belongs_to(db, ws):
    mid, minted = _module_on(db, ws)
    ordinary = _ordinary_key(db, ws)

    listed = {key["id"]: key for key in ApiKeyService.list_api_keys(db, ws)}
    assert listed[minted.id]["module_id"] == mid and listed[ordinary["id"]]["module_id"] is None

    owner = h.member(db, ws, "owner")[0]
    answer = _client(db, owner).get("/api/api-keys")
    assert answer.status_code == 200
    served = {key["id"]: key for key in answer.json()}
    assert served[minted.id]["module_id"] == mid and served[ordinary["id"]]["module_id"] is None


# --------------------------------------------------------------------------- revoking one key on its own


def test_the_service_refuses_to_revoke_a_module_s_key_and_it_stays_active(db, ws):
    mid, minted = _module_on(db, ws)
    with pytest.raises(ModuleKeyRevokeRefused) as refused:
        ApiKeyService.revoke_api_key(db, uuid.UUID(minted.id), ws)
    assert refused.value.module_id == mid
    assert refused.value.message == MODULE_KEY_REVOKE_REFUSED.format(module=mid)
    assert _stored(db, minted.id).is_active


def test_the_route_answers_409_for_a_module_s_key_and_revokes_an_ordinary_one(db, ws):
    mid, minted = _module_on(db, ws)
    ordinary = _ordinary_key(db, ws)
    client = _client(db, h.member(db, ws, "owner")[0])

    refused = client.delete(f"/api/api-keys/{minted.id}")
    assert refused.status_code == 409
    assert refused.json()["detail"] == MODULE_KEY_REVOKE_REFUSED.format(module=mid)
    assert "switch the module off" in refused.json()["detail"].lower()
    assert _stored(db, minted.id).is_active

    revoked = client.delete(f"/api/api-keys/{ordinary['id']}")
    assert revoked.status_code == 200 and not _stored(db, ordinary["id"]).is_active


def test_auto_cannot_revoke_a_module_s_key_either(db, ws):
    mid, minted = _module_on(db, ws)
    ordinary = _ordinary_key(db, ws)

    refused = asyncio.run(handlers_api_keys.revoke_api_key(db, ws, {"key_id": minted.id}))
    assert refused == {"success": False, "error": MODULE_KEY_REVOKE_REFUSED.format(module=mid)}
    assert _stored(db, minted.id).is_active

    revoked = asyncio.run(handlers_api_keys.revoke_api_key(db, ws, {"key_id": ordinary["id"]}))
    assert revoked["success"] is True and not _stored(db, ordinary["id"]).is_active

    listed = asyncio.run(handlers_api_keys.list_api_keys(db, ws, {}))
    assert {key["id"]: key["module_id"] for key in listed["keys"]}[minted.id] == mid


# --------------------------------------------------------------------------- provisioning


def test_provisioning_that_reuses_a_key_never_adopts_a_module_s_key(db, ws, monkeypatch):
    from types import SimpleNamespace

    from integrations import provisioning

    minted = []
    monkeypatch.setattr(provisioning, "_create_widget_key", lambda **kwargs: minted.append(kwargs) or {"id": "new"})
    provisioner = SimpleNamespace(key_type="server", reuse_existing_key=True, key_permissions=list(h.SCOPES))
    workspace = SimpleNamespace(id=ws)
    _module_on(db, ws)  # the workspace's only active server key is a module's

    answer = provisioning.workspace_key(db, workspace, provisioner, name="vertical", allowed_domains=[])
    assert answer == {"id": "new"} and len(minted) == 1

    _ordinary_key(db, ws)
    assert provisioning.workspace_key(db, workspace, provisioner, name="vertical", allowed_domains=[]) is None
    assert len(minted) == 1
