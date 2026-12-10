"""Core Issue #1840: standalone service key rotation without switching a module off.

Covers:
* Route shape & manifest: ``POST /api/modules/{module_id}/key/rotate`` (``workspace:manage`` + ``STEP_UP``)
  and ``POST /api/modules/{module_id}/key/revoke-previous`` (``workspace:manage``), both plain ``def`` and
  listed in ``reports/route-manifest.json``.
* AuthZ & step-up: owner/admin allowed; editor/viewer/no-role/server-key 403; hosted edition requires a
  fresh sign-in on ``/key/rotate``.
* Zero-downtime rotation: mints a new active ``ak_srv_`` key with the manifest's scopes, returns its secret
  once, keeps the previous key active for overlap, keeps the module ``on``, shows ``module.key.previous``,
  and writes a ``module:key_rotated`` audit row without leaking the secret. Both keys validate and pass
  ``module_key_gate``.
* Rotating again during overlap keeps the live key (K1) active with its original bounded expiry and
  replaces the pending key (K2) with a fresh key (K3), so a lost one-time secret can be recovered with
  zero downtime.
* Bounded overlap expiry: ``rotate_key`` sets ``expires_at = now + OVERLAP_TTL`` (24h) on the previous key
  without extending an earlier expiry; expired previous keys vanish from ``module.key.previous``,
  ``active_module_keys``, and ``ApiKeyService.validate_api_key``.
* Revoking previous: ``POST /key/revoke-previous`` revokes the previous key(s), keeps the newest key active,
  clears ``module.key.previous``, writes ``module:previous_key_revoked`` audit row, returns 409 when no
  previous key exists, and returns 409 when ``previous_key_id`` is stale (2-admin race).
* Switching off during overlap revokes both current and previous keys.
* Refusals (409): off, not_allowed, not_present, read_only, and modules with no service key (no scopes).
* Atomicity: audit failure rolls back key minting; PackageGone under lock returns 404.
* Cross-workspace isolation: rotating or revoking in workspace A never touches workspace B.
"""
from __future__ import annotations

import inspect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from api import modules as modules_api
from config import config
from core.auth import module_key_gate, step_up
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.models.module_host import ModulePackage, WorkspaceModule
from core.models.sdk_api_keys import SdkApiKey
from core.services.api_key_service import ApiKeyService
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, key_rotation, states
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.module_keys import MODULE_KEY_TYPE, active_module_keys
from services.module_host.packages import Actor, PackageRequest, add_package, remove_package
from tests import helpers_prd288_w1_modules as h

ORCH = Path(__file__).resolve().parents[1]
MODULES = "/api/modules"
ROTATE_PATH = "/api/modules/{module_id}/key/rotate"
REVOKE_PREV_PATH = "/api/modules/{module_id}/key/revoke-previous"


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


@pytest.fixture
def client_for(db):
    def make(ctx) -> TestClient:
        app = FastAPI()
        app.include_router(modules_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return make


@pytest.fixture
def owner(db, ws, client_for):
    return client_for(h.member(db, ws, "owner")[0])


def _seed(db, ws, raw=None, *, with_files=True, services_confirmed=False):
    raw = raw or h.manifest(h.module_id())
    files = h.files_of(raw, h.ALL_TEXTS) if with_files else {}
    return add_package(
        db,
        PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files,
                       services_confirmed=services_confirmed),
        Actor(workspace_id=ws, user_id=None),
    )


def _on(client, mid, scopes=h.SCOPES):
    return client.post(f"{MODULES}/{mid}/on", json={"scopes": list(scopes)})


def _off(client, mid):
    return client.post(f"{MODULES}/{mid}/off")


def _rotate(client, mid):
    return client.post(f"{MODULES}/{mid}/key/rotate")


def _revoke_previous(client, mid, previous_key_id=None):
    if previous_key_id is not None:
        return client.post(f"{MODULES}/{mid}/key/revoke-previous", json={"previous_key_id": str(previous_key_id)})
    return client.post(f"{MODULES}/{mid}/key/revoke-previous")


def _keys(db, ws, mid, active=None):
    db.expire_all()
    query = db.query(SdkApiKey).filter(SdkApiKey.workspace_id == ws, SdkApiKey.module_id == mid)
    if active is not None:
        query = query.filter(SdkApiKey.is_active.is_(active))
    return query.order_by(SdkApiKey.created_at.desc(), SdkApiKey.id.desc()).all()


def _audit(db, ws, mid, action):
    return (db.query(AuditLog)
            .filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid, AuditLog.action == action)
            .all())


def _route(method, path):
    return next(r for r in modules_api.router.routes if r.path == path and method in r.methods)


def _fake_get_request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/api/tasks", "headers": []})


# --------------------------------------------------------------------------- route shape & authz


def test_rotation_routes_are_plain_def_gated_and_in_route_manifest():
    assert not inspect.iscoroutinefunction(modules_api.rotate_module_key)
    assert not inspect.iscoroutinefunction(modules_api.revoke_previous_module_key)

    rotate_gates = [d.dependency for d in _route("POST", ROTATE_PATH).dependencies]
    assert getattr(rotate_gates[0], PERMISSION_MARKER_ATTR) == "workspace:manage"
    assert getattr(rotate_gates[1], step_up.STEP_UP_MARKER_ATTR) == config.STEP_UP_MAX_AGE_MINUTES

    revoke_gates = [d.dependency for d in _route("POST", REVOKE_PREV_PATH).dependencies]
    assert [getattr(g, PERMISSION_MARKER_ATTR, None) for g in revoke_gates] == ["workspace:manage"]
    assert not any(hasattr(g, step_up.STEP_UP_MARKER_ATTR) for g in revoke_gates)

    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text())
    listed = {(r["method"], r["path"]) for r in manifest["routes"]}
    assert {("POST", ROTATE_PATH), ("POST", REVOKE_PREV_PATH)} <= listed
    assert manifest["route_count"] == len(manifest["routes"])


@pytest.mark.parametrize("role", ["editor", "viewer", None])
def test_non_manager_cannot_rotate_or_revoke_previous(db, ws, owner, client_for, role):
    mid = _seed(db, ws).module_id
    first_id = _on(owner, mid).json()["key"]["id"]
    client = client_for(h.member(db, ws, role)[0])

    assert _rotate(client, mid).status_code == 403
    assert _revoke_previous(client, mid).status_code == 403
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [first_id]


def test_server_key_cannot_rotate_or_revoke_previous(db, ws, owner, client_for):
    mid = _seed(db, ws).module_id
    first_id = _on(owner, mid).json()["key"]["id"]
    client = client_for(h.server_key(ws))

    assert _rotate(client, mid).status_code == 403
    assert _revoke_previous(client, mid).status_code == 403
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [first_id]


def test_hosted_edition_enforces_fresh_sign_in_on_rotate(db, ws, owner, client_for, monkeypatch):
    mid = _seed(db, ws).module_id
    first_id = _on(owner, mid).json()["key"]["id"]

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    stale_owner = client_for(h.member(db, ws, "owner")[0])
    answer = _rotate(stale_owner, mid)
    assert answer.status_code == 403
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [first_id]


def test_unknown_module_is_404(owner):
    assert _rotate(owner, "acme.unknown").status_code == 404
    assert _revoke_previous(owner, "acme.unknown").status_code == 404


# --------------------------------------------------------------------------- zero-downtime rotation & revoke-previous


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_rotate_mints_new_key_keeps_previous_active_and_module_on(db, ws, client_for, role):
    mid = _seed(db, ws).module_id
    manager = client_for(h.member(db, ws, role)[0])
    first = _on(manager, mid).json()["key"]

    rotated = _rotate(manager, mid)
    assert rotated.status_code == 200
    body = rotated.json()
    assert set(body) == {"module", "key"}
    new_key = body["key"]
    assert set(new_key) == {"id", "prefix", "secret"}
    assert new_key["id"] != first["id"]
    assert new_key["secret"].startswith(new_key["prefix"])
    assert new_key["prefix"].startswith("ak_srv_")

    # Module stays on, primary key is new_key, previous overlap key is first with ~24h expires_at
    row = body["module"]
    assert row["state"] == states.ON and row["on"]["value"] is True
    previous = row["key"]["previous"]
    assert previous["id"] == first["id"] and previous["prefix"] == first["prefix"]
    assert previous["expires_at"] is not None
    expires_at = datetime.fromisoformat(previous["expires_at"])
    remaining = expires_at - datetime.now(timezone.utc)
    assert timedelta(hours=23, minutes=55) < remaining <= key_rotation.OVERLAP_TTL + timedelta(seconds=5)
    assert row["key"] == {
        "id": new_key["id"],
        "prefix": new_key["prefix"],
        "scopes_match": True,
        "previous": {"id": first["id"], "prefix": first["prefix"], "expires_at": previous["expires_at"]},
    }

    # Both keys authenticate and pass module_key_gate during overlap; new key has no expiry
    new_record = ApiKeyService.validate_api_key(db, new_key["secret"])
    old_record = ApiKeyService.validate_api_key(db, first["secret"])
    assert new_record is not None and str(new_record.id) == new_key["id"] and new_record.expires_at is None
    assert old_record is not None and str(old_record.id) == first["id"] and old_record.expires_at is not None
    assert new_record.key_type == MODULE_KEY_TYPE and list(new_record.permissions) == list(h.SCOPES)
    assert module_key_gate.module_key_gate(db, _fake_get_request(), new_record) == mid
    assert module_key_gate.module_key_gate(db, _fake_get_request(), old_record) == mid

    # Audit row written without secret
    (audit,) = _audit(db, ws, mid, key_rotation.KEY_ROTATED)
    assert audit.details["key_id"] == new_key["id"]
    assert audit.details["previous_key_id"] == first["id"]
    assert audit.details["previous_key_expires_at"] == previous["expires_at"]
    assert audit.details["stale_keys_revoked"] == 0
    assert new_key["secret"] not in str(audit.details)
    assert first["secret"] not in str(audit.details)


def test_revoke_previous_invalidates_old_key_and_keeps_new_key_working(db, ws, owner):
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()["key"]
    second = _rotate(owner, mid).json()["key"]

    revoked = _revoke_previous(owner, mid, previous_key_id=first["id"])
    assert revoked.status_code == 200
    body = revoked.json()
    assert body["revoked_count"] == 1
    assert body["module"]["key"] == {"id": second["id"], "prefix": second["prefix"], "scopes_match": True}
    assert "previous" not in body["module"]["key"]

    assert ApiKeyService.validate_api_key(db, first["secret"]) is None
    assert ApiKeyService.validate_api_key(db, second["secret"]) is not None
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [second["id"]]

    (audit,) = _audit(db, ws, mid, key_rotation.PREVIOUS_KEY_REVOKED)
    assert audit.details["kept_key_id"] == second["id"]
    assert audit.details["revoked_key_ids"] == [first["id"]]
    assert audit.details["keys_revoked"] == 1

    # Calling revoke-previous again when no overlap key exists is 409
    again = _revoke_previous(owner, mid)
    assert again.status_code == 409
    assert again.json()["detail"] == key_rotation.NO_PREVIOUS_KEY.format(module=mid)


def test_rotating_twice_without_revoking_keeps_at_most_two_active_keys(db, ws, owner):
    """on (K1) -> rotate (K2) -> rotate (K3) keeps live K1 and new K3 valid while revoking pending K2,
    and does not extend K1's overlap expiry."""
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()["key"]
    second_resp = _rotate(owner, mid)
    second = second_resp.json()["key"]
    initial_expiry = second_resp.json()["module"]["key"]["previous"]["expires_at"]
    assert initial_expiry is not None

    # Shorten K1's expiry slightly so we also prove a second rotate never extends it.
    k1_row = db.get(SdkApiKey, UUID(first["id"]))
    earlier_expiry = datetime.now(timezone.utc) + timedelta(hours=12)
    k1_row.expires_at = earlier_expiry
    db.commit()

    third_resp = _rotate(owner, mid)
    assert third_resp.status_code == 200
    third = third_resp.json()["key"]
    third_prev = third_resp.json()["module"]["key"]["previous"]
    assert third_resp.json()["module"]["key"] == {
        "id": third["id"],
        "prefix": third["prefix"],
        "scopes_match": True,
        "previous": {"id": first["id"], "prefix": first["prefix"], "expires_at": third_prev["expires_at"]},
    }
    assert datetime.fromisoformat(third_prev["expires_at"]) == earlier_expiry
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [third["id"], first["id"]]
    assert ApiKeyService.validate_api_key(db, first["secret"]) is not None
    assert ApiKeyService.validate_api_key(db, second["secret"]) is None
    assert ApiKeyService.validate_api_key(db, third["secret"]) is not None

    audits = _audit(db, ws, mid, key_rotation.KEY_ROTATED)
    assert len(audits) == 2
    assert sorted(a.details["stale_keys_revoked"] for a in audits) == [0, 1]


def test_expired_previous_key_disappears_and_cannot_authenticate(db, ws, owner):
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()["key"]
    second = _rotate(owner, mid).json()["key"]

    # Expire K1 in the database.
    k1_row = db.get(SdkApiKey, UUID(first["id"]))
    k1_row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
    db.commit()

    assert ApiKeyService.validate_api_key(db, first["secret"]) is None
    assert ApiKeyService.validate_api_key(db, second["secret"]) is not None
    assert [str(k.id) for k in active_module_keys(db, ws, mid)] == [second["id"]]

    row = owner.get(f"{MODULES}/{mid}").json()
    assert row["key"] == {"id": second["id"], "prefix": second["prefix"], "scopes_match": True}
    assert "previous" not in row["key"]

    revoke_refused = _revoke_previous(owner, mid, previous_key_id=first["id"])
    assert revoke_refused.status_code == 409
    assert revoke_refused.json()["detail"] == key_rotation.NO_PREVIOUS_KEY.format(module=mid)

    # Rotating again now treats K2 as the live previous key with its own 24h overlap window.
    third_resp = _rotate(owner, mid)
    assert third_resp.status_code == 200
    assert third_resp.json()["module"]["key"]["previous"]["id"] == second["id"]


def test_revoke_previous_rejects_stale_previous_key_id_with_409(db, ws, owner, client_for):
    """2-admin stale-tab race: Admin A sees K1, Admin B revokes K1 and rotates K2 -> K3,
    then Admin A's stale revoke(K1) returns 409 and leaves K2 active."""
    mid = _seed(db, ws).module_id
    admin_b = client_for(h.member(db, ws, "admin")[0])
    k1 = _on(owner, mid).json()["key"]
    k2 = _rotate(owner, mid).json()["key"]

    # Admin A's tab observed previous = k1["id"]. Meanwhile Admin B finishes rollout and rotates again.
    assert _revoke_previous(admin_b, mid, previous_key_id=k1["id"]).status_code == 200

    # If Admin A clicks revoke right after Admin B revoked K1 (no overlap left), 409 and K2 stays valid.
    stale_after_revoke = _revoke_previous(owner, mid, previous_key_id=k1["id"])
    assert stale_after_revoke.status_code == 409
    assert ApiKeyService.validate_api_key(db, k2["secret"]) is not None

    # Admin B rotates K2 -> K3 (now K2 is the previous key).
    k3 = _rotate(admin_b, mid).json()["key"]

    # Admin A's stale tab still sends K1's id: refused with 409, and K2 is NOT revoked.
    stale_after_rotate = _revoke_previous(owner, mid, previous_key_id=k1["id"])
    assert stale_after_rotate.status_code == 409
    assert stale_after_rotate.json()["detail"] == key_rotation.STALE_PREVIOUS_KEY.format(module=mid)
    assert ApiKeyService.validate_api_key(db, k2["secret"]) is not None
    assert ApiKeyService.validate_api_key(db, k3["secret"]) is not None

    # Sending the matching previous_key_id (K2) succeeds.
    fresh_revoke = _revoke_previous(owner, mid, previous_key_id=k2["id"])
    assert fresh_revoke.status_code == 200
    assert ApiKeyService.validate_api_key(db, k2["secret"]) is None
    assert ApiKeyService.validate_api_key(db, k3["secret"]) is not None


def test_scopes_changed_gate_message_points_to_key_rotation():
    message = module_key_gate.SCOPES_CHANGED.lower()
    assert "rotate" in message
    assert "off and on" not in message


def test_switch_off_during_overlap_revokes_both_current_and_previous_keys(db, ws, owner):
    mid = _seed(db, ws).module_id
    first = _on(owner, mid).json()["key"]
    second = _rotate(owner, mid).json()["key"]

    off = _off(owner, mid)
    assert off.status_code == 200
    assert off.json()["module"]["state"] == states.OFF
    assert off.json()["module"]["key"] is None
    assert _keys(db, ws, mid, active=True) == []
    assert ApiKeyService.validate_api_key(db, first["secret"]) is None
    assert ApiKeyService.validate_api_key(db, second["secret"]) is None


# --------------------------------------------------------------------------- refusals


def test_refuses_when_module_is_off(db, ws, owner):
    mid = _seed(db, ws).module_id
    refused = _rotate(owner, mid)
    assert refused.status_code == 409
    assert refused.json()["detail"] == key_rotation.NOT_ON.format(module=mid)
    assert _keys(db, ws, mid) == []
    assert _audit(db, ws, mid, key_rotation.KEY_ROTATED) == []

    revoke_refused = _revoke_previous(owner, mid)
    assert revoke_refused.status_code == 409
    assert revoke_refused.json()["detail"] == key_rotation.REVOKE_NOT_ON.format(module=mid)


def test_refuses_when_module_has_no_service_key(db, ws, owner):
    mid = h.module_id()
    _seed(db, ws, h.manifest(mid, scopes=()))
    assert _on(owner, mid, scopes=()).status_code == 200

    refused = _rotate(owner, mid)
    assert refused.status_code == 409
    assert refused.json()["detail"] == key_rotation.NO_SERVICE_KEY.format(module=mid)
    assert _keys(db, ws, mid) == []
    assert _audit(db, ws, mid, key_rotation.KEY_ROTATED) == []


def test_refuses_when_module_is_not_allowed_not_present_or_read_only(db, ws, owner, monkeypatch):
    mid = _seed(db, ws).module_id
    _on(owner, mid)

    reg_denied = ProviderRegistry()
    reg_denied.register_provider("c1", lambda s, w, m: Answer(allowed=False, reason="No contract."))
    monkeypatch.setattr(entitlement, "REGISTRY", reg_denied)
    not_allowed = _rotate(owner, mid)
    assert not_allowed.status_code == 409 and "No contract." in not_allowed.json()["detail"]

    reg_ro = ProviderRegistry()
    reg_ro.register_provider("c2", lambda s, w, m: Answer(allowed=True, read_only=True, reason="Contract ended."))
    monkeypatch.setattr(entitlement, "REGISTRY", reg_ro)
    read_only = _rotate(owner, mid)
    assert read_only.status_code == 409 and "Contract ended." in read_only.json()["detail"]

    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    _seed(db, ws, h.manifest(mid, version="0.2.0"), with_files=False)
    not_present = _rotate(owner, mid)
    assert not_present.status_code == 409

    assert len(_keys(db, ws, mid, active=True)) == 1
    assert _audit(db, ws, mid, key_rotation.KEY_ROTATED) == []


# --------------------------------------------------------------------------- atomicity, lock gone, isolation


def test_audit_failure_rolls_back_rotated_key(db, ws, owner, monkeypatch):
    package = _seed(db, ws)
    mid = package.module_id
    first_id = _on(owner, mid).json()["key"]["id"]

    def broken(*args, **kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(key_rotation, "audit_row", broken)
    with pytest.raises(RuntimeError):
        key_rotation.rotate_key(db, Actor(workspace_id=ws, user_id=None), package)
    db.rollback()
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [first_id]


def test_package_removed_before_lock_answers_404(db, ws, owner, monkeypatch):
    package = _seed(db, ws)
    mid = package.module_id
    _on(owner, mid)
    earlier = ModulePackage(
        module_id=package.module_id, version=package.version, manifest=dict(package.manifest),
        all_files_stored=package.all_files_stored, signed_key_id=package.signed_key_id,
        services_confirmed=package.services_confirmed,
    )
    assert remove_package(db, mid, Actor(workspace_id=ws, user_id=None)) is True
    monkeypatch.setattr(modules_api, "module_state_or_404", lambda s, c, m: SimpleNamespace(package=earlier))

    assert _rotate(owner, mid).status_code == 404
    assert _revoke_previous(owner, mid).status_code == 404


def test_cross_workspace_isolation(db, ws, owner, client_for):
    mid = _seed(db, ws).module_id
    other_ws = h.workspace(db)
    other_owner = client_for(h.member(db, other_ws, "owner")[0])

    mine_first = _on(owner, mid).json()["key"]
    theirs_first = _on(other_owner, mid).json()["key"]

    mine_second = _rotate(owner, mid).json()["key"]
    # Other workspace untouched: still only their single original key
    assert [str(k.id) for k in _keys(db, other_ws, mid, active=True)] == [theirs_first["id"]]
    theirs_row = other_owner.get(f"{MODULES}/{mid}").json()
    assert theirs_row["key"] == {"id": theirs_first["id"], "prefix": theirs_first["prefix"], "scopes_match": True}
    # Other workspace cannot revoke my previous key
    assert _revoke_previous(other_owner, mid).status_code == 409

    # Revoking my previous key never touches other workspace's key
    assert _revoke_previous(owner, mid).status_code == 200
    assert [str(k.id) for k in _keys(db, ws, mid, active=True)] == [mine_second["id"]]
    assert [str(k.id) for k in _keys(db, other_ws, mid, active=True)] == [theirs_first["id"]]
    assert ApiKeyService.validate_api_key(db, mine_first["secret"]) is None
    assert ApiKeyService.validate_api_key(db, theirs_first["secret"]) is not None
    assert db.get(WorkspaceModule, (other_ws, mid)).is_on is True
