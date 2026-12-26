"""The install's stored provider keys are set by a system admin and kept in the install's own workspace,
and the install's lane reads only the install's own rows.

The install's own workspace is the operator workspace (``PLATFORM_KEY_WORKSPACE_ID``), else, on an install
one person runs for themself, the default workspace (``DEFAULT_WORKSPACE_ID``):
``core.llm.install_credentials.install_workspace_id``.

- ``PUT /api/keys/platform`` and ``DELETE /api/keys/platform/{provider}`` are a system admin's
  (``require_system_admin``); the local edition's operator is one. They write and remove the key in the
  install's own workspace, whichever workspace the admin is in, and refuse with a sentence naming
  ``PLATFORM_KEY_WORKSPACE_ID`` when the install has no workspace of its own. Removing a provider's key
  removes every credential the lane reads for it (each install-key name, in the install's workspace or with
  no workspace) and nothing else; a name the registry does not hold as a provider is refused.
- The key resolver's stored tier, the settings tiers' lookup (``get_credential_data``), the access answer
  and ``GET /api/keys/platform-status`` read only a credential in the install's workspace or with no
  workspace; a credential of the same name in another workspace is not the install's. The presence readers
  decrypt nothing.
- The lane's read is cached, and a save or a removal is seen at once.
- At start, the boot leader warns, by provider name and count, of install-key credentials kept only in
  another workspace.

In-memory SQLite over the real ORM tables (``helpers_prd285_w1_own_server``), with ``credentials`` built
so a row may have no workspace; real encryption under a key made for the test. No network.
"""
from __future__ import annotations

import ast
import inspect
import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import Column, MetaData, Table, event

from api import user_api_keys
from config import config
from core.auth import hybrid
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import STEP_UP_MARKER_ATTR
from core.auth.super_admin import SYSTEM_ADMIN_ONLY, require_system_admin
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.credentials import encryption
from core.credentials.service import CredentialStore
from core.database.database import get_db
from core.llm import install_credentials
from core.llm import manager as llm_manager
from core.llm import providers as registry
from core.llm.key_resolver import resolve_provider_key
from core.models.credentials import Credential, CredentialAuditLog, CredentialType
from services import provider_access
from services.credits import routing
from services.credits.routing import FUNDED_BY_LOCAL, Funding
from tests.helpers_prd285_w1_own_server import add_workspace, sqlite_sessions

PROVIDER = "openai"
OTHER_PROVIDER = "anthropic"
SAVED_NAME = "openai_api"
# Made-up keys, short on purpose.
INSTALL_KEY = "inst-key1"
ELSEWHERE_KEY = "else-key1"
NO_WORKSPACE_KEY = "glob-key1"
NEW_KEY = "next-key1"
MAIN = Path(__file__).resolve().parents[1] / "main.py"
YESTERDAY = datetime.utcnow() - timedelta(days=1)  # the column is naive UTC


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _credentials_table(engine) -> None:
    """``credentials`` with the model's columns, any of which but the id may be empty (a row of the
    install's own may have no workspace), and no foreign keys (SQLite here)."""
    columns = [Column(column.name, column.type, primary_key=column.primary_key)
               for column in Credential.__table__.columns]
    Table(Credential.__tablename__, MetaData(), *columns).create(bind=engine)


@pytest.fixture
def install(monkeypatch):
    """A local install with no lock and no env key; an install workspace and another workspace; the
    credential store on SQLite, under a key made for the test; the lane's cache empty."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode(), raising=False)
    monkeypatch.setattr(encryption, "_encryption_service", None)
    monkeypatch.setattr("core.llm.workspace_keys.get_platform_workspace_key", lambda _provider: None)
    monkeypatch.setattr(routing, "workspace_funding", lambda _db, _ws, background=False: Funding(FUNDED_BY_LOCAL))
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda _category, _key, default=None: default)

    sessions = sqlite_sessions()
    engine = sessions.kw["bind"]
    _credentials_table(engine)
    CredentialType.__table__.create(bind=engine)
    CredentialAuditLog.__table__.create(bind=engine)
    monkeypatch.setattr("core.database.database.SessionLocal", sessions)

    db = sessions()
    install_ws, other_ws = add_workspace(db, name="Install"), add_workspace(db, name="Elsewhere")
    generic = CredentialType(name=user_api_keys.GENERIC_CREDENTIAL_TYPE, display_name="API key", schema_definition=[])
    db.add(generic)
    db.commit()
    db.close()
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", str(install_ws))
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", str(install_ws))
    install_credentials.forget()
    yield SimpleNamespace(sessions=sessions, engine=engine, install_ws=install_ws, other_ws=other_ws,
                          type_id=generic.id)
    install_credentials.forget()


def _credential(world, workspace_id, key: str, *, name: str = SAVED_NAME, type_id=None, expires_at=None) -> int:
    """A stored credential of ``name`` holding ``key``, in ``workspace_id`` (None: no workspace)."""
    db = world.sessions()
    try:
        row = Credential(name=name, workspace_id=workspace_id, credential_type_id=type_id or world.type_id,
                         encrypted_data=encryption.get_encryption_service().encrypt_dict({"api_key": key}),
                         environment="development", is_active=True, expires_at=expires_at)
        db.add(row)
        db.commit()
        return row.id
    finally:
        db.close()


def _rows(world) -> list:
    db = world.sessions()
    try:
        return [(row.name, row.workspace_id, row.is_active) for row in db.query(Credential).all()]
    finally:
        db.close()


def _context(workspace_id, system_role: str) -> SimpleNamespace:
    """A signed-in person working in ``workspace_id``, with ``system_role`` across the install."""
    user = SimpleNamespace(id=1, system_role=system_role, email="person@example.com")
    return SimpleNamespace(workspace_id=workspace_id, user=user, auth_type="jwt")


def _calls(dependant) -> list:
    """Every dependency callable under ``dependant``, nested ones included."""
    return [call for sub in dependant.dependencies for call in (sub.call, *_calls(sub)) if call is not None]


def _permission_gates() -> dict:
    """The workspace-permission dependency each of the keys router's routes depends on, by method and path:
    the exact callables, taken from the router's own routes."""
    return {(method, route.path): call
            for route in user_api_keys.router.routes if isinstance(route, APIRoute)
            for call in _calls(route.dependant) if hasattr(call, PERMISSION_MARKER_ATTR)
            for method in route.methods}


def _client(world, ctx) -> TestClient:
    """The keys router under ``ctx``; the workspace permission granted, so only the system role decides."""
    app = FastAPI()
    app.include_router(user_api_keys.router)

    def _db():
        session = world.sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    for gate in _permission_gates().values():
        app.dependency_overrides[gate] = lambda: None
    for route in user_api_keys.router.routes:
        if isinstance(route, APIRoute):
            for call in _calls(route.dependant):
                if hasattr(call, STEP_UP_MARKER_ATTR):
                    app.dependency_overrides[call] = lambda: None
    return TestClient(app)


def _lane_key(provider: str = PROVIDER):
    """The key the install's lane resolves for ``provider`` (no workspace's own key asked for)."""
    resolved = resolve_provider_key(None, provider, workspace_id=None, agent_name="install keys test")
    return resolved.api_key if resolved is not None else None


def _access(world, workspace_id):
    """The access answer for ``PROVIDER``, as ``workspace_id`` can call it now."""
    db = world.sessions()
    try:
        return provider_access.workspace_provider_access(db, workspace_id)[PROVIDER]
    finally:
        db.close()


def _nothing_decrypts(monkeypatch) -> None:
    def _refuse(*_args, **_kwargs):
        raise AssertionError("a presence read decrypted a credential")

    monkeypatch.setattr(CredentialStore, "get_decrypted_credential", _refuse)


# ---------------------------------------------------------------------------
# Who sets them
# ---------------------------------------------------------------------------


def test_the_test_client_lifts_the_workspace_permission_of_both_routes_and_nothing_else():
    """Both routes keep ``workspace:manage``, and ``_client`` lifts exactly those callables, so a refusal in
    these tests is the system role's (``require_system_admin``), never the workspace permission's."""
    gates = _permission_gates()
    assert {("PUT", "/api/keys/platform"), ("DELETE", "/api/keys/platform/{provider}")} <= set(gates)
    assert all(getattr(gate, PERMISSION_MARKER_ATTR) == "workspace:manage" for gate in gates.values())
    assert require_system_admin not in gates.values()


def test_a_workspace_owner_who_is_not_a_system_admin_cannot_set_the_install_s_key(install):
    client = _client(install, _context(install.install_ws, "user"))

    response = client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert response.status_code == 403 and response.json()["detail"] == SYSTEM_ADMIN_ONLY
    assert _rows(install) == []


def test_a_workspace_owner_who_is_not_a_system_admin_cannot_remove_the_install_s_key(install):
    _credential(install, install.install_ws, INSTALL_KEY)
    client = _client(install, _context(install.install_ws, "user"))

    response = client.delete(f"/api/keys/platform/{PROVIDER}")

    assert response.status_code == 403 and response.json()["detail"] == SYSTEM_ADMIN_ONLY
    assert _rows(install) == [(SAVED_NAME, install.install_ws, True)]


@pytest.mark.parametrize("system_role", ["admin", "super_admin"])
def test_a_system_admin_in_another_workspace_keeps_the_key_in_the_install_s_workspace(install, system_role):
    client = _client(install, _context(install.other_ws, system_role))

    saved = client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert saved.status_code == 200 and saved.json() == {"status": "created", "provider": PROVIDER}
    assert _rows(install) == [(SAVED_NAME, install.install_ws, True)]
    assert _lane_key() == NEW_KEY

    removed = client.delete(f"/api/keys/platform/{PROVIDER}")

    assert removed.status_code == 200
    assert removed.json() == {"status": "removed", "provider": PROVIDER, "removed": 1}
    assert _rows(install) == [(SAVED_NAME, install.install_ws, False)]
    assert _lane_key() is None


def test_saving_again_updates_the_install_s_row(install):
    _credential(install, install.install_ws, INSTALL_KEY)
    client = _client(install, _context(install.other_ws, "admin"))

    response = client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert response.json() == {"status": "updated", "provider": PROVIDER}
    assert _rows(install) == [(SAVED_NAME, install.install_ws, True)]
    assert _lane_key() == NEW_KEY


def test_removing_leaves_another_workspace_s_credential_of_the_name_as_it_is(install):
    _credential(install, install.other_ws, ELSEWHERE_KEY)
    client = _client(install, _context(install.other_ws, "admin"))

    response = client.delete(f"/api/keys/platform/{PROVIDER}")

    assert response.status_code == 404
    assert _rows(install) == [(SAVED_NAME, install.other_ws, True)]


# ---------------------------------------------------------------------------
# Removing the install's key removes all the lane reads for it
# ---------------------------------------------------------------------------


def _status_says_configured(world) -> bool:
    member = _client(world, _context(world.other_ws, "user"))
    return member.get("/api/keys/platform-status").json()["platform_keys"][PROVIDER]["configured"]


def _remove(world, provider: str = PROVIDER):
    return _client(world, _context(world.other_ws, "admin")).delete(f"/api/keys/platform/{provider}")


@pytest.mark.parametrize("name", install_credentials.install_key_names(PROVIDER))
def test_removing_the_install_s_key_removes_it_under_each_of_its_names(install, name):
    _credential(install, install.install_ws, INSTALL_KEY, name=name)
    assert _lane_key() == INSTALL_KEY and _status_says_configured(install)

    response = _remove(install)

    assert response.status_code == 200
    assert response.json() == {"status": "removed", "provider": PROVIDER, "removed": 1}
    assert _rows(install) == [(name, install.install_ws, False)]
    assert _lane_key() is None and not _status_says_configured(install)


def test_removing_the_install_s_key_removes_every_name_it_is_kept_under_at_once(install):
    _credential(install, install.install_ws, INSTALL_KEY, name="development_openai_api")
    _credential(install, install.install_ws, NEW_KEY, name=SAVED_NAME)

    response = _remove(install, "OpenAI")  # the registry's slug, whatever the case

    assert response.json() == {"status": "removed", "provider": PROVIDER, "removed": 2}
    assert [active for _name, _ws, active in _rows(install)] == [False, False]
    assert _lane_key() is None and not _status_says_configured(install)


def test_removing_the_install_s_key_removes_a_row_with_no_workspace(install):
    _credential(install, None, NO_WORKSPACE_KEY)
    _credential(install, install.other_ws, ELSEWHERE_KEY)

    response = _remove(install)

    assert response.json() == {"status": "removed", "provider": PROVIDER, "removed": 1}
    assert _rows(install) == [(SAVED_NAME, None, False), (SAVED_NAME, install.other_ws, True)]
    assert _lane_key() is None and not _status_says_configured(install)


def test_removing_refuses_a_name_that_is_not_a_provider_and_touches_nothing(install):
    _credential(install, install.install_ws, INSTALL_KEY, name="github_api")
    _credential(install, install.install_ws, INSTALL_KEY, name="github")

    response = _remove(install, "github")

    assert response.status_code == 404
    assert response.json()["detail"] == user_api_keys.NOT_AN_INSTALL_KEY_PROVIDER
    assert _rows(install) == [("github_api", install.install_ws, True), ("github", install.install_ws, True)]


# ---------------------------------------------------------------------------
# The save: bounded, usable again, and on the audit record
# ---------------------------------------------------------------------------


def _audits(world) -> list:
    db = world.sessions()
    try:
        return [(row.credential_id, row.action, row.user_id, row.ip_address, row.success, row.audit_metadata)
                for row in db.query(CredentialAuditLog).order_by(CredentialAuditLog.id).all()]
    finally:
        db.close()


def _credential_ids(world) -> list:
    db = world.sessions()
    try:
        return [row.id for row in db.query(Credential).order_by(Credential.id).all()]
    finally:
        db.close()


def test_the_install_s_key_has_a_bounded_length():
    field = user_api_keys.PlatformKeyCreate.model_json_schema()["properties"]["api_key"]
    assert field["maxLength"] == user_api_keys.KEY_MAX_LENGTH


def test_saving_again_makes_an_expired_key_usable(install):
    _credential(install, install.install_ws, INSTALL_KEY, expires_at=YESTERDAY)
    assert _lane_key() is None and not _status_says_configured(install)

    saved = _client(install, _context(install.other_ws, "admin")).put(
        "/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert saved.json() == {"status": "updated", "provider": PROVIDER}
    assert _lane_key() == NEW_KEY and _status_says_configured(install)


def test_each_save_update_and_removal_is_on_the_audit_record_without_the_key(install):
    _credential(install, None, NO_WORKSPACE_KEY, name="openai")
    client = _client(install, _context(install.other_ws, "admin"))

    client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": INSTALL_KEY})
    client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})
    client.delete(f"/api/keys/platform/{PROVIDER}")

    no_workspace_id, saved_id = _credential_ids(install)
    said = {"provider": PROVIDER, "source": user_api_keys.AUDIT_SOURCE}
    assert _audits(install) == [
        (saved_id, user_api_keys.AUDIT_CREATED, "1", "testclient", True, said),
        (saved_id, user_api_keys.AUDIT_UPDATED, "1", "testclient", True, said),
        (no_workspace_id, user_api_keys.AUDIT_REMOVED, "1", "testclient", True, said),
        (saved_id, user_api_keys.AUDIT_REMOVED, "1", "testclient", True, said),
    ]
    for key in (INSTALL_KEY, NEW_KEY, NO_WORKSPACE_KEY):
        assert key not in str(_audits(install))


def test_with_no_install_workspace_saving_and_removing_are_refused_with_the_setting_named(install, monkeypatch):
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", "")
    client = _client(install, _context(install.other_ws, "super_admin"))

    saved = client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})
    removed = client.delete(f"/api/keys/platform/{PROVIDER}")

    for response in (saved, removed):
        assert response.status_code == 409
        assert response.json()["detail"] == install_credentials.NO_INSTALL_WORKSPACE
        assert "PLATFORM_KEY_WORKSPACE_ID" in response.json()["detail"]
    assert _rows(install) == []


def test_on_a_one_person_install_the_default_workspace_is_the_install_s(install, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    client = _client(install, _context(install.other_ws, "admin"))

    client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert install_credentials.install_workspace_id() == install.install_ws
    assert _rows(install) == [(SAVED_NAME, install.install_ws, True)]


@pytest.mark.parametrize("edition", ["saas", "enterprise"])
def test_where_several_people_share_the_install_only_a_named_workspace_is_the_install_s(install, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert install_credentials.install_workspace_id() == install.install_ws  # the operator named it

    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")  # the default workspace is still set
    assert install_credentials.install_workspace_id() is None
    response = _client(install, _context(install.install_ws, "admin")).put(
        "/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})

    assert response.status_code == 409 and "PLATFORM_KEY_WORKSPACE_ID" in response.json()["detail"]
    assert _rows(install) == []


def test_the_local_edition_s_operator_sets_and_removes_the_install_s_key(install, monkeypatch):
    """The context the local edition gives its one operator, with no account: a system admin."""
    monkeypatch.setattr(hybrid, "_assert_workspace_usable", lambda *_a, **_k: None)
    monkeypatch.setattr(hybrid, "_resolve_local_operator", lambda _db, email: {
        "id": 1, "email": email, "name": "Operator", "username": "operator", "avatar_url": None})
    operator = hybrid._anonymous_context(None, install.install_ws, require_auth=False)
    client = _client(install, operator)

    saved = client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})
    assert saved.status_code == 200 and _lane_key() == NEW_KEY

    removed = client.delete(f"/api/keys/platform/{PROVIDER}")
    assert removed.status_code == 200 and _lane_key() is None


# ---------------------------------------------------------------------------
# What the install's lane reads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("workspace_keys_allowed", [True, False])
def test_the_lane_resolves_the_install_s_key_from_the_install_s_workspace(install, monkeypatch,
                                                                          workspace_keys_allowed):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", workspace_keys_allowed)
    _credential(install, install.install_ws, INSTALL_KEY)

    assert _lane_key() == INSTALL_KEY


@pytest.mark.parametrize("workspace_keys_allowed", [True, False])
def test_the_lane_resolves_a_row_with_no_workspace(install, monkeypatch, workspace_keys_allowed):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", workspace_keys_allowed)
    _credential(install, None, NO_WORKSPACE_KEY)

    assert _lane_key() == NO_WORKSPACE_KEY


def test_the_install_s_own_row_comes_before_a_row_with_no_workspace(install):
    _credential(install, None, NO_WORKSPACE_KEY)
    _credential(install, install.install_ws, INSTALL_KEY)

    assert _lane_key() == INSTALL_KEY


def test_an_expired_row_of_the_install_s_workspace_does_not_hide_a_row_with_no_workspace(install):
    _credential(install, install.install_ws, INSTALL_KEY, expires_at=YESTERDAY)
    _credential(install, None, NO_WORKSPACE_KEY)

    assert _lane_key() == NO_WORKSPACE_KEY
    assert _access(install, install.other_ws).is_callable is True


def test_the_lane_and_the_presence_read_agree_on_an_expired_row(install):
    _credential(install, install.install_ws, INSTALL_KEY, expires_at=YESTERDAY)

    assert _lane_key() is None
    assert _access(install, install.other_ws).is_callable is False


@pytest.mark.parametrize("workspace_keys_allowed", [True, False])
def test_the_lane_does_not_resolve_another_workspace_s_credential_of_the_name(install, monkeypatch,
                                                                              workspace_keys_allowed):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", workspace_keys_allowed)
    for name in install_credentials.install_key_names(PROVIDER):
        _credential(install, install.other_ws, ELSEWHERE_KEY, name=name)

    assert _lane_key() is None


def test_with_no_install_workspace_the_lane_reads_only_a_row_with_no_workspace(install, monkeypatch):
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", "")
    _credential(install, install.other_ws, ELSEWHERE_KEY)

    assert _lane_key() is None

    _credential(install, None, NO_WORKSPACE_KEY)
    install_credentials.forget()
    assert _lane_key() == NO_WORKSPACE_KEY


def test_the_settings_tiers_read_only_the_install_s_credentials(install):
    """``get_credential_data``: by name, and by the provider's credential type."""
    typed = CredentialType(name="openai_api", display_name="OpenAI", schema_definition=[])
    db = install.sessions()
    db.add(typed)
    db.commit()
    type_id = typed.id
    db.close()
    _credential(install, install.other_ws, ELSEWHERE_KEY)
    _credential(install, install.other_ws, ELSEWHERE_KEY, name="a-workspace-s-own-name", type_id=type_id)

    assert llm_manager.get_credential_data(PROVIDER, service_name="orchestrator") == {}

    _credential(install, install.install_ws, INSTALL_KEY, name="the-install-s-own-name", type_id=type_id)
    install_credentials.forget()
    assert llm_manager.get_credential_data(PROVIDER, service_name="orchestrator") == {"api_key": INSTALL_KEY}


@pytest.mark.parametrize("workspace_keys_allowed", [True, False])
def test_the_access_answer_counts_only_the_install_s_credential(install, monkeypatch, workspace_keys_allowed):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", workspace_keys_allowed)
    _nothing_decrypts(monkeypatch)
    _credential(install, install.other_ws, ELSEWHERE_KEY)

    elsewhere = _access(install, install.other_ws)
    assert elsewhere.is_callable is False and elsewhere.reason == provider_access.REASON_NO_KEY

    _credential(install, install.install_ws, INSTALL_KEY)
    inside = _access(install, install.other_ws)
    assert inside.is_callable is True and inside.lane == provider_access.LANE_CREDENTIAL_STORE


@pytest.mark.parametrize("workspace_keys_allowed", [True, False])
def test_the_status_route_reports_only_the_install_s_credential(install, monkeypatch, workspace_keys_allowed):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", workspace_keys_allowed)
    _nothing_decrypts(monkeypatch)
    _credential(install, install.other_ws, ELSEWHERE_KEY)
    member = _client(install, _context(install.other_ws, "user"))  # any signed-in member reads it

    before = member.get("/api/keys/platform-status")
    assert before.status_code == 200
    assert before.json()["platform_keys"][PROVIDER] == {"configured": False}

    _credential(install, install.install_ws, INSTALL_KEY)
    after = member.get("/api/keys/platform-status").json()["platform_keys"]
    assert after[PROVIDER] == {"configured": True}
    assert after[OTHER_PROVIDER] == {"configured": False}
    assert INSTALL_KEY not in str(after)


def test_the_status_route_is_a_plain_def():
    assert not inspect.iscoroutinefunction(user_api_keys.get_platform_key_status)


# ---------------------------------------------------------------------------
# The lane's cache
# ---------------------------------------------------------------------------


def _credential_reads(engine) -> list:
    statements: list = []

    def _record(_conn, _cursor, statement, *_args):
        if "FROM credentials" in statement:
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", _record)
    return statements


def test_a_second_resolve_does_not_read_the_store_again(install):
    _credential(install, install.install_ws, INSTALL_KEY)
    reads = _credential_reads(install.engine)

    assert _lane_key() == INSTALL_KEY
    first = len(reads)
    assert first > 0
    assert _lane_key() == INSTALL_KEY
    assert len(reads) == first


def test_a_save_and_a_removal_are_seen_at_once(install):
    _credential(install, install.install_ws, INSTALL_KEY)
    assert _lane_key() == INSTALL_KEY  # now cached
    client = _client(install, _context(install.other_ws, "admin"))

    client.put("/api/keys/platform", json={"provider": PROVIDER, "api_key": NEW_KEY})
    assert _lane_key() == NEW_KEY

    client.delete(f"/api/keys/platform/{PROVIDER}")
    assert _lane_key() is None


def test_a_read_that_began_before_a_save_does_not_cache_its_answer_over_it(install, monkeypatch):
    """A save lands (``forget``) while a read is still running: that read's answer is not cached."""
    reads: list = []

    def _read(_find_row):
        reads.append(1)
        if len(reads) == 1:
            install_credentials.forget()  # the save lands now, before this read returns
            return {"api_key": INSTALL_KEY}
        return {"api_key": NEW_KEY}

    monkeypatch.setattr(install_credentials, "_read", _read)

    assert install_credentials.install_credential_data(SAVED_NAME) == {"api_key": INSTALL_KEY}
    assert install_credentials.install_credential_data(SAVED_NAME) == {"api_key": NEW_KEY}
    assert install_credentials.install_credential_data(SAVED_NAME) == {"api_key": NEW_KEY}
    assert len(reads) == 2  # the second read began after the save, so it was cached


def test_a_read_that_fails_answers_no_key_and_is_not_cached(install, monkeypatch, caplog):
    _credential(install, install.install_ws, INSTALL_KEY)
    real = CredentialStore.get_decrypted_credential

    def _fails(*_args, **_kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(CredentialStore, "get_decrypted_credential", _fails)
    with caplog.at_level(logging.ERROR, logger=install_credentials.__name__):
        assert _lane_key() is None
    assert any("could not be read" in record.getMessage() for record in caplog.records)

    monkeypatch.setattr(CredentialStore, "get_decrypted_credential", real)
    assert _lane_key() == INSTALL_KEY


# ---------------------------------------------------------------------------
# The start-up notice
# ---------------------------------------------------------------------------


def _warnings(caplog) -> list:
    return [record.getMessage() for record in caplog.records
            if record.levelno == logging.WARNING and record.name == install_credentials.__name__]


def test_the_start_up_notice_names_each_provider_whose_key_sits_only_in_another_workspace(install, caplog):
    _credential(install, install.other_ws, ELSEWHERE_KEY, name="anthropic_api")
    _credential(install, install.other_ws, ELSEWHERE_KEY, name="development_anthropic")
    _credential(install, install.other_ws, ELSEWHERE_KEY, name=SAVED_NAME)
    _credential(install, install.install_ws, INSTALL_KEY, name=SAVED_NAME)  # the install has its own: no notice

    with caplog.at_level(logging.WARNING, logger=install_credentials.__name__):
        install_credentials.warn_of_keys_kept_elsewhere()

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert registry.get_spec(OTHER_PROVIDER).label in warnings[0] and " 2 " in warnings[0]
    assert "Settings → Models" in warnings[0]  # PRD-293 §4.2: the install's provider keys are on Models
    for never in (ELSEWHERE_KEY, INSTALL_KEY, str(install.other_ws), str(install.install_ws),
                  install.other_ws.hex, install.install_ws.hex):
        assert never not in warnings[0]


def test_the_start_up_notice_says_nothing_when_every_key_is_the_install_s(install, caplog):
    _credential(install, install.install_ws, INSTALL_KEY)
    _credential(install, None, NO_WORKSPACE_KEY, name="anthropic_api")

    with caplog.at_level(logging.WARNING, logger=install_credentials.__name__):
        install_credentials.warn_of_keys_kept_elsewhere()

    assert _warnings(caplog) == []


def test_the_boot_leader_gives_the_notice_once_at_start():
    tree = ast.parse(MAIN.read_text(encoding="utf-8"))
    boot = next(node for node in tree.body
                if isinstance(node, ast.AsyncFunctionDef) and node.name == "_boot_phase_1_core")
    lock = next(node for node in ast.walk(boot) if isinstance(node, ast.With)
                and "boot_leader_lock" in ast.unparse(node.items[0].context_expr))
    body = ast.unparse(lock)
    assert body.index("if not is_leader") < body.index("warn_of_keys_kept_elsewhere()") < body.index("return seeds")


def test_the_install_workspace_is_a_uuid_or_none(install, monkeypatch):
    assert isinstance(install_credentials.install_workspace_id(), UUID)
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "not-a-workspace")
    assert install_credentials.install_workspace_id() is None
