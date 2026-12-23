"""Tests for PRD-318 US-104: Credential Store truthfulness, usage, and scoped force-delete."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import credentials as credentials_api
from api import partner_packs as partner_packs_api
from core.credentials.encryption import get_encryption_service
from core.credentials.service import CredentialInUseError, CredentialStore
from core.credentials.tester import (
    NO_TEST_MESSAGE,
    REAL_TESTABLE_TYPES,
    RESOLVE_FAILED_PREFIX,
    TELEMETRY_CREDENTIAL_TYPES,
    TELEMETRY_TEST_MESSAGE,
    VAULT_ONLY_MESSAGE,
    CredentialTester,
    effective_test_state,
    has_real_test,
)
from core.credentials.usage import force_detach_credential_usages, list_credential_usages
from core.credentials.external_sources import SOURCE_AWS_SM, SOURCE_INTERNAL
from core.models.credentials import (
    Credential,
    CredentialType,
    CredentialUse,
)
from core.models.dashboards import Dashboard, DashboardFeedValue, TelemetryDatasource
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PageDocument
from core.models.workspaces import Workspace

SEED_PATH = Path(__file__).resolve().parents[1] / "core" / "database" / "credential_types_seed.json"


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def isolated_db():
    """Real PostgreSQL session rolled back after each test."""
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    db = SessionLocal(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield db
    finally:
        db.close()
        txn.rollback()
        conn.close()


def _make_workspace(db) -> uuid.UUID:
    ws_id = uuid.uuid4()
    db.add(Workspace(id=ws_id, name=f"ws-{ws_id.hex[:8]}", slug=f"ws-{ws_id.hex[:8]}"))
    db.flush()
    return ws_id


def _ensure_type(db, name: str, display_name: str | None = None) -> CredentialType:
    existing = db.query(CredentialType).filter(CredentialType.name == name).first()
    if existing:
        return existing
    ct = CredentialType(
        name=name,
        display_name=display_name or name,
        category="other",
        schema_definition=[],
        is_active=True,
    )
    db.add(ct)
    db.flush()
    return ct


def test_all_425_seed_types_never_store_failed_without_real_check():
    """US-104 Acceptance #1: iterate all 425 seeded types; none stores 'failed' without a real check."""
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    assert len(seed) == 425

    enc = get_encryption_service()
    untested_types = [t["name"] for t in seed if not has_real_test(t["name"])]
    assert len(untested_types) == 425 - 18  # 3 telemetry + 404 other

    for type_name in untested_types:
        cred = SimpleNamespace(
            id=1,
            name=f"c-{type_name}",
            workspace_id=uuid.uuid4(),
            credential_type_id=1,
            source_kind=SOURCE_INTERNAL,
            encrypted_data=enc.encrypt_dict({"token": "secret"}),
            test_status=None,
            test_message=None,
            last_tested=None,
        )
        ctype = SimpleNamespace(id=1, name=type_name, display_name=type_name)
        db = MagicMock()
        store = CredentialStore(db)
        store.get_credential = lambda _cid, c=cred: c
        store.get_credential_type = lambda _tid, ct=ctype: ct
        store._create_audit_log = MagicMock()

        resp = _run(store.test_credential(1, user_id="u1"))
        assert cred.test_status == "not_tested", f"{type_name} stored {cred.test_status!r}"
        assert resp.status == "not_tested"
        assert "not yet implemented" not in resp.message.lower()
        if type_name in TELEMETRY_CREDENTIAL_TYPES:
            assert resp.message == TELEMETRY_TEST_MESSAGE
            assert resp.details["test_at_href"] == "/tools#telemetry-datasources"
        else:
            assert resp.message == NO_TEST_MESSAGE

    # Direct CredentialTester also returns not_tested (never 'not yet implemented') for untested types.
    async def _check_tester():
        async with CredentialTester() as tester:
            for tname in ("http_basic_auth", "github_app", "aws_credentials", "telemetry_bearer_token"):
                res = await tester.test_credential(tname, {})
                assert res["status"] == "not_tested"
                assert res["message"] == NO_TEST_MESSAGE

    _run(_check_tester())
    assert len(REAL_TESTABLE_TYPES & {t["name"] for t in seed}) == 18


def test_external_vault_untested_type_fetches_secret_fails_on_error_and_clears_on_good_read():
    """US-104.2 + Acceptance #2: external vault read counts as a check; good read clears prior failure."""
    cred = SimpleNamespace(
        id=42,
        name="Vault Basic",
        workspace_id=uuid.uuid4(),
        credential_type_id=2,
        source_kind=SOURCE_AWS_SM,
        encrypted_data=None,
        test_status=None,
        test_message=None,
        last_tested=None,
        is_active=True,
        expires_at=None,
    )
    ctype = SimpleNamespace(id=2, name="http_basic_auth", display_name="HTTP Basic Auth")
    db = MagicMock()
    store = CredentialStore(db)
    store.get_credential = lambda _cid: cred
    store.get_credential_type = lambda _tid: ctype
    store._create_audit_log = MagicMock()

    # 1. Vault fetch fails -> stored as failed, read back as failed on BOTH pages!
    store._resolve_for_test = AsyncMock(side_effect=RuntimeError("KMS AccessDenied"))
    r_fail = _run(store.test_credential(42, user_id="u1"))
    assert r_fail.success is False
    assert r_fail.status == "failed"
    assert cred.test_status == "failed"
    assert cred.test_message.startswith(RESOLVE_FAILED_PREFIX)
    assert effective_test_state(cred, "http_basic_auth")[0] == "failed"
    assert partner_packs_api._connection_health(cred, "http_basic_auth") == "failed"

    # 2. Later good vault read -> clears failed to not_tested with vault-only message!
    store._resolve_for_test = AsyncMock(return_value={"username": "u", "password": "p"})
    r_ok = _run(store.test_credential(42, user_id="u1"))
    assert r_ok.success is True
    assert r_ok.status == "not_tested"
    assert r_ok.message == VAULT_ONLY_MESSAGE
    assert cred.test_status == "not_tested"
    assert cred.test_message == VAULT_ONLY_MESSAGE
    assert effective_test_state(cred, "http_basic_auth") == ("not_tested", VAULT_ONLY_MESSAGE)
    assert partner_packs_api._connection_health(cred, "http_basic_auth") == "needs_test"


def test_old_stored_rows_read_as_not_tested_on_both_pages_and_failed_expired_distinct():
    """US-104.1 & US-104.3: stale basic-auth 'failed' & telemetry 'passed' read 'not_tested'; real failed & expired distinct."""
    now = datetime.utcnow()
    base = dict(
        id=1, name="c", credential_type_id=1, source_kind=SOURCE_INTERNAL,
        external_source_config=None, environment="production", description=None, tags=[],
        is_active=True, expires_at=None, last_tested=now, created_by="u1",
        created_at=now, updated_at=now, encrypted_data=None, workspace_id=uuid.uuid4(),
    )

    # Stale basic auth marked 'failed' by old Test -> reads not_tested on both pages.
    old_basic = SimpleNamespace(**base, test_status="failed", test_message="HTTP Basic Auth testing not yet implemented")
    assert effective_test_state(old_basic, "http_basic_auth") == ("not_tested", None)
    assert partner_packs_api._connection_health(old_basic, "http_basic_auth") == "needs_test"

    # Stale telemetry marked 'passed' by old Test -> reads not_tested on both pages.
    old_tel = SimpleNamespace(**base, test_status="passed", test_message="Resolved telemetry credential via internal_encrypted")
    assert effective_test_state(old_tel, "telemetry_bearer_token") == ("not_tested", None)
    assert partner_packs_api._connection_health(old_tel, "telemetry_bearer_token") == "needs_test"

    # Completed OAuth2 PKCE sign-in -> stays passed!
    oauth_ok = SimpleNamespace(**base, test_status="passed", test_message="OAuth connection authorized")
    assert effective_test_state(oauth_ok, "oauth2_app_connection") == ("passed", "OAuth connection authorized")
    assert partner_packs_api._connection_health(oauth_ok, "oauth2_app_connection") == "connected"

    # Real testable generic_api that failed -> reads 'failed' on Tools (never 'needs_test' / 'Not tested'!).
    real_failed = SimpleNamespace(**base, test_status="failed", test_message="401 Unauthorized")
    assert effective_test_state(real_failed, "generic_api") == ("failed", "401 Unauthorized")
    assert partner_packs_api._connection_health(real_failed, "generic_api") == "failed"

    # Expired credential (via expires_at or status='expired') -> reads 'expired'.
    expired_by_date = SimpleNamespace(**{**base, "expires_at": now - timedelta(days=1)}, test_status="passed", test_message="ok")
    assert partner_packs_api._connection_health(expired_by_date, "generic_api") == "expired"


def test_usage_lists_type_uses_ssh_note_and_database_link_opens_knowledge(isolated_db):
    """US-104.4 & US-104.5: type-based uses (GitHub App, Shopify, LinkedIn), SSH note, and /documents/database href."""
    db = isolated_db
    ws_id = _make_workspace(db)
    enc = get_encryption_service()

    def _add_cred(type_name: str) -> Credential:
        ct = _ensure_type(db, type_name)
        c = Credential(
            name=f"cred-{type_name}-{uuid.uuid4().hex[:6]}",
            credential_type_id=ct.id,
            workspace_id=ws_id,
            encrypted_data=enc.encrypt_dict({"k": "v"}),
            environment="production",
            is_active=True,
        )
        db.add(c)
        db.flush()
        return c

    c_gh = _add_cred("github_app")
    c_shop = _add_cred("shopifyAccessTokenApi")
    c_li = _add_cred("linkedInCommunityManagementOAuth2Api")
    c_ssh = _add_cred("ssh_credentials")

    assert any("GitHub App" in u.name for u in list_credential_usages(db, c_gh.id, ws_id))
    assert any("Shopify" in u.name for u in list_credential_usages(db, c_shop.id, ws_id))
    assert any("LinkedIn" in u.name for u in list_credential_usages(db, c_li.id, ws_id))
    ssh_uses = list_credential_usages(db, c_ssh.id, ws_id)
    assert any(u.name == "Agents may use this" for u in ssh_uses)

    # 104.5: Database knowledge source link opens /documents/database, NOT /settings/credentials.
    c_pg = _add_cred("postgres_credentials")
    from core.models.database_knowledge import DatabaseKnowledgeSource

    db.add(DatabaseKnowledgeSource(
        workspace_id=ws_id,
        tenant_id=1,
        name="Orders DB",
        dialect="postgresql",
        credential_id=c_pg.id,
    ))
    db.flush()
    pg_uses = list_credential_usages(db, c_pg.id, ws_id)
    db_use = next(u for u in pg_uses if u.kind == "database_knowledge")
    assert db_use.href == "/documents/database"


def test_delete_conflict_message_lists_all_six_db_losses_and_never_mentions_force_query():
    """US-104.6: 409 response names all 6 losses and never exposes '?force=true' or 'NL2SQL artifacts'."""
    ws_id = uuid.uuid4()
    cred = SimpleNamespace(id=77, workspace_id=ws_id)
    store = MagicMock()
    store.get_credential.return_value = cred
    store.delete_credential.side_effect = CredentialInUseError(
        [CredentialUse(kind="database_knowledge", id="db-1", name="Orders DB", href="/documents/database")]
    )

    app = FastAPI()
    app.include_router(credentials_api.router)
    app.dependency_overrides[credentials_api.get_request_context_hybrid] = lambda: SimpleNamespace(
        workspace_id=ws_id, auth_type="anonymous", user=SimpleNamespace(id="u1", system_role="admin")
    )
    app.dependency_overrides[credentials_api.get_credential_store] = lambda: store
    app.dependency_overrides[credentials_api.get_db] = lambda: MagicMock()
    for dep in credentials_api.MANAGERS_STEP_UP:
        app.dependency_overrides[dep.dependency] = lambda: None

    resp = TestClient(app).delete("/api/credentials/77")
    assert resp.status_code == 409
    msg = resp.json()["detail"]["message"]
    for expected in (
        "metrics",
        "dimensions",
        "saved query templates",
        "training examples",
        "benchmark results",
        "query history",
    ):
        assert expected in msg, f"missing {expected!r} in {msg!r}"
    assert "?force=true" not in msg
    assert "NL2SQL artifacts" not in msg


def test_force_delete_telemetry_credential_blanks_only_dependent_tiles(isolated_db):
    """US-104.7: force-deleting credential A blanks only tiles wired to datasource A, leaving datasource B intact."""
    db = isolated_db
    ws_id = _make_workspace(db)
    enc = get_encryption_service()
    ct = _ensure_type(db, "telemetry_bearer_token")

    cred_a = Credential(
        name="Prom Cred A", credential_type_id=ct.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"token": "tok-a"}), environment="production", is_active=True,
    )
    cred_b = Credential(
        name="Prom Cred B", credential_type_id=ct.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"token": "tok-b"}), environment="production", is_active=True,
    )
    db.add_all([cred_a, cred_b])
    db.flush()

    ds_a = TelemetryDatasource(
        id=uuid.uuid4(), workspace_id=ws_id, name="Prom A", engine="prometheus",
        base_url="https://prom-a.example", auth_mode="bearer", credential_id=cred_a.id,
        tenant_label="namespace", tenant_values=["prod"], min_interval_seconds=30, is_enabled=True,
    )
    ds_b = TelemetryDatasource(
        id=uuid.uuid4(), workspace_id=ws_id, name="Prom B", engine="prometheus",
        base_url="https://prom-b.example", auth_mode="bearer", credential_id=cred_b.id,
        tenant_label="namespace", tenant_values=["prod"], min_interval_seconds=30, is_enabled=True,
    )
    db.add_all([ds_a, ds_b])
    db.flush()

    dash = Dashboard(id=uuid.uuid4(), workspace_id=ws_id, title="Ops")
    db.add(dash)
    db.flush()

    doc = PageDocument(
        id=uuid.uuid4(),
        workspace_id=ws_id,
        owner_kind=PAGE_OWNER_DASHBOARD,
        owner_id=str(dash.id),
        page_id="main",
        default_digest="doc-digest",
        status=PAGE_SHOWN,
        document={
            "version": "1.0",
            "createSurface": {
                "surfaceId": f"dashboard_{dash.id}",
                "metadata": {
                    "extensions": {
                        "app_automatos_feeds": {
                            "feed_a": {"source": {"kind": "datasource", "engine": "prometheus", "connection_id": str(ds_a.id), "query": "up"}},
                            "feed_b": {"source": {"kind": "datasource", "engine": "prometheus", "connection_id": str(ds_b.id), "query": "up"}},
                        }
                    }
                },
            },
        },
    )
    db.add(doc)

    val_a = DashboardFeedValue(
        workspace_id=ws_id, dashboard_id=dash.id, feed_key="feed_a", feed_kind="datasource",
        definition_digest="digest-a", status="ok", data={"value": 42},
    )
    val_b = DashboardFeedValue(
        workspace_id=ws_id, dashboard_id=dash.id, feed_key="feed_b", feed_kind="datasource",
        definition_digest="digest-b", status="ok", data={"value": 99},
    )
    db.add_all([val_a, val_b])
    db.flush()

    # Force-detach credential A ONLY.
    force_detach_credential_usages(db, cred_a.id, ws_id)
    db.expire_all()

    refreshed_a = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="feed_a").one()
    refreshed_b = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key="feed_b").one()
    refreshed_ds_a = db.query(TelemetryDatasource).filter_by(id=ds_a.id).one()
    refreshed_ds_b = db.query(TelemetryDatasource).filter_by(id=ds_b.id).one()

    assert refreshed_a.status == "not_connected"
    assert refreshed_a.data is None
    assert refreshed_ds_a.credential_id is None

    # Datasource B and its tile are COMPLETELY untouched!
    assert refreshed_b.status == "ok"
    assert refreshed_b.data == {"value": 99}
    assert refreshed_ds_b.credential_id == cred_b.id


def _build_api_client(db, ws_id: uuid.UUID, monkeypatch) -> TestClient:
    monkeypatch.setattr(partner_packs_api, "partner_tools_enabled", lambda: True)
    app = FastAPI()
    app.include_router(credentials_api.router)
    app.include_router(partner_packs_api.router)
    ctx = SimpleNamespace(
        workspace_id=ws_id,
        auth_type="anonymous",
        user=SimpleNamespace(id="u1", system_role="admin"),
    )
    app.dependency_overrides[credentials_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[partner_packs_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[credentials_api.get_db] = lambda: db
    app.dependency_overrides[partner_packs_api.get_db] = lambda: db
    for route in app.routes:
        dependant = getattr(route, "dependant", None)
        if not dependant:
            continue
        for dep in getattr(dependant, "dependencies", []):
            name = getattr(dep.call, "__name__", "")
            if name in ("_check", "require_step_up", "_require"):
                app.dependency_overrides[dep.call] = lambda: None
    return TestClient(app)


def test_real_routes_return_consistent_state_for_stale_failed_expired_and_oauth(isolated_db, monkeypatch):
    """Real GET /api/credentials/, GET /api/credentials/{id}, and GET /api/partner-packs/connections agree."""
    db = isolated_db
    ws_id = _make_workspace(db)
    enc = get_encryption_service()
    ct_basic = _ensure_type(db, "http_basic_auth")
    ct_tel = _ensure_type(db, "telemetry_bearer_token")
    ct_gen = _ensure_type(db, "generic_api")
    ct_oauth = _ensure_type(db, "oauth2_app_connection")

    c_basic = Credential(
        name="Stale Basic", credential_type_id=ct_basic.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"username": "u", "password": "p"}),
        environment="production", is_active=True,
        test_status="failed", test_message="HTTP Basic Auth testing not yet implemented",
    )
    c_tel = Credential(
        name="Stale Telemetry", credential_type_id=ct_tel.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"token": "t"}),
        environment="production", is_active=True,
        test_status="passed", test_message="Resolved telemetry credential via internal_encrypted",
    )
    c_fail = Credential(
        name="Real Failed Generic", credential_type_id=ct_gen.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"api_key": "k", "base_url": "https://api.example"}),
        environment="production", is_active=True,
        test_status="failed", test_message="401 Unauthorized",
    )
    c_exp = Credential(
        name="Expired OAuth", credential_type_id=ct_oauth.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"access_token": "old"}),
        environment="production", is_active=True,
        test_status="expired", test_message="OAuth refresh rejected (invalid_grant); reconnect required.",
    )
    db.add_all([c_basic, c_tel, c_fail, c_exp])
    db.flush()

    client = _build_api_client(db, ws_id, monkeypatch)
    list_resp = client.get("/api/credentials/")
    assert list_resp.status_code == 200
    listed = {r["name"]: r for r in list_resp.json()["items"]}
    assert listed["Stale Basic"]["test_status"] == "not_tested"
    assert listed["Stale Telemetry"]["test_status"] == "not_tested"
    assert listed["Real Failed Generic"]["test_status"] == "failed"
    assert listed["Expired OAuth"]["test_status"] == "expired"

    detail_basic = client.get(f"/api/credentials/{c_basic.id}").json()
    assert detail_basic["test_status"] == "not_tested"
    assert detail_basic["test_message"] is None

    conns = {c["name"]: c for c in client.get("/api/partner-packs/connections").json()["connections"]}
    assert conns["Stale Basic"]["health"] == "needs_test"
    assert conns["Real Failed Generic"]["health"] == "failed"
    assert conns["Expired OAuth"]["health"] == "expired"


def test_oauth2_test_preserves_authorized_passed_and_advisory_delete_behavior(isolated_db, monkeypatch):
    """Authorized OAuth2 stays passed on Test; advisory usages do not block non-force delete while FK uses do."""
    db = isolated_db
    ws_id = _make_workspace(db)
    enc = get_encryption_service()

    # Authorized OAuth2 credential keeps passed state when Test is clicked.
    ct_oauth = _ensure_type(db, "oauth2_app_connection")
    c_oauth = Credential(
        name="Authorized OAuth", credential_type_id=ct_oauth.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"access_token": "tok"}),
        environment="production", is_active=True,
        test_status="passed", test_message="OAuth connection authorized",
    )
    ct_ssh = _ensure_type(db, "ssh_credentials")
    c_ssh_inactive = Credential(
        name="Inactive SSH", credential_type_id=ct_ssh.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"host": "h", "username": "u"}),
        environment="production", is_active=False,
    )
    c_ssh_active = Credential(
        name="Active SSH", credential_type_id=ct_ssh.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"host": "h", "username": "u"}),
        environment="production", is_active=True,
    )
    ct_openai = _ensure_type(db, "openai_api")
    c_model = Credential(
        name="openai_api", credential_type_id=ct_openai.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"api_key": "sk-test"}),
        environment="production", is_active=True,
    )
    db.add_all([c_oauth, c_ssh_inactive, c_ssh_active, c_model])
    db.flush()

    store = CredentialStore(db)
    oauth_res = _run(store.test_credential(c_oauth.id, user_id="u1"))
    assert oauth_res.status == "passed"
    assert c_oauth.test_status == "passed"

    # Inactive SSH shows no advisory uses.
    assert list_credential_usages(db, c_ssh_inactive.id, ws_id) == []

    # Model key reports install workspace only when workspace matches install_workspace_id().
    monkeypatch.setattr("core.llm.install_credentials.install_workspace_id", lambda: ws_id)
    assert any("Model calls" in u.name for u in list_credential_usages(db, c_model.id, ws_id))
    other_ws = uuid.uuid4()
    monkeypatch.setattr("core.llm.install_credentials.install_workspace_id", lambda: other_ws)
    assert not any("Model calls" in u.name for u in list_credential_usages(db, c_model.id, ws_id))

    # Non-force delete succeeds for advisory-only SSH credential.
    assert store.delete_credential(c_ssh_active.id, force=False) is True

    # Non-force delete blocks FK-backed telemetry credential and returns telemetry 409 wording.
    ct_tel = _ensure_type(db, "telemetry_bearer_token")
    c_tel = Credential(
        name="Prom Cred", credential_type_id=ct_tel.id, workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"token": "t"}), environment="production", is_active=True,
    )
    db.add(c_tel)
    db.flush()
    db.add(TelemetryDatasource(
        id=uuid.uuid4(), workspace_id=ws_id, name="Prom", engine="prometheus",
        base_url="https://prom.example", auth_mode="bearer", credential_id=c_tel.id,
        tenant_label="namespace", tenant_values=["prod"], min_interval_seconds=30, is_enabled=True,
    ))
    db.flush()

    client = _build_api_client(db, ws_id, monkeypatch)
    resp = client.delete(f"/api/credentials/{c_tel.id}")
    assert resp.status_code == 409
    assert "blanks only the dashboard tiles that use it" in resp.json()["detail"]["message"]
    assert credentials_api._delete_conflict_message([]) == (
        "This credential is currently used by active connections. Confirm again to detach them and delete it."
    )
