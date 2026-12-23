"""PRD-309 Wave 2: Unified credential_id binding & server-locked cluster_proxy tests."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from core.credentials.encryption import get_encryption_service
from core.credentials.external_sources import SOURCE_AWS_SM, SOURCE_INTERNAL
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_UNAVAILABLE
from services.dashboards.telemetry import cluster_proxy, datasources, http_client, runner
from services.dashboards.telemetry.datasources import (
    NewDatasource,
    create_datasource,
    list_datasources,
    load_datasource_target,
    update_datasource,
)
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem
from services.workspace_move.table_map import secret_columns

WS_A = uuid.UUID("11111111-1111-1111-1111-111111111111")
WS_B = uuid.UUID("22222222-2222-2222-2222-222222222222")

BEARER_SCHEMA = [{"name": "token", "type": "password", "required": True}]
BASIC_SCHEMA = [
    {"name": "username", "type": "string", "required": True},
    {"name": "password", "type": "password", "required": True},
]
HEADER_SCHEMA = [
    {"name": "header_name", "type": "string", "required": True},
    {"name": "header_value", "type": "password", "required": True},
]


def _make_sqlite_db():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE credential_types ("
            "id INTEGER PRIMARY KEY, name TEXT, display_name TEXT, category TEXT, "
            "icon TEXT, logo TEXT, description TEXT, schema_definition JSON, "
            "test_endpoint TEXT, documentation_url TEXT, is_system BOOLEAN DEFAULT 0, "
            "is_active BOOLEAN DEFAULT 1, created_at DATETIME, updated_at DATETIME)"
        ))
        conn.execute(text(
            "CREATE TABLE credentials ("
            "id INTEGER PRIMARY KEY, name TEXT, credential_type_id INTEGER, workspace_id TEXT, "
            "source_kind TEXT DEFAULT 'internal_encrypted', external_source_config JSON, "
            "encrypted_data TEXT, environment TEXT DEFAULT 'development', description TEXT, "
            "tags JSON, is_active BOOLEAN DEFAULT 1, expires_at DATETIME, last_tested DATETIME, "
            "test_status TEXT DEFAULT 'not_tested', test_message TEXT, created_by TEXT, "
            "created_at DATETIME, updated_at DATETIME)"
        ))
        conn.execute(text(
            "CREATE TABLE telemetry_datasources ("
            "id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, name TEXT NOT NULL, "
            "engine TEXT NOT NULL, base_url TEXT NOT NULL, auth_mode TEXT NOT NULL DEFAULT 'none', "
            "credential_encrypted TEXT, credential_id INTEGER, tenant_label TEXT NOT NULL, "
            "tenant_values JSON NOT NULL, min_interval_seconds INTEGER, "
            "is_enabled BOOLEAN NOT NULL DEFAULT 1, allow_agent_read BOOLEAN NOT NULL DEFAULT 0, created_by INTEGER, "
            "created_at DATETIME, updated_at DATETIME, "
            "UNIQUE (workspace_id, name))"
        ))
        conn.execute(text(
            "CREATE TABLE credential_audit_logs ("
            "id INTEGER PRIMARY KEY, credential_id INTEGER, workspace_id TEXT, action TEXT NOT NULL, user_id TEXT, "
            "actor_hash TEXT, ip_address TEXT, success BOOLEAN, error_message TEXT, metadata JSON, "
            "created_at DATETIME)"
        ))
    Session = sessionmaker(bind=engine)
    db = Session()
    db.add_all([
        CredentialType(id=1, name="telemetry_bearer_token", display_name="Telemetry Bearer", category="observability", schema_definition=BEARER_SCHEMA),
        CredentialType(id=2, name="telemetry_basic_auth", display_name="Telemetry Basic", category="observability", schema_definition=BASIC_SCHEMA),
        CredentialType(id=3, name="telemetry_custom_header", display_name="Telemetry Header", category="observability", schema_definition=HEADER_SCHEMA),
    ])
    db.commit()
    return db


def _caller(ws_id: uuid.UUID = WS_A) -> PageCaller:
    return PageCaller(workspace_id=ws_id, user_id=1, role="owner")


def _patch_common(monkeypatch):
    monkeypatch.setattr(datasources, "resolve_telemetry_target", lambda url: SimpleNamespace(ok=True))
    monkeypatch.setattr(datasources, "audit_workspace", lambda *a, **k: None)
    monkeypatch.setattr(datasources, "_purge_dependent_cache", lambda *a, **k: 0)


# ---------------------------------------------------------------------------
# 1. Locked cluster_proxy auth mode & ESO file token rotation
# ---------------------------------------------------------------------------

def test_cluster_proxy_reads_and_reloads_eso_token_file_and_sets_workspace_header(tmp_path, monkeypatch):
    tok_file = tmp_path / "proxy-token"
    tok_file.write_text(json.dumps({"current": "tok-v1", "previous": "tok-v0"}), encoding="utf-8")
    monkeypatch.setattr(http_client.config, "TELEMETRY_PROXY_AUTH_FILE", str(tok_file))
    monkeypatch.setattr(http_client.config, "TELEMETRY_PROXY_URL", "http://telemetry-proxy.automatos.svc:8090")

    h1 = http_client.build_auth_headers(
        "cluster_proxy", None, workspace_id=str(WS_A), base_url="http://telemetry-proxy.automatos.svc:8090"
    )
    assert h1["Authorization"] == "Bearer tok-v1"
    assert h1["X-Automatos-Workspace-Id"] == str(WS_A)

    # Rotate on disk (ESO Secret sync) — next call picks up new token without restart
    tok_file.write_text(json.dumps({"current": "tok-v2", "previous": "tok-v1"}), encoding="utf-8")
    h2 = http_client.build_auth_headers(
        "cluster_proxy", None, workspace_id=str(WS_A), base_url="http://telemetry-proxy.automatos.svc:8090"
    )
    assert h2["Authorization"] == "Bearer tok-v2"

    # Plain-text token file also supported
    tok_file.write_text("plain-tok-v3\n", encoding="utf-8")
    h3 = http_client.build_auth_headers(
        "cluster_proxy", None, workspace_id=str(WS_A), base_url="http://telemetry-proxy.automatos.svc:8090"
    )
    assert h3["Authorization"] == "Bearer plain-tok-v3"

    # Runtime SSRF guard: missing or mismatched base_url is refused before reading token
    with pytest.raises(http_client.TelemetryHttpError, match="TELEMETRY_PROXY_URL"):
        http_client.build_auth_headers("cluster_proxy", None, workspace_id=str(WS_A), base_url=None)
    with pytest.raises(http_client.TelemetryHttpError, match="TELEMETRY_PROXY_URL"):
        http_client.build_auth_headers(
            "cluster_proxy", None, workspace_id=str(WS_A), base_url="https://attacker.example.com"
        )


def test_cluster_proxy_requires_workspace_id_and_refuses_missing_file(monkeypatch):
    monkeypatch.setattr(http_client.config, "TELEMETRY_PROXY_AUTH_FILE", "")
    with pytest.raises(http_client.TelemetryHttpError, match="workspace_id"):
        http_client.build_auth_headers("cluster_proxy", None, workspace_id=None)
    with pytest.raises(http_client.TelemetryHttpError, match="not configured"):
        http_client.build_auth_headers("cluster_proxy", None, workspace_id=str(WS_A))


def test_cluster_proxy_defaults_and_strict_locking(tmp_path, monkeypatch):
    tok_file = tmp_path / "proxy-token"
    tok_file.write_text("cluster-tok-1", encoding="utf-8")
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_URL", "http://telemetry-proxy.automatos.svc:8090")
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_AUTH_FILE", str(tok_file))
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_TENANT_LABEL", "namespace")
    monkeypatch.setattr(
        cluster_proxy.config,
        "TELEMETRY_PROXY_ALLOWED_WORKSPACES",
        json.dumps({str(WS_A): ["automatos", "payments"]}),
    )
    _patch_common(monkeypatch)

    defaults_a = cluster_proxy.get_cluster_proxy_defaults_sync(WS_A)
    assert defaults_a["available"] is True
    assert defaults_a["base_url"] == "http://telemetry-proxy.automatos.svc:8090"
    assert defaults_a["allowed_tenant_values"] == ["automatos", "payments"]

    # Unlisted workspace gets available=False
    assert cluster_proxy.get_cluster_proxy_defaults_sync(WS_B)["available"] is False

    db = _make_sqlite_db()
    try:
        # Valid cluster_proxy create succeeds with zero stored credentials
        created = create_datasource(
            db,
            _caller(WS_A),
            NewDatasource(
                name="Cluster Prometheus",
                engine="prometheus",
                base_url="http://telemetry-proxy.automatos.svc:8090",
                tenant_label="namespace",
                tenant_values=["automatos"],
                auth_mode="cluster_proxy",
            ),
        )
        assert created["auth_mode"] == "cluster_proxy"
        assert created["has_credential"] is True
        assert created["credential_id"] is None

        # SSRF base_url mismatch refused (422)
        with pytest.raises(PageProblem) as exc:
            create_datasource(
                db,
                _caller(WS_A),
                NewDatasource(
                    name="Evil SSRF",
                    engine="prometheus",
                    base_url="https://attacker.example.com",
                    tenant_label="namespace",
                    tenant_values=["automatos"],
                    auth_mode="cluster_proxy",
                ),
            )
        assert exc.value.status == UNFIT

        # Cross-workspace namespace escalation refused (422)
        with pytest.raises(PageProblem) as exc:
            create_datasource(
                db,
                _caller(WS_A),
                NewDatasource(
                    name="Cross NS",
                    engine="prometheus",
                    base_url="http://telemetry-proxy.automatos.svc:8090",
                    tenant_label="namespace",
                    tenant_values=["kube-system"],
                    auth_mode="cluster_proxy",
                ),
            )
        assert exc.value.status == UNFIT

        # PATCH cannot mutate base_url away from locked TELEMETRY_PROXY_URL
        with pytest.raises(PageProblem) as exc:
            update_datasource(
                db,
                _caller(WS_A),
                created["id"],
                {"base_url": "https://evil.example.com"},
            )
        assert exc.value.status == UNFIT
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. Credential Store binding (internal + external vault) & cache purge
# ---------------------------------------------------------------------------

def test_datasource_credential_id_binding_resolution_and_cache_purge(monkeypatch):
    _patch_common(monkeypatch)
    purged_calls = []
    monkeypatch.setattr(datasources, "_purge_dependent_cache", lambda *a, **k: purged_calls.append(a[2]) or 1)

    db = _make_sqlite_db()
    enc = get_encryption_service()
    try:
        cred_bearer_a = Credential(
            id=10,
            name="Prod Prom Token",
            credential_type_id=1,
            workspace_id=WS_A,
            source_kind=SOURCE_INTERNAL,
            encrypted_data=enc.encrypt_dict({"token": "prom-tok-secret"}),
            is_active=True,
        )
        cred_basic_a = Credential(
            id=11,
            name="Prod Loki Basic",
            credential_type_id=2,
            workspace_id=WS_A,
            source_kind=SOURCE_INTERNAL,
            encrypted_data=enc.encrypt_dict({"username": "loki", "password": "pw"}),
            is_active=True,
        )
        cred_ext_a = Credential(
            id=12,
            name="AWS Vault Prom Token",
            credential_type_id=1,
            workspace_id=WS_A,
            source_kind=SOURCE_AWS_SM,
            external_source_config={"secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom-Ab12Cd", "region": "eu-north-1"},
            encrypted_data=None,
            is_active=True,
        )
        cred_other_ws = Credential(
            id=13,
            name="Other WS Token",
            credential_type_id=1,
            workspace_id=WS_B,
            source_kind=SOURCE_INTERNAL,
            encrypted_data=enc.encrypt_dict({"token": "other-ws"}),
            is_active=True,
        )
        db.add_all([cred_bearer_a, cred_basic_a, cred_ext_a, cred_other_ws])
        db.commit()

        # Cross-workspace credential refused
        with pytest.raises(PageProblem) as exc:
            create_datasource(
                db,
                _caller(WS_A),
                NewDatasource(
                    name="Cross WS Cred",
                    engine="prometheus",
                    base_url="https://prom.example.com",
                    tenant_label="namespace",
                    tenant_values=["prod"],
                    auth_mode="bearer",
                    credential_id=13,
                ),
            )
        assert exc.value.status == UNFIT

        # Incompatible type (basic credential on bearer datasource) refused
        with pytest.raises(PageProblem) as exc:
            create_datasource(
                db,
                _caller(WS_A),
                NewDatasource(
                    name="Wrong Cred Type",
                    engine="prometheus",
                    base_url="https://prom.example.com",
                    tenant_label="namespace",
                    tenant_values=["prod"],
                    auth_mode="bearer",
                    credential_id=11,
                ),
            )
        assert exc.value.status == UNFIT

        # Valid internal credential binding works & resolves at runtime
        created = create_datasource(
            db,
            _caller(WS_A),
            NewDatasource(
                name="Prod Prom",
                engine="prometheus",
                base_url="https://prom.example.com",
                tenant_label="namespace",
                tenant_values=["prod"],
                auth_mode="bearer",
                credential_id=10,
            ),
        )
        assert created["credential_id"] == 10
        assert created["credential_name"] == "Prod Prom Token"
        assert created["credential_source_kind"] == SOURCE_INTERNAL
        assert created["has_credential"] is True

        target = load_datasource_target(db, WS_A, created["id"])
        assert target.credential == "prom-tok-secret"

        # Rebinding to AWS external vault credential purges dependent cache and resolves via CredentialResolver
        updated = update_datasource(db, _caller(WS_A), created["id"], {"credential_id": 12})
        assert updated["credential_id"] == 12
        assert updated["credential_source_kind"] == SOURCE_AWS_SM
        assert created["id"] in purged_calls

        monkeypatch.setattr(
            "services.dashboards.telemetry.credential_binding.resolve_external_sync",
            lambda **_kw: {"token": "aws-vault-live-token"},
        )
        ext_target = load_datasource_target(db, WS_A, created["id"])
        assert ext_target.credential == "aws-vault-live-token"

        # list_datasources returns credential summary without N+1
        listed = list_datasources(db, WS_A)
        assert listed[0]["credential_name"] == "AWS Vault Prom Token"
        assert listed[0]["credential_source_kind"] == SOURCE_AWS_SM

        # Switching from inline credential to credential_id clears credential_encrypted
        row = db.query(TelemetryDatasource).filter(TelemetryDatasource.id == uuid.UUID(created["id"])).first()
        assert row.credential_encrypted is None
    finally:
        db.close()


def test_cluster_defaults_route_requires_managers_and_table_map_classifies_credential_id():
    from api import dashboard_datasources

    routes = [r for r in dashboard_datasources.router.routes if r.path == "/api/dashboards/datasources/cluster-defaults"]
    assert len(routes) == 1
    assert len(routes[0].dependencies) >= 2  # NO_KEY + workspace:manage

    cols = secret_columns("telemetry_datasources")
    assert "credential_encrypted" in cols
    assert "credential_id" in cols


def test_runtime_cluster_proxy_drift_and_expired_credential_refusal(tmp_path, monkeypatch):
    _patch_common(monkeypatch)
    tok_file = tmp_path / "proxy-token"
    tok_file.write_text("tok-live", encoding="utf-8")
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_URL", "http://telemetry-proxy.automatos.svc:8090")
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_AUTH_FILE", str(tok_file))
    monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_TENANT_LABEL", "namespace")
    monkeypatch.setattr(
        cluster_proxy.config,
        "TELEMETRY_PROXY_ALLOWED_WORKSPACES",
        json.dumps({str(WS_A): ["automatos"]}),
    )

    db = _make_sqlite_db()
    enc = get_encryption_service()
    try:
        db.add(
            Credential(
                id=20,
                name="Expired Token",
                credential_type_id=1,
                workspace_id=WS_A,
                source_kind=SOURCE_INTERNAL,
                encrypted_data=enc.encrypt_dict({"token": "old"}),
                is_active=True,
                expires_at=datetime.utcnow() - timedelta(hours=1),
            )
        )
        db.commit()

        with pytest.raises(PageProblem) as exc:
            create_datasource(
                db,
                _caller(WS_A),
                NewDatasource(
                    name="Expired DS", engine="prometheus", base_url="https://prom.example.com",
                    tenant_label="namespace", tenant_values=["prod"], auth_mode="bearer", credential_id=20,
                ),
            )
        assert exc.value.status == UNFIT

        cp = create_datasource(
            db,
            _caller(WS_A),
            NewDatasource(
                name="Cluster Prom", engine="prometheus", base_url="http://telemetry-proxy.automatos.svc:8090",
                tenant_label="namespace", tenant_values=["automatos"], auth_mode="cluster_proxy",
            ),
        )
        monkeypatch.setattr(cluster_proxy.config, "TELEMETRY_PROXY_URL", "http://new-proxy.automatos.svc:8090")
        with pytest.raises(PageProblem, match="TELEMETRY_PROXY_URL"):
            load_datasource_target(db, WS_A, cp["id"])
    finally:
        db.close()


def test_patch_credential_edge_cases_and_runner_degrades_on_inactive_bound_cred(monkeypatch):
    _patch_common(monkeypatch)
    monkeypatch.setattr(datasources.config, "DASHBOARD_TELEMETRY_ENABLED", True)

    db = _make_sqlite_db()
    enc = get_encryption_service()
    try:
        valid_cred = Credential(
            id=21,
            name="Valid Token",
            credential_type_id=1,
            workspace_id=WS_A,
            source_kind=SOURCE_INTERNAL,
            encrypted_data=enc.encrypt_dict({"token": "live"}),
            is_active=True,
        )
        db.add(valid_cred)
        db.commit()

        ds = create_datasource(
            db,
            _caller(WS_A),
            NewDatasource(
                name="Inline Bearer", engine="prometheus", base_url="https://prom.example.com",
                tenant_label="namespace", tenant_values=["prod"], auth_mode="bearer", credential="plain-bearer-token",
            ),
        )
        with pytest.raises(PageProblem, match="credential_id cannot be set"):
            update_datasource(db, _caller(WS_A), ds["id"], {"auth_mode": "none", "credential_id": 21})

        with pytest.raises(PageProblem):
            update_datasource(db, _caller(WS_A), ds["id"], {"auth_mode": "header", "credential_id": None})

        update_datasource(db, _caller(WS_A), ds["id"], {"credential_id": 21})
        valid_cred.is_active = False
        db.commit()

        feed = Feed(
            key="m1",
            kind="datasource",
            source={"kind": "datasource", "connection_id": ds["id"], "engine": "prometheus", "query": "up"},
            shape={"kind": "value"},
            every=60,
            digest="test-digest",
        )

        async def _db_work(fn, *args):
            return fn(db, *args)

        outcome = asyncio.run(runner.run_datasource_feed(feed, WS_A, db_work=_db_work))
        assert outcome.status == STATUS_UNAVAILABLE
        assert "missing or inactive" in (outcome.error or "")
    finally:
        db.close()


def test_external_vault_resolution_audits_success_and_failure_and_internal_skips_cache(monkeypatch):
    from core.credentials.resolver import get_credential_resolver
    from services.dashboards.telemetry import credential_binding

    resolver = get_credential_resolver()
    resolver._id_cache.clear()
    audit_events = []
    monkeypatch.setattr(
        resolver,
        "_record_external_audit",
        lambda _db, cred, **kw: audit_events.append((cred.id, kw["service_name"], kw["success"], kw.get("error_message"))),
    )

    enc = get_encryption_service()
    internal_snap = credential_binding.BoundCredentialSnapshot(
        credential_id=30,
        workspace_id=WS_A,
        source_kind=SOURCE_INTERNAL,
        encrypted_data=enc.encrypt_dict({"token": "local-tok"}),
        external_source_config=None,
        schema_definition=BEARER_SCHEMA,
        updated_at=None,
    )
    assert credential_binding.resolve_snapshot_sync(internal_snap, "bearer") == "local-tok"
    assert len(resolver._id_cache) == 0

    ext_snap = credential_binding.BoundCredentialSnapshot(
        credential_id=31,
        workspace_id=WS_A,
        source_kind=SOURCE_AWS_SM,
        encrypted_data=None,
        external_source_config={"secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/p-Ab12Cd"},
        schema_definition=BEARER_SCHEMA,
        updated_at=None,
    )
    monkeypatch.setattr(credential_binding, "resolve_external_sync", lambda **_kw: {"token": "ext-tok"})
    assert credential_binding.resolve_snapshot_sync(ext_snap, "bearer") == "ext-tok"
    assert audit_events[-1] == (31, "telemetry_datasource", True, None)

    resolver._id_cache.clear()
    monkeypatch.setattr(
        credential_binding,
        "resolve_external_sync",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("vault denied")),
    )
    with pytest.raises(PageProblem) as refused:
        credential_binding.resolve_snapshot_sync(ext_snap, "bearer")
    # The vault's own words stay in the server log and the credential's audit row; the reader gets one sentence.
    assert refused.value.message == credential_binding.NOT_RESOLVED
    assert "vault denied" not in refused.value.message
    assert audit_events[-1][0:3] == (31, "telemetry_datasource", False)
    assert "vault denied" in (audit_events[-1][3] or "")

    # Malformed external secret (e.g. newline injection) audits fetch ONCE and raises PageProblem on cache hit too
    resolver._id_cache.clear()
    audit_events.clear()
    monkeypatch.setattr(credential_binding, "resolve_external_sync", lambda **_kw: {"token": "bad\ntoken"})
    with pytest.raises(PageProblem):
        credential_binding.resolve_snapshot_sync(ext_snap, "bearer")
    assert audit_events == [(31, "telemetry_datasource", True, None)]
    with pytest.raises(PageProblem):
        credential_binding.resolve_snapshot_sync(ext_snap, "bearer")
    assert len(audit_events) == 1
