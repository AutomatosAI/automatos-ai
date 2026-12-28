"""PRD-322 Wave 1 (US-103) — Read-only GET /api/v1/connections registry tests against real Postgres."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import connections_registry as conn_api
from core.connections.registry import list_workspace_connections
from core.credentials.encryption import get_encryption_service
from core.models.channels import ChannelConnection
from core.models.cli_hosts import CliHost, CliHostScope
from core.models.cloud_sync import CloudSyncConfig
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from core.models.database_knowledge import DatabaseKnowledgeSource
from core.models.sandbox_sessions import SandboxSession
from core.models.tool_assignments import WorkspaceToolConfig
from core.models.core import User
from core.models.workspaces import Workspace


@pytest.fixture()
def isolated_db():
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
    db.add(Workspace(id=ws_id, name=f"w1-{ws_id.hex[:6]}", slug=f"w1-{ws_id.hex[:6]}"))
    db.flush()
    return ws_id


def _ensure_cred_type(db, name: str) -> CredentialType:
    existing = db.query(CredentialType).filter(CredentialType.name == name).first()
    if existing is not None:
        return existing
    ct = CredentialType(name=name, display_name=name, category="sandbox", schema_definition=[], is_active=True)
    db.add(ct)
    db.flush()
    return ct


def _ensure_user(db, uid: int) -> int:
    existing = db.query(User).filter(User.id == uid).first()
    if existing is not None:
        return existing.id
    u = User(id=uid, username=f"user{uid}", email=f"u{uid}@exp.test", name=f"User {uid}")
    db.add(u)
    db.flush()
    return u.id


def _seed_workspace_silos(db, ws_id: uuid.UUID, *, owner_uid: int = 101, other_uid: int = 202) -> None:
    _ensure_user(db, owner_uid)
    _ensure_user(db, other_uid)
    enc = get_encryption_service()
    entity = ComposioEntity(workspace_id=ws_id, composio_entity_id=f"ent-{ws_id.hex[:8]}")
    db.add(entity)
    db.flush()
    c_gmail = ComposioConnection(
        entity_id=entity.id,
        app_name="GMAIL",
        alias="default",
        scope_tier="read_only",
        is_default=True,
        inheritable=True,
        status="active",
        connection_id="ca_gmail_ro",
    )
    c_drive = ComposioConnection(
        entity_id=entity.id,
        app_name="GOOGLEDRIVE",
        alias="default",
        scope_tier="standard",
        is_default=True,
        inheritable=True,
        status="active",
        connection_id="ca_drive",
    )
    db.add_all([c_gmail, c_drive])
    db.flush()
    db.add(CloudSyncConfig(connection_id=c_drive.id, root_folder_path="/Docs", sync_enabled=True))
    db.add(
        WorkspaceToolConfig(
            workspace_id=ws_id,
            tool_id="mcp:linear",
            display_name="Linear MCP",
            enabled=True,
            configuration={"endpoint_url": "https://user:mcp_secret@mcp.linear.internal/sse"},
        )
    )
    db.add(
        WorkspaceToolConfig(
            workspace_id=ws_id,
            tool_id="partner:billing",
            display_name="Billing API",
            enabled=True,
            configuration={"pack": {"base_url": "https://user:pack_secret@billing.internal"}},
        )
    )
    db.add(
        TelemetryDatasource(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            name="Prod Prom",
            engine="prometheus",
            base_url="https://prom.internal",
            auth_mode="none",
            tenant_label="namespace",
            tenant_values=["prod"],
            min_interval_seconds=30,
            is_enabled=True,
        )
    )
    db.add(
        SandboxSession(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            task_id="TASK-1",
            agent_id=1,
            driver="docker_local",
            status="active",
            repo="acme/web",
            branch_prefix="automatos/task-1",
            image_ref="sandbox:local",
            egress_mode="git_proxy_only",
            allow_write=True,
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    )
    db.add_all([
        CliHost(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            name="Shared Runner",
            token_hash=f"secret-hash-shared-{ws_id.hex[:8]}",
            status="online",
            access_scope=CliHostScope.WORKSPACE_SHARED.value,
            owner_user_id=owner_uid,
            capabilities={"allow_dirs": ["/srv/shared"]},
        ),
        CliHost(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            name="Owner Private Laptop",
            token_hash=f"secret-hash-private-{ws_id.hex[:8]}",
            status="online",
            access_scope=CliHostScope.PRIVATE.value,
            owner_user_id=owner_uid,
            capabilities={"allow_dirs": ["/Users/owner/secrets"]},
        ),
        CliHost(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            name="Other Member Laptop",
            token_hash=f"secret-hash-other-{ws_id.hex[:8]}",
            status="online",
            access_scope=CliHostScope.PRIVATE.value,
            owner_user_id=other_uid,
            capabilities={"allow_dirs": ["/Users/other/secrets"]},
        ),
    ])
    ct_docker = _ensure_cred_type(db, "docker_sandboxes")
    ct_pg = _ensure_cred_type(db, "postgres_credentials")
    cred_docker = Credential(
        name="BYO Docker",
        credential_type_id=ct_docker.id,
        workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"token": "dckr_pat_super_secret"}),
        environment="production",
        is_active=True,
    )
    cred_pg = Credential(
        name="Orders PG Cred",
        credential_type_id=ct_pg.id,
        workspace_id=ws_id,
        encrypted_data=enc.encrypt_dict({"host": "pg.internal", "password": "pg-secret-password"}),
        environment="production",
        is_active=True,
    )
    db.add_all([cred_docker, cred_pg])
    db.flush()
    db.add(
        DatabaseKnowledgeSource(
            workspace_id=ws_id,
            tenant_id=1,
            name="Orders Postgres",
            dialect="postgresql",
            credential_id=cred_pg.id,
        )
    )
    db.add(
        ChannelConnection(
            workspace_id=ws_id,
            platform="slack",
            mode="webhook",
            status="active",
            config={"bot_token": "xoxb-super-secret"},
        )
    )
    db.flush()


def test_unified_registry_projects_silos_enforces_edition_and_role_redaction(isolated_db):
    db = isolated_db
    ws_a = _make_workspace(db)
    ws_b = _make_workspace(db)
    _seed_workspace_silos(db, ws_a, owner_uid=101, other_uid=202)
    _seed_workspace_silos(db, ws_b, owner_uid=303, other_uid=404)

    probe = lambda: {"available": True, "engine": "prometheus", "base_url": "http://prom.svc", "tenant_label": "ns", "allowed_tenant_values": ["prod"]}

    # 1. Admin on SaaS sees all silos for ws_a ONLY, plus Cluster Prometheus suggestion, zero secrets.
    admin_res = list_workspace_connections(
        db, ws_a, viewer_user_id=101, can_manage=True, edition_override="saas", cluster_proxy_probe=probe
    )
    payload = admin_res.model_dump_json()
    for secret in ("secret-hash", "dckr_pat_super_secret", "xoxb-super-secret", "/Users/owner/secrets", "/srv/shared"):
        assert secret not in payload
    assert admin_res.composio_enabled is True
    assert len(admin_res.suggestions) == 1
    assert admin_res.suggestions[0].suggestion_id == "auto:cluster_prometheus"
    assert set(admin_res.silo_counts) >= {
        "composio_connections",
        "cloud_sync_config",
        "workspace_tool_config:mcp",
        "workspace_tool_config:partner",
        "telemetry_datasources",
        "sandbox_sessions",
        "cli_hosts",
        "byo_sandbox_credentials",
        "database_knowledge_sources",
        "channel_connections",
    }
    # Admin sees all 3 hosts in ws_a (never ws_b).
    host_names = {c.display_name for c in admin_res.connections if c.source_silo == "cli_hosts"}
    assert host_names == {"Shared Runner", "Owner Private Laptop", "Other Member Laptop"}

    # 2. Viewer (uid=202) sees own private host + shared host, NEVER owner's private host, NO metadata, NO suggestions.
    viewer_res = list_workspace_connections(
        db, ws_a, viewer_user_id=202, can_manage=False, edition_override="saas", cluster_proxy_probe=probe
    )
    viewer_hosts = {c.display_name for c in viewer_res.connections if c.source_silo == "cli_hosts"}
    assert viewer_hosts == {"Shared Runner", "Other Member Laptop"}
    assert viewer_res.suggestions == []
    assert all(c.metadata is None and c.can_manage is False for c in viewer_res.connections)
    assert "mcp.linear.internal" not in viewer_res.model_dump_json()
    assert "prom.internal" not in viewer_res.model_dump_json()

    # 3. Enterprise edition skips Composio & cloud_sync cleanly while keeping native/MCP/OpenAPI silos.
    ent_res = list_workspace_connections(
        db, ws_a, viewer_user_id=101, can_manage=True, edition_override="enterprise"
    )
    assert ent_res.composio_enabled is False
    assert all(c.provider_kind != "composio" for c in ent_res.connections)
    assert "composio_connections" not in ent_res.silo_counts
    assert "cloud_sync_config" not in ent_res.silo_counts

    # 4. Capability & category filters work cleanly.
    sbx_only = list_workspace_connections(
        db, ws_a, viewer_user_id=101, can_manage=True, capability="sandbox", edition_override="saas"
    )
    assert sbx_only.total >= 5
    assert all("sandbox" in c.capabilities for c in sbx_only.connections)


def test_codegraph_source_url_sanitized_and_local_paths_omitted(isolated_db):
    db = isolated_db
    ws_id = _make_workspace(db)
    db.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS codegraph_projects (
                id SERIAL PRIMARY KEY,
                workspace_id UUID NOT NULL,
                name TEXT NOT NULL,
                source_type TEXT,
                source_url TEXT,
                status TEXT
            )
            """
        )
    )
    db.execute(
        text(
            """
            INSERT INTO codegraph_projects (workspace_id, name, source_type, source_url, status)
            VALUES
                (:ws, 'Remote Repo', 'github', 'https://user:ghp_secret@github.com/acme/repo.git', 'ready'),
                (:ws, 'Local Repo', 'local', '/Users/dave/private/local-repo', 'ready'),
                (:ws, 'File URI Repo', 'git', 'file:///etc/passwd', 'ready')
            """
        ),
        {"ws": str(ws_id)},
    )
    res = list_workspace_connections(db, ws_id, viewer_user_id=1, can_manage=True, category="git_and_code")
    by_name = {c.display_name: c for c in res.connections}
    assert by_name["Remote Repo"].metadata["source_url"] == "https://github.com/acme/repo.git"
    assert "ghp_secret" not in res.model_dump_json()
    assert by_name["Local Repo"].metadata["source_url"] is None
    assert by_name["File URI Repo"].metadata["source_url"] is None
    assert "/Users/dave" not in res.model_dump_json()
    assert "/etc/passwd" not in res.model_dump_json()


def test_connections_http_route_enforces_filters_and_redaction(isolated_db, monkeypatch):
    db = isolated_db
    ws_id = _make_workspace(db)
    _seed_workspace_silos(db, ws_id)
    db.commit()

    app = FastAPI()
    app.include_router(conn_api.router)
    ctx = SimpleNamespace(workspace_id=ws_id, auth_type="anonymous", user=SimpleNamespace(id="101"))
    app.dependency_overrides[conn_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[conn_api.get_db] = lambda: db
    for dep in conn_api._READ_DEPS:
        app.dependency_overrides[dep.dependency] = lambda: None
    monkeypatch.setattr(conn_api, "workspace_permission_granted", lambda _db, _ctx, _perm: False)
    monkeypatch.setattr(conn_api, "resolve_user_pk", lambda _db, _ctx: 202)

    resp = TestClient(app).get("/api/v1/connections?capability=data_source")
    assert resp.status_code == 200
    body = resp.json()
    assert body["suggestions"] == []
    assert body["total"] >= 3
    assert all("data_source" in item["capabilities"] for item in body["connections"])
    assert all(item["metadata"] is None for item in body["connections"])


def test_connections_http_route_admin_calls_cluster_probe_and_strips_url_secrets(isolated_db, monkeypatch):
    """Regression: admin route must invoke 1-arg get_cluster_proxy_defaults_async and scrub URL secrets."""
    db = isolated_db
    ws_id = _make_workspace(db)
    _seed_workspace_silos(db, ws_id)
    ct_docker = _ensure_cred_type(db, "docker_sandboxes")
    enc = get_encryption_service()
    db.add(
        Credential(
            workspace_id=ws_id,
            credential_type_id=ct_docker.id,
            name="Expired Docker",
            encrypted_data=enc.encrypt_dict({"host": "tcp://127.0.0.1:2375"}),
            source_kind="internal_encrypted",
            is_active=True,
            expires_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1),
        )
    )
    db.add(
        CliHost(
            workspace_id=ws_id,
            owner_user_id=101,
            name="Pending Laptop",
            status="pending",
            access_scope=CliHostScope.WORKSPACE_SHARED.value,
            token_hash=f"tok-pending-{ws_id.hex}",
        )
    )
    db.commit()

    seen_ws = []

    async def _fake_probe(workspace_id):
        seen_ws.append(workspace_id)
        return {"available": True, "name": "Cluster Prometheus", "base_url": "http://prom-proxy:9090"}

    app = FastAPI()
    app.include_router(conn_api.router)
    ctx = SimpleNamespace(workspace_id=ws_id, auth_type="anonymous", user=SimpleNamespace(id="101"))
    app.dependency_overrides[conn_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[conn_api.get_db] = lambda: db
    for dep in conn_api._READ_DEPS:
        app.dependency_overrides[dep.dependency] = lambda: None
    monkeypatch.setattr(conn_api, "workspace_permission_granted", lambda _db, _ctx, _perm: True)
    monkeypatch.setattr(conn_api, "resolve_user_pk", lambda _db, _ctx: 101)
    monkeypatch.setattr(conn_api, "get_cluster_proxy_defaults_async", _fake_probe)
    monkeypatch.setattr(conn_api.config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(conn_api.config, "DASHBOARD_TELEMETRY_ENABLED", True)

    resp = TestClient(app).get("/api/v1/connections")
    assert resp.status_code == 200
    assert seen_ws == [ws_id]
    raw_text = resp.text
    assert "mcp_secret" not in raw_text
    assert "pack_secret" not in raw_text
    body = resp.json()
    by_name = {c["display_name"]: c for c in body["connections"]}
    assert by_name["Linear MCP"]["metadata"]["endpoint_url"] == "https://mcp.linear.internal/sse"
    assert by_name["Billing API"]["metadata"]["endpoint_url"] == "https://billing.internal"
    assert by_name["Expired Docker"]["status"] == "expired"
    assert by_name["Pending Laptop"]["status"] == "pending"
    assert any(s["suggestion_id"] == "auto:cluster_prometheus" for s in body["suggestions"])


def test_unified_registry_projects_guided_github_app_and_jira_credentials_without_secrets(isolated_db):
    db = isolated_db
    ws = _make_workspace(db)
    enc = get_encryption_service()
    ct_gh = _ensure_cred_type(db, "github_app")
    ct_jira = _ensure_cred_type(db, "jira_api_token")
    db.add_all([
        Credential(
            name="ddef-studios-github-app",
            credential_type_id=ct_gh.id,
            workspace_id=ws,
            encrypted_data=enc.encrypt_dict({"app_id": "123", "private_key_pem": "-----BEGIN PRIVATE KEY-----SECRET"}),
            environment="production",
            is_active=True,
        ),
        Credential(
            name="DDEF Jira",
            credential_type_id=ct_jira.id,
            workspace_id=ws,
            encrypted_data=enc.encrypt_dict({"api_token": "ATATT3x_super_secret"}),
            environment="production",
            is_active=True,
        ),
    ])
    db.flush()

    res = list_workspace_connections(db, ws, viewer_user_id=1, can_manage=True, edition_override="local")
    raw = res.model_dump_json()
    assert "BEGIN PRIVATE KEY" not in raw and "ATATT3x_super_secret" not in raw
    by_name = {c.display_name: c for c in res.connections}
    assert by_name["ddef-studios-github-app"].domain_category == "git_and_code"
    assert by_name["ddef-studios-github-app"].source_silo == "managed_credentials"
    assert by_name["DDEF Jira"].domain_category == "work_and_ticketing"
    assert by_name["DDEF Jira"].source_silo == "managed_credentials"
