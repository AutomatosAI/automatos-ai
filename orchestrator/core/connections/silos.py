"""PRD-322 Wave 1 (US-103) — Read-only per-silo projection helpers (zero DB writes, zero secrets)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from channels.capabilities import DEFAULT_CHANNEL_CAPABILITIES, DEFAULT_CHANNEL_DOMAIN, get_channel_capability
from core.credentials.connection_specs import spec_by_type_name, types_in_group
from core.models.channels import ChannelConnection
from core.models.cli_hosts import CliHost
from core.models.cloud_sync import CloudSyncConfig
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.credentials import Credential, CredentialType
from core.models.dashboards import TelemetryDatasource
from core.models.database_knowledge import DatabaseKnowledgeSource
from core.models.sandbox_sessions import SandboxSession
from core.models.tool_assignments import WorkspaceToolConfig
from modules.codegraph.project_checks import public_source_url
from services.cli_host_service import _visible_hosts

_COMPOSIO_CATEGORY_MAP: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "GMAIL": ("email_and_messaging", ("actions", "data_source", "triggers")),
    "OUTLOOK": ("email_and_messaging", ("actions", "data_source", "triggers")),
    "SLACK": ("email_and_messaging", ("actions", "triggers")),
    "GITHUB": ("git_and_code", ("actions", "data_source", "triggers")),
    "GITLAB": ("git_and_code", ("actions", "data_source", "triggers")),
    "GOOGLEDRIVE": ("docs_and_knowledge", ("actions", "data_source")),
    "DROPBOX": ("docs_and_knowledge", ("actions", "data_source")),
    "ONEDRIVE": ("docs_and_knowledge", ("actions", "data_source")),
    "NOTION": ("docs_and_knowledge", ("actions", "data_source")),
    "CONFLUENCE": ("docs_and_knowledge", ("actions", "data_source")),
    "JIRA": ("work_and_ticketing", ("actions", "triggers")),
    "LINEAR": ("work_and_ticketing", ("actions", "triggers")),
    "SHOPIFY": ("commerce_and_finance", ("actions", "data_source", "triggers")),
    "STRIPE": ("commerce_and_finance", ("actions", "triggers")),
}


_REMOTE_URL_PREFIXES = ("http://", "https://", "ssh://", "git@")


def _safe_url(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    return public_source_url(raw.strip())


def _safe_remote_repo_url(src_type: str, raw: Optional[str]) -> Optional[str]:
    if src_type == "local" or not raw or not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped.lower().startswith(_REMOTE_URL_PREFIXES):
        return None
    return public_source_url(stripped)


def _is_expired(expires_at: Optional[datetime]) -> bool:
    if expires_at is None:
        return False
    ts = expires_at if expires_at.tzinfo is not None else expires_at.replace(tzinfo=timezone.utc)
    return ts <= datetime.now(timezone.utc)


def _record(
    *,
    rec_id: str,
    name: str,
    display_name: str,
    domain_category: str,
    capabilities: List[str],
    provider_kind: str,
    status: str,
    source_silo: str,
    can_manage: bool,
    scope_tier: Optional[str] = None,
    alias: Optional[str] = None,
    admin_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": rec_id,
        "name": name,
        "display_name": display_name,
        "domain_category": domain_category,
        "capabilities": capabilities,
        "provider_kind": provider_kind,
        "status": status,
        "source_silo": source_silo,
        "scope_tier": scope_tier,
        "alias": alias,
        "can_manage": can_manage,
        "metadata": admin_metadata if can_manage else None,
    }


def _composio_status(raw: Optional[str]) -> str:
    val = (raw or "").lower()
    if val in ("active", "connected"):
        return "active"
    if val == "pending":
        return "pending"
    if val == "expired":
        return "expired"
    return "disconnected"


def _build_composio_record(conn: ComposioConnection, *, can_manage: bool) -> Tuple[Dict[str, Any], str]:
    app_upper = (conn.app_name or "").upper()
    cat, caps = _COMPOSIO_CATEGORY_MAP.get(app_upper, ("custom_api", ("actions",)))
    st = _composio_status(conn.status)
    alias = conn.alias or "default"
    label = conn.app_name if alias == "default" else f"{conn.app_name} ({alias})"
    rec = _record(
        rec_id=f"composio:{conn.id}",
        name=app_upper.lower(),
        display_name=label,
        domain_category=cat,
        capabilities=list(caps),
        provider_kind="composio",
        status=st,
        source_silo="composio_connections",
        can_manage=can_manage,
        scope_tier=conn.scope_tier,
        alias=alias,
        admin_metadata={
            "is_default": bool(conn.is_default),
            "inheritable": bool(conn.inheritable),
        },
    )
    return rec, st


def _build_cloud_sync_record(
    conn: ComposioConnection, sync_cfg: CloudSyncConfig, conn_status: str, *, can_manage: bool
) -> Dict[str, Any]:
    app_upper = (conn.app_name or "").upper()
    sync_st = "active" if (sync_cfg.sync_enabled and conn_status == "active") else "disconnected"
    return _record(
        rec_id=f"cloud_sync:{sync_cfg.id}",
        name=f"{app_upper.lower()}_sync",
        display_name=f"{conn.app_name} Sync",
        domain_category="docs_and_knowledge",
        capabilities=["data_source"],
        provider_kind="composio",
        status=sync_st,
        source_silo="cloud_sync_config",
        can_manage=can_manage,
        scope_tier=conn.scope_tier,
        admin_metadata={
            "root_folder_path": sync_cfg.root_folder_path,
            "sync_frequency_minutes": sync_cfg.sync_frequency_minutes,
        },
    )


def project_composio_and_cloud_sync(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    """Project Composio connections + strictly entity-scoped CloudSyncConfig rows."""
    rows = (
        db.query(ComposioConnection, CloudSyncConfig)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .outerjoin(CloudSyncConfig, CloudSyncConfig.connection_id == ComposioConnection.id)
        .filter(ComposioEntity.workspace_id == workspace_id)
        .order_by(ComposioConnection.app_name, ComposioConnection.alias, ComposioConnection.id)
        .all()
    )
    items: List[Dict[str, Any]] = []
    for conn, sync_cfg in rows:
        rec, st = _build_composio_record(conn, can_manage=can_manage)
        items.append(rec)
        if sync_cfg is not None:
            items.append(_build_cloud_sync_record(conn, sync_cfg, st, can_manage=can_manage))
    return items


def project_tool_configs(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    """Project partner:* OpenAPI packs and mcp:* MCP-Out servers from workspace_tool_config."""
    rows = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == workspace_id)
        .order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id)
        .all()
    )
    items: List[Dict[str, Any]] = []
    for row in rows:
        tid = row.tool_id or ""
        cfg = row.configuration if isinstance(row.configuration, dict) else {}
        is_mcp = tid.startswith("mcp:") or bool(cfg.get("mcp_url"))
        is_partner = tid.startswith("partner:")
        if not (is_mcp or is_partner):
            continue
        provider_kind = "mcp" if is_mcp else "openapi"
        silo = "workspace_tool_config:mcp" if is_mcp else "workspace_tool_config:partner"
        caps = ["actions", "data_source"] if is_mcp else ["actions"]
        st = "active" if row.enabled else "disconnected"
        if row.enabled and cfg.get("requires_credential") and row.credential_id is None:
            st = "degraded"
        pack_cfg = cfg.get("pack") if isinstance(cfg.get("pack"), dict) else {}
        raw_url = (
            cfg.get("endpoint_url")
            or cfg.get("mcp_url")
            or cfg.get("base_url")
            or pack_cfg.get("base_url")
        )
        items.append(
            _record(
                rec_id=f"tool_cfg:{row.id}",
                name=tid,
                display_name=row.display_name or tid,
                domain_category="custom_api",
                capabilities=caps,
                provider_kind=provider_kind,
                status=st,
                source_silo=silo,
                can_manage=can_manage,
                admin_metadata={
                    "tool_id": tid,
                    "credential_id": row.credential_id,
                    "endpoint_url": _safe_url(raw_url),
                },
            )
        )
    return items


def project_telemetry_datasources(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> Tuple[List[Dict[str, Any]], bool]:
    """Project Prometheus/Loki datasources; also report whether a cluster_proxy row exists."""
    rows = (
        db.query(TelemetryDatasource)
        .filter(TelemetryDatasource.workspace_id == workspace_id)
        .order_by(TelemetryDatasource.name)
        .all()
    )
    has_cluster_proxy = False
    items: List[Dict[str, Any]] = []
    for ds in rows:
        if ds.auth_mode == "cluster_proxy":
            has_cluster_proxy = True
        engine = (ds.engine or "prometheus").lower()
        items.append(
            _record(
                rec_id=f"telemetry:{ds.id}",
                name=f"telemetry_{engine}",
                display_name=ds.name,
                domain_category="observability",
                capabilities=["data_source"],
                provider_kind="automatos_native",
                status="active" if ds.is_enabled else "disconnected",
                source_silo="telemetry_datasources",
                can_manage=can_manage,
                scope_tier="read_only",
                admin_metadata={
                    "engine": ds.engine,
                    "base_url": _safe_url(ds.base_url),
                    "auth_mode": ds.auth_mode,
                    "credential_id": ds.credential_id,
                    "allow_agent_read": bool(ds.allow_agent_read),
                },
            )
        )
    return items, has_cluster_proxy


def _project_sandbox_sessions(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    sbx_rows = (
        db.query(SandboxSession)
        .filter(
            SandboxSession.workspace_id == workspace_id,
            SandboxSession.status.in_(("active", "provisioning")),
        )
        .order_by(SandboxSession.created_at.desc())
        .all()
    )
    return [
        _record(
            rec_id=f"sandbox:{sbx.id}",
            name=f"sandbox:{sbx.driver}",
            display_name=f"Sandbox ({sbx.driver})",
            domain_category="cloud_and_sandboxes",
            capabilities=["sandbox"],
            provider_kind="automatos_native",
            status="active" if sbx.status == "active" else "pending",
            source_silo="sandbox_sessions",
            can_manage=can_manage,
            scope_tier="write_approved" if sbx.allow_write else "read_only",
            admin_metadata={
                "driver": sbx.driver,
                "repo": _safe_url(sbx.repo) if sbx.repo and "://" in sbx.repo else sbx.repo,
                "credential_id": sbx.credential_id,
            },
        )
        for sbx in sbx_rows
    ]


def _project_cli_hosts(
    db: Session,
    workspace_id: UUID,
    *,
    viewer_user_id: Optional[int],
    can_manage: bool,
) -> List[Dict[str, Any]]:
    host_rows = (
        db.query(CliHost)
        .filter(CliHost.workspace_id == workspace_id)
        .order_by(CliHost.created_at.desc())
        .all()
    )
    visible = _visible_hosts(host_rows, viewer_user_id=viewer_user_id, is_admin=can_manage)
    items: List[Dict[str, Any]] = []
    for host in visible:
        host_st = (host.status or "").lower()
        if host_st == "pending":
            norm_st = "pending"
        elif host_st == "paired":
            norm_st = "active" if host.is_online() else "disconnected"
        else:
            norm_st = "disconnected"
        items.append(
            _record(
                rec_id=f"cli_host:{host.id}",
                name=f"cli_host:{host.name}",
                display_name=host.name,
                domain_category="cloud_and_sandboxes",
                capabilities=["sandbox"],
                provider_kind="automatos_native",
                status=norm_st,
                source_silo="cli_hosts",
                can_manage=can_manage,
                admin_metadata={"access_scope": getattr(host, "access_scope", None), "status": host.status},
            )
        )
    return items


def project_sandboxes_and_cli_hosts(
    db: Session,
    workspace_id: UUID,
    *,
    viewer_user_id: Optional[int],
    can_manage: bool,
) -> List[Dict[str, Any]]:
    """Project active coding sandboxes and visibility-filtered paired CLI hosts (zero secret leakage)."""
    return _project_sandbox_sessions(db, workspace_id, can_manage=can_manage) + _project_cli_hosts(
        db, workspace_id, viewer_user_id=viewer_user_id, can_manage=can_manage
    )


def _credential_silo(caps: List[str]) -> str:
    if "deploy_target" in caps:
        return "deploy_target_credentials"
    if "sandbox" in caps:
        return "byo_sandbox_credentials"
    return "managed_credentials"


def project_managed_credentials(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    """Project guided native, BYO sandbox, and deploy-target credentials (never exposing encrypted_data)."""
    specs = spec_by_type_name()
    guided_types = {name for name, spec in specs.items() if spec.setup_manifest is not None}
    target_types = types_in_group("sandboxes") | types_in_group("deploy_targets") | guided_types
    if not target_types:
        return []
    rows = (
        db.query(Credential, CredentialType)
        .join(CredentialType, CredentialType.id == Credential.credential_type_id)
        .filter(Credential.workspace_id == workspace_id, CredentialType.name.in_(target_types))
        .order_by(Credential.name, Credential.id)
        .all()
    )
    items: List[Dict[str, Any]] = []
    for cred, ctype in rows:
        spec = specs.get(ctype.name)
        caps = list(spec.capabilities) if spec else ["sandbox"]
        cat = spec.domain_category if spec else "cloud_and_sandboxes"
        silo = _credential_silo(caps)
        st = "active" if cred.is_active else "disconnected"
        if cred.is_active and (_is_expired(cred.expires_at) or cred.test_status == "expired"):
            st = "expired"
        elif cred.is_active and cred.test_status == "failed":
            st = "degraded"
        items.append(
            _record(
                rec_id=f"credential:{cred.id}",
                name=ctype.name,
                display_name=cred.name,
                domain_category=cat,
                capabilities=caps,
                provider_kind="automatos_native",
                status=st,
                source_silo=silo,
                can_manage=can_manage,
                admin_metadata={
                    "credential_id": cred.id,
                    "credential_type": ctype.name,
                    "source_kind": cred.source_kind,
                    "test_status": cred.test_status,
                },
            )
        )
    return items


def _project_database_sources(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    db_rows = (
        db.query(DatabaseKnowledgeSource)
        .filter(DatabaseKnowledgeSource.workspace_id == workspace_id)
        .order_by(DatabaseKnowledgeSource.name)
        .all()
    )
    return [
        _record(
            rec_id=f"database:{src.id}",
            name=src.dialect or "sql",
            display_name=src.name,
            domain_category="databases",
            capabilities=["data_source"],
            provider_kind="automatos_native",
            status="active" if getattr(src, "is_active", True) else "disconnected",
            source_silo="database_knowledge_sources",
            can_manage=can_manage,
            admin_metadata={"dialect": src.dialect, "credential_id": src.credential_id},
        )
        for src in db_rows
    ]


def _project_channels(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    ch_rows = (
        db.query(ChannelConnection)
        .filter(ChannelConnection.workspace_id == workspace_id)
        .order_by(ChannelConnection.platform, ChannelConnection.id)
        .all()
    )
    items: List[Dict[str, Any]] = []
    for ch in ch_rows:
        raw_st = (ch.status or "").lower()
        st = "active" if raw_st == "active" else ("degraded" if raw_st == "error" else "disconnected")
        if st == "active" and ch.last_test_ok is False:
            st = "degraded"
        plat = (ch.platform or "").lower()
        cap = get_channel_capability(plat)
        domain = cap.domain_category if cap else DEFAULT_CHANNEL_DOMAIN
        caps = list(cap.capabilities) if cap else list(DEFAULT_CHANNEL_CAPABILITIES)
        items.append(
            _record(
                rec_id=f"channel:{ch.id}",
                name=plat,
                display_name=(cap.label if cap else plat.capitalize()) or "Channel",
                domain_category=domain,
                capabilities=caps,
                provider_kind="automatos_native",
                status=st,
                source_silo="channel_connections",
                can_manage=can_manage,
                admin_metadata={"platform": ch.platform, "mode": ch.mode},
            )
        )
    return items


def project_databases_codegraph_and_channels(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    """Project SQL databases, CodeGraph repositories (sanitized URLs), and Chat Channels."""
    return (
        _project_database_sources(db, workspace_id, can_manage=can_manage)
        + _project_codegraph(db, workspace_id, can_manage=can_manage)
        + _project_channels(db, workspace_id, can_manage=can_manage)
    )


def _project_codegraph(
    db: Session, workspace_id: UUID, *, can_manage: bool
) -> List[Dict[str, Any]]:
    """Read raw-SQL codegraph_projects safely (zero writes, sanitized public_source_url)."""
    exists = db.execute(text("SELECT to_regclass('public.codegraph_projects')")).scalar()
    if exists is None:
        return []
    rows = db.execute(
        text(
            "SELECT id, name, source_type, source_url, status "
            "FROM codegraph_projects WHERE workspace_id = :ws_id ORDER BY name, id"
        ),
        {"ws_id": str(workspace_id)},
    ).mappings().all()
    items: List[Dict[str, Any]] = []
    for row in rows:
        src_type = (row.get("source_type") or "").lower()
        safe_url = _safe_remote_repo_url(src_type, row.get("source_url"))
        raw_st = (row.get("status") or "").lower()
        st = "active" if raw_st in ("ready", "indexed", "active", "completed") else (
            "pending" if raw_st in ("indexing", "pending") else "degraded"
        )
        items.append(
            _record(
                rec_id=f"codegraph:{row['id']}",
                name="codegraph",
                display_name=str(row.get("name") or row["id"]),
                domain_category="git_and_code",
                capabilities=["data_source"],
                provider_kind="automatos_native",
                status=st,
                source_silo="codegraph_projects",
                can_manage=can_manage,
                admin_metadata={"source_type": src_type, "source_url": safe_url},
            )
        )
    return items
