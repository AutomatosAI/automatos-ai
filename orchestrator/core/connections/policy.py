"""IDEA-070 Wave 2 — Unified Agent-to-Connection Policy Facade.

One fail-closed policy surface spanning all 4 agent-usable connection backends:
1. ``composio:<id>`` — Composio + Track D scope tiers (``read_only``, ``write_approved``, ``inheritable``)
2. ``tool_cfg:<id>`` (``partner:*``) — Partner Packs dual-grant (or module-owned packs)
3. ``tool_cfg:<id>`` (``mcp:*``) — MCP-Out dual-grant
4. ``telemetry:<uuid>`` — Telemetry Datasources (``allow_agent_read=True``, strictly read-only)

``list_effective_agent_connections`` runs in **O(1) <= 4 SQL queries** regardless of
workspace connection count.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from core import editions
from core.agent_statuses import INACTIVE_AGENT_STATUSES
from core.composio.agent_apps import agents_using_apps, assignment_state
from core.composio.scope_tiers import (
    ERROR_READ_ONLY_WRITE_BLOCKED,
    SCOPE_TIER_WRITE_APPROVED,
    check_connection_execution_policy,
)
from core.connections.silos import _COMPOSIO_CATEGORY_MAP, _composio_status
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import AgentAppAssignment
from core.models.core import Agent
from core.models.dashboards import TelemetryDatasource
from core.models.tool_assignments import WorkspaceToolConfig
from modules.tools.mcp_out.registry import (
    AGENT_CONFIG_KEY as MCP_AGENT_CONFIG_KEY,
    SERVER_NAME_RE,
    TOOL_ID_PREFIX as MCP_PREFIX,
)
from modules.tools.partner.offer import packs_named
from modules.tools.partner.store import (
    AGENTS_KEY as PARTNER_AGENTS_KEY,
    MODULE_ID_KEY,
    TOOL_ID_PREFIX as PARTNER_PREFIX,
)

GRANT_EXPLICIT = "explicit"
GRANT_ALL_APPS = "all_apps"
GRANT_WORKSPACE_AUTO = "workspace_auto"
GRANT_MODULE = "module"

_EXCLUDED_STATUSES = tuple(sorted(set(INACTIVE_AGENT_STATUSES) | {"deleted"}))


@dataclass(frozen=True)
class PolicyDecision:
    """Result of ``can_agent_use_connection`` (always fail-closed on deny/error)."""

    allowed: bool
    connection_id: str
    source_silo: str
    reason: str
    grant: Optional[str] = None
    error_type: Optional[str] = None
    scope_tier: Optional[str] = None


class AgentConnectionRecord(BaseModel):
    """Role-safe effective connection summary returned by ``GET /api/v1/connections/agent/{agent_id}``."""

    id: str
    name: str
    display_name: str
    domain_category: str
    capabilities: List[str]
    provider_kind: str
    status: str
    source_silo: str
    grant: str
    scope_tier: Optional[str] = None
    alias: Optional[str] = None


class AgentConnectionsResponse(BaseModel):
    """Response payload for ``GET /api/v1/connections/agent/{agent_id}``."""

    workspace_id: str
    agent_id: int
    total: int
    connections: List[AgentConnectionRecord]


def _uuid(value: Any) -> Optional[UUID]:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


def _agent_is_active(status: Optional[str], agent_type: Optional[str]) -> bool:
    if (agent_type or "").strip().lower() == "ephemeral":
        return False
    norm = (status or "").strip().lower()
    return not norm or norm not in _EXCLUDED_STATUSES


def _int_id_set(raw: Any) -> Set[int]:
    if not isinstance(raw, (list, tuple)):
        return set()
    return {int(v) for v in raw if isinstance(v, int) and not isinstance(v, bool)}


def _mcp_names_from_cfg(cfg: Any) -> Set[str]:
    if not isinstance(cfg, Mapping):
        return set()
    raw = cfg.get(MCP_AGENT_CONFIG_KEY)
    if not isinstance(raw, (list, tuple)):
        return set()
    return {
        s for item in raw
        if isinstance(item, str) and SERVER_NAME_RE.fullmatch(s := item.strip().lower())
    }


def _deny(conn_id: str, silo: str, error_type: str, reason: str, *, scope_tier: Optional[str] = None) -> PolicyDecision:
    return PolicyDecision(
        allowed=False,
        connection_id=conn_id,
        source_silo=silo,
        reason=reason,
        error_type=error_type,
        scope_tier=scope_tier,
    )


def _parse_connection_id(connection_id: str) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(connection_id, str) or ":" not in connection_id:
        return None, None
    prefix, rest = connection_id.split(":", 1)
    prefix = prefix.strip().lower()
    rest = rest.strip()
    if prefix not in ("composio", "tool_cfg", "telemetry") or not rest:
        return None, None
    return prefix, rest


def _load_active_workspace_agent(db: Session, ws_uuid: UUID, agent_id: int) -> Optional[Agent]:
    agent = (
        db.query(Agent)
        .filter(Agent.id == agent_id, Agent.workspace_id == ws_uuid)
        .first()
    )
    if agent is None or not _agent_is_active(agent.status, agent.agent_type):
        return None
    return agent


def _composio_grant_for(
    db: Session,
    ws_uuid: UUID,
    agent_id: int,
    app_upper: str,
    connection_id: str,
    scope_tier: Optional[str],
) -> Tuple[Optional[str], bool, Optional[PolicyDecision]]:
    on, off = assignment_state(db, agent_id, workspace_id=ws_uuid)
    if app_upper in off:
        return None, False, _deny(
            connection_id, "composio_connections", "composio_app_switched_off",
            f"App '{app_upper}' is switched off for agent {agent_id}.", scope_tier=scope_tier,
        )
    if app_upper in on:
        return GRANT_EXPLICIT, False, None
    if not on and not off:
        return GRANT_ALL_APPS, True, None
    return None, False, _deny(
        connection_id, "composio_connections", "composio_not_assigned",
        f"App '{app_upper}' is not assigned to agent {agent_id}.", scope_tier=scope_tier,
    )


def _check_composio(
    db: Session,
    ws_uuid: UUID,
    agent_id: int,
    raw_pk: str,
    connection_id: str,
    *,
    action: Optional[str],
    is_write: bool,
    explicit_alias: Optional[str],
    alias_from_llm: bool,
    approval_context: Optional[Mapping[str, Any]],
    agent_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
) -> PolicyDecision:
    silo = "composio_connections"
    try:
        pk = int(raw_pk)
    except ValueError:
        return _deny(connection_id, silo, "invalid_connection_id", "Invalid Composio connection id.")
    if not editions.current().calls_composio:
        return _deny(connection_id, silo, "composio_disabled", "Composio is disabled in this edition.")
    conn = (
        db.query(ComposioConnection)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(ComposioConnection.id == pk, ComposioEntity.workspace_id == ws_uuid)
        .first()
    )
    if conn is None:
        return _deny(connection_id, silo, "connection_not_found", "Connection not found in workspace.")
    if _composio_status(conn.status) != "active":
        return _deny(connection_id, silo, "connection_inactive", f"Connection status is '{conn.status}'.", scope_tier=conn.scope_tier)

    app_upper = (conn.app_name or "").upper().strip()
    grant, inherited, grant_err = _composio_grant_for(db, ws_uuid, agent_id, app_upper, connection_id, conn.scope_tier)
    if grant_err is not None:
        return grant_err

    eff_agent_ctx = dict(agent_context) if isinstance(agent_context, Mapping) else {}
    if inherited:
        eff_agent_ctx["inherited"] = True
    eff_action = action or (f"{app_upper}_WRITE" if is_write else f"{app_upper}_GET")
    refusal = check_connection_execution_policy(
        db,
        ws_uuid,
        {"scope_tier": conn.scope_tier, "alias": conn.alias, "inheritable": bool(conn.inheritable)},
        app_name=app_upper,
        action_name=eff_action,
        explicit_alias=explicit_alias,
        alias_from_llm=alias_from_llm,
        agent_id=agent_id,
        approval_context=approval_context,
        agent_context=eff_agent_ctx or None,
        way_through=way_through,
    )
    if refusal is not None:
        return _deny(connection_id, silo, refusal["error_type"], refusal["error"], scope_tier=conn.scope_tier)
    if is_write and (conn.scope_tier or "").lower() == "read_only":
        return _deny(connection_id, silo, ERROR_READ_ONLY_WRITE_BLOCKED, "Read-only connection cannot execute write actions.", scope_tier=conn.scope_tier)
    return PolicyDecision(
        allowed=True,
        connection_id=connection_id,
        source_silo=silo,
        reason="allowed",
        grant=grant,
        scope_tier=conn.scope_tier,
    )


def _check_tool_config(
    db: Session,
    ws_uuid: UUID,
    agent: Agent,
    raw_pk: str,
    connection_id: str,
) -> PolicyDecision:
    try:
        pk = int(raw_pk)
    except ValueError:
        return _deny(connection_id, "workspace_tool_config", "invalid_connection_id", "Invalid tool config id.")
    row = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.id == pk, WorkspaceToolConfig.workspace_id == ws_uuid)
        .first()
    )
    if row is None:
        return _deny(connection_id, "workspace_tool_config", "connection_not_found", "Connection not found in workspace.")
    tid = row.tool_id or ""
    cfg = row.configuration if isinstance(row.configuration, Mapping) else {}
    if tid.startswith(PARTNER_PREFIX):
        return _check_partner_pack(db, ws_uuid, agent, row, tid, cfg, connection_id)
    if tid.startswith(MCP_PREFIX):
        return _check_mcp_server(agent, row, tid, cfg, connection_id)
    return _deny(connection_id, "workspace_tool_config", "unsupported_connection", f"Unsupported tool_id '{tid}'.")


def _check_partner_pack(
    db: Session,
    ws_uuid: UUID,
    agent: Agent,
    row: WorkspaceToolConfig,
    tid: str,
    cfg: Mapping[str, Any],
    connection_id: str,
) -> PolicyDecision:
    silo = "workspace_tool_config:partner"
    if not row.enabled:
        return _deny(connection_id, silo, "connection_inactive", "Partner pack is disabled.")
    module_id = cfg.get(MODULE_ID_KEY)
    if isinstance(module_id, str) and module_id:
        from modules.tools.partner.offer import module_state_for_pack

        if module_state_for_pack(db, ws_uuid, module_id, agent) is None:
            return _deny(connection_id, silo, "module_inactive_or_unassigned", f"Agent does not have active access to module '{module_id}'.")
        return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_MODULE)
    pack_name = tid[len(PARTNER_PREFIX):]
    if int(agent.id) not in _int_id_set(cfg.get(PARTNER_AGENTS_KEY)):
        return _deny(connection_id, silo, "partner_pack_not_granted", "Install does not allow this agent.")
    if pack_name not in packs_named(agent.configuration):
        return _deny(connection_id, silo, "partner_pack_not_granted", "Agent configuration does not list this pack.")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_EXPLICIT)


def _check_mcp_server(
    agent: Agent,
    row: WorkspaceToolConfig,
    tid: str,
    cfg: Mapping[str, Any],
    connection_id: str,
) -> PolicyDecision:
    silo = "workspace_tool_config:mcp"
    if not row.enabled:
        return _deny(connection_id, silo, "connection_inactive", "MCP server is disabled.")
    endpoint = str(cfg.get("endpoint_url") or "").strip()
    if not endpoint.startswith("https://"):
        return _deny(connection_id, silo, "connection_invalid", "MCP server endpoint must use https://.")
    server_name = tid[len(MCP_PREFIX):].strip().lower()
    if int(agent.id) not in _int_id_set(cfg.get("agents")):
        return _deny(connection_id, silo, "mcp_server_not_granted", "MCP server does not allow this agent.")
    if server_name not in _mcp_names_from_cfg(agent.configuration):
        return _deny(connection_id, silo, "mcp_server_not_granted", "Agent configuration does not list this MCP server.")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_EXPLICIT)


def _check_telemetry(
    db: Session,
    ws_uuid: UUID,
    raw_pk: str,
    connection_id: str,
    *,
    is_write: bool,
) -> PolicyDecision:
    silo = "telemetry_datasources"
    ds_uuid = _uuid(raw_pk)
    if ds_uuid is None:
        return _deny(connection_id, silo, "invalid_connection_id", "Invalid telemetry datasource id.")
    ds = (
        db.query(TelemetryDatasource)
        .filter(TelemetryDatasource.id == ds_uuid, TelemetryDatasource.workspace_id == ws_uuid)
        .first()
    )
    if ds is None:
        return _deny(connection_id, silo, "connection_not_found", "Telemetry datasource not found in workspace.")
    if not ds.is_enabled:
        return _deny(connection_id, silo, "connection_inactive", "Telemetry datasource is disabled.", scope_tier="read_only")
    if not ds.allow_agent_read:
        return _deny(connection_id, silo, "telemetry_agent_read_disabled", "Agent read access is disabled for this datasource.", scope_tier="read_only")
    if is_write:
        return _deny(connection_id, silo, ERROR_READ_ONLY_WRITE_BLOCKED, "Telemetry datasources are strictly read-only.", scope_tier="read_only")
    return PolicyDecision(
        allowed=True,
        connection_id=connection_id,
        source_silo=silo,
        reason="allowed",
        grant=GRANT_WORKSPACE_AUTO,
        scope_tier="read_only",
    )


def can_agent_use_connection(
    db: Session,
    workspace_id: Any,
    agent_id: Any,
    connection_id: str,
    *,
    action: Optional[str] = None,
    is_write: bool = False,
    explicit_alias: Optional[str] = None,
    alias_from_llm: bool = False,
    approval_context: Optional[Mapping[str, Any]] = None,
    agent_context: Optional[Mapping[str, Any]] = None,
    way_through: Optional[object] = None,
) -> PolicyDecision:
    """Fail-closed unified check for whether ``agent_id`` in ``workspace_id`` may use ``connection_id``."""
    ws_uuid = _uuid(workspace_id)
    prefix, raw_pk = _parse_connection_id(connection_id)
    if ws_uuid is None or prefix is None or raw_pk is None:
        return _deny(str(connection_id), prefix or "unknown", "invalid_connection_id", "Invalid workspace or connection id.")
    try:
        aid = int(agent_id)
    except (TypeError, ValueError):
        return _deny(connection_id, prefix, "agent_not_in_workspace", "Invalid agent id.")
    agent = _load_active_workspace_agent(db, ws_uuid, aid)
    if agent is None:
        return _deny(connection_id, prefix, "agent_not_in_workspace", "Agent is missing, inactive, or in another workspace.")
    if prefix == "composio":
        return _check_composio(
            db, ws_uuid, aid, raw_pk, connection_id,
            action=action, is_write=is_write, explicit_alias=explicit_alias,
            alias_from_llm=alias_from_llm, approval_context=approval_context,
            agent_context=agent_context, way_through=way_through,
        )
    if prefix == "tool_cfg":
        return _check_tool_config(db, ws_uuid, agent, raw_pk, connection_id)
    return _check_telemetry(db, ws_uuid, raw_pk, connection_id, is_write=is_write)


def _fetch_agent_and_assignments(
    db: Session, ws_uuid: UUID, agent_id: int
) -> Optional[Tuple[Dict[str, Any], Set[str], Set[str]]]:
    """Query 1 of <= 4: agent metadata + EXTERNAL app assignments in a single LEFT JOIN."""
    stmt = (
        select(
            Agent.id,
            Agent.status,
            Agent.agent_type,
            Agent.configuration,
            AgentAppAssignment.app_name,
            AgentAppAssignment.is_active,
        )
        .select_from(Agent)
        .outerjoin(
            AgentAppAssignment,
            (AgentAppAssignment.agent_id == Agent.id) & (AgentAppAssignment.app_type == "EXTERNAL"),
        )
        .where(Agent.id == agent_id, Agent.workspace_id == ws_uuid)
    )
    rows = db.execute(stmt).all()
    if not rows:
        return None
    first = rows[0]
    if not _agent_is_active(first.status, first.agent_type):
        return None
    on: Set[str] = set()
    off: Set[str] = set()
    for row in rows:
        if not row.app_name:
            continue
        key = str(row.app_name).upper().strip()
        if key:
            (on if row.is_active else off).add(key)
    meta = {"id": int(first.id), "configuration": first.configuration if isinstance(first.configuration, Mapping) else {}}
    return meta, on, off - on


def _collect_composio_records(
    db: Session, ws_uuid: UUID, on: Set[str], off: Set[str]
) -> List[AgentConnectionRecord]:
    """Query 2 of <= 4: all workspace Composio connections."""
    if not editions.current().calls_composio:
        return []
    rows = db.execute(
        select(
            ComposioConnection.id,
            ComposioConnection.app_name,
            ComposioConnection.alias,
            ComposioConnection.scope_tier,
            ComposioConnection.inheritable,
            ComposioConnection.status,
        )
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .where(ComposioEntity.workspace_id == ws_uuid)
        .order_by(ComposioConnection.app_name, ComposioConnection.alias, ComposioConnection.id)
    ).all()
    inherits = not on and not off
    out: List[AgentConnectionRecord] = []
    for row in rows:
        if _composio_status(row.status) != "active":
            continue
        app_upper = (row.app_name or "").upper().strip()
        if app_upper in off:
            continue
        if app_upper in on:
            grant = GRANT_EXPLICIT
        elif inherits and bool(row.inheritable) and (row.scope_tier or "").lower() != SCOPE_TIER_WRITE_APPROVED:
            grant = GRANT_ALL_APPS
        else:
            continue
        cat, caps = _COMPOSIO_CATEGORY_MAP.get(app_upper, ("custom_api", ("actions",)))
        alias = row.alias or "default"
        label = row.app_name if alias == "default" else f"{row.app_name} ({alias})"
        out.append(
            AgentConnectionRecord(
                id=f"composio:{row.id}",
                name=app_upper.lower(),
                display_name=label,
                domain_category=cat,
                capabilities=list(caps),
                provider_kind="composio",
                status="active",
                source_silo="composio_connections",
                grant=grant,
                scope_tier=row.scope_tier,
                alias=alias,
            )
        )
    return out


def _collect_tool_config_records(
    db: Session, ws_uuid: UUID, agent_id: int, agent_cfg: Mapping[str, Any]
) -> List[AgentConnectionRecord]:
    """Query 3 of <= 4: all workspace partner packs and MCP-Out servers."""
    rows = db.execute(
        select(
            WorkspaceToolConfig.id,
            WorkspaceToolConfig.tool_id,
            WorkspaceToolConfig.display_name,
            WorkspaceToolConfig.enabled,
            WorkspaceToolConfig.configuration,
        )
        .where(WorkspaceToolConfig.workspace_id == ws_uuid)
        .order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id)
    ).all()
    agent_packs = set(packs_named(agent_cfg))
    agent_mcps = _mcp_names_from_cfg(agent_cfg)
    out: List[AgentConnectionRecord] = []
    for row in rows:
        if not row.enabled:
            continue
        tid = row.tool_id or ""
        cfg = row.configuration if isinstance(row.configuration, Mapping) else {}
        if tid.startswith(PARTNER_PREFIX) and not cfg.get(MODULE_ID_KEY):
            pack_name = tid[len(PARTNER_PREFIX):]
            if agent_id not in _int_id_set(cfg.get(PARTNER_AGENTS_KEY)) or pack_name not in agent_packs:
                continue
            out.append(
                AgentConnectionRecord(
                    id=f"tool_cfg:{row.id}",
                    name=tid,
                    display_name=row.display_name or tid,
                    domain_category="custom_api",
                    capabilities=["actions"],
                    provider_kind="openapi",
                    status="active",
                    source_silo="workspace_tool_config:partner",
                    grant=GRANT_EXPLICIT,
                )
            )
        elif tid.startswith(MCP_PREFIX):
            server_name = tid[len(MCP_PREFIX):].strip().lower()
            endpoint = str(cfg.get("endpoint_url") or "").strip()
            if not endpoint.startswith("https://"):
                continue
            if agent_id not in _int_id_set(cfg.get("agents")) or server_name not in agent_mcps:
                continue
            out.append(
                AgentConnectionRecord(
                    id=f"tool_cfg:{row.id}",
                    name=tid,
                    display_name=row.display_name or tid,
                    domain_category="custom_api",
                    capabilities=["actions", "data_source"],
                    provider_kind="mcp",
                    status="active",
                    source_silo="workspace_tool_config:mcp",
                    grant=GRANT_EXPLICIT,
                )
            )
    return out


def _collect_telemetry_records(db: Session, ws_uuid: UUID) -> List[AgentConnectionRecord]:
    """Query 4 of <= 4: all enabled, agent-readable workspace telemetry datasources."""
    rows = db.execute(
        select(TelemetryDatasource.id, TelemetryDatasource.name, TelemetryDatasource.engine)
        .where(
            TelemetryDatasource.workspace_id == ws_uuid,
            TelemetryDatasource.is_enabled.is_(True),
            TelemetryDatasource.allow_agent_read.is_(True),
        )
        .order_by(TelemetryDatasource.name)
    ).all()
    return [
        AgentConnectionRecord(
            id=f"telemetry:{row.id}",
            name=f"telemetry_{(row.engine or 'prometheus').lower()}",
            display_name=row.name,
            domain_category="observability",
            capabilities=["data_source"],
            provider_kind="automatos_native",
            status="active",
            source_silo="telemetry_datasources",
            grant=GRANT_WORKSPACE_AUTO,
            scope_tier="read_only",
        )
        for row in rows
    ]


def list_effective_agent_connections(
    db: Session, workspace_id: Any, agent_id: Any
) -> List[AgentConnectionRecord]:
    """Return all connections ``agent_id`` can use in ``workspace_id`` in **O(1) <= 4 SQL queries**."""
    ws_uuid = _uuid(workspace_id)
    try:
        aid = int(agent_id)
    except (TypeError, ValueError):
        return []
    if ws_uuid is None:
        return []
    loaded = _fetch_agent_and_assignments(db, ws_uuid, aid)
    if loaded is None:
        return []
    meta, on, off = loaded
    records: List[AgentConnectionRecord] = []
    records.extend(_collect_composio_records(db, ws_uuid, on, off))
    records.extend(_collect_tool_config_records(db, ws_uuid, aid, meta["configuration"]))
    records.extend(_collect_telemetry_records(db, ws_uuid))
    return records


def _active_workspace_agents(db: Session, ws_uuid: UUID) -> List[Agent]:
    return (
        db.query(Agent)
        .filter(
            Agent.workspace_id == ws_uuid,
            Agent.agent_type != "ephemeral",
            or_(Agent.status.is_(None), func.lower(func.trim(Agent.status)).notin_(_EXCLUDED_STATUSES)),
        )
        .order_by(func.lower(Agent.name), Agent.id)
        .all()
    )


def list_connection_agents(
    db: Session, workspace_id: Any, connection_id: str
) -> List[Dict[str, Any]]:
    """Return active workspace agents that can access ``connection_id`` and via what grant."""
    ws_uuid = _uuid(workspace_id)
    prefix, raw_pk = _parse_connection_id(connection_id)
    if ws_uuid is None or prefix is None or raw_pk is None:
        return []
    if prefix == "composio":
        return _list_composio_connection_agents(db, ws_uuid, raw_pk)
    if prefix == "tool_cfg":
        return _list_tool_config_agents(db, ws_uuid, raw_pk)
    return _list_telemetry_agents(db, ws_uuid, raw_pk)


def _list_composio_connection_agents(db: Session, ws_uuid: UUID, raw_pk: str) -> List[Dict[str, Any]]:
    try:
        pk = int(raw_pk)
    except ValueError:
        return []
    if not editions.current().calls_composio:
        return []
    conn = (
        db.query(ComposioConnection)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(ComposioConnection.id == pk, ComposioEntity.workspace_id == ws_uuid)
        .first()
    )
    if conn is None or _composio_status(conn.status) != "active":
        return []
    app_upper = (conn.app_name or "").upper().strip()
    is_inheritable = bool(conn.inheritable) and (conn.scope_tier or "").lower() != SCOPE_TIER_WRITE_APPROVED
    rows = agents_using_apps(db, ws_uuid, [app_upper], alias=conn.alias, connection_inheritable=is_inheritable).get(app_upper, [])
    return [{"id": r["id"], "name": r["name"], "grant": GRANT_ALL_APPS if r["via"] == "all_apps" else GRANT_EXPLICIT} for r in rows]


def _list_tool_config_agents(db: Session, ws_uuid: UUID, raw_pk: str) -> List[Dict[str, Any]]:
    try:
        pk = int(raw_pk)
    except ValueError:
        return []
    row = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.id == pk, WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.enabled.is_(True))
        .first()
    )
    if row is None:
        return []
    tid = row.tool_id or ""
    cfg = row.configuration if isinstance(row.configuration, Mapping) else {}
    agents = _active_workspace_agents(db, ws_uuid)
    if tid.startswith(PARTNER_PREFIX):
        module_id = cfg.get(MODULE_ID_KEY)
        if isinstance(module_id, str) and module_id:
            from modules.tools.partner.offer import module_state_for_pack

            return [
                {"id": int(a.id), "name": a.name, "grant": GRANT_MODULE}
                for a in agents if module_state_for_pack(db, ws_uuid, module_id, a) is not None
            ]
        pack_name = tid[len(PARTNER_PREFIX):]
        allowed = _int_id_set(cfg.get(PARTNER_AGENTS_KEY))
        return [
            {"id": int(a.id), "name": a.name, "grant": GRANT_EXPLICIT}
            for a in agents if int(a.id) in allowed and pack_name in packs_named(a.configuration)
        ]
    if tid.startswith(MCP_PREFIX):
        if not str(cfg.get("endpoint_url") or "").strip().startswith("https://"):
            return []
        server_name = tid[len(MCP_PREFIX):].strip().lower()
        allowed = _int_id_set(cfg.get("agents"))
        return [
            {"id": int(a.id), "name": a.name, "grant": GRANT_EXPLICIT}
            for a in agents if int(a.id) in allowed and server_name in _mcp_names_from_cfg(a.configuration)
        ]
    return []


def _list_telemetry_agents(db: Session, ws_uuid: UUID, raw_pk: str) -> List[Dict[str, Any]]:
    ds_uuid = _uuid(raw_pk)
    if ds_uuid is None:
        return []
    ds = (
        db.query(TelemetryDatasource)
        .filter(
            TelemetryDatasource.id == ds_uuid,
            TelemetryDatasource.workspace_id == ws_uuid,
            TelemetryDatasource.is_enabled.is_(True),
            TelemetryDatasource.allow_agent_read.is_(True),
        )
        .first()
    )
    if ds is None:
        return []
    return [{"id": int(a.id), "name": a.name, "grant": GRANT_WORKSPACE_AUTO} for a in _active_workspace_agents(db, ws_uuid)]


__all__ = [
    "GRANT_ALL_APPS",
    "GRANT_EXPLICIT",
    "GRANT_MODULE",
    "GRANT_WORKSPACE_AUTO",
    "AgentConnectionRecord",
    "AgentConnectionsResponse",
    "PolicyDecision",
    "can_agent_use_connection",
    "list_connection_agents",
    "list_effective_agent_connections",
]
