"""IDEA-070 Wave 2 — Unified Agent-to-Connection Policy Facade.

One fail-closed policy surface spanning all 4 agent-usable connection backends:
1. ``composio:<id>`` — Composio + Track D scope tiers, disabled actions, destructive hints
2. ``tool_cfg:<id>`` (``partner:*``) — Partner Packs dual-grant & module-owned packs
3. ``tool_cfg:<id>`` (``mcp:*``) — MCP-Out dual-grant & destructiveHint checks
4. ``telemetry:<uuid>`` — Telemetry Datasources (Auto implicit, specialist explicit grant)

``list_effective_agent_connections`` runs in **O(1) <= 4 SQL queries** for workspaces
without module-owned packs (and caches module state per ``module_id`` otherwise).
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
    DEFAULT_ALIAS,
    ERROR_READ_ONLY_WRITE_BLOCKED,
    ERROR_WRITE_NOT_INHERITABLE,
    SCOPE_TIER_WRITE_APPROVED,
    _has_verified_approval,
    check_connection_execution_policy,
)
from core.composio.workspace_action_switches import (
    ACTION_DISABLED_ERROR_TYPE,
    disabled_actions_for_app,
    is_action_disabled,
)
from core.connections.silos import _COMPOSIO_CATEGORY_MAP, _composio_status
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import AgentAppAssignment, ComposioActionCache
from core.models.core import Agent
from core.models.dashboards import TelemetryDatasource
from core.models.tool_assignments import WorkspaceToolConfig
from modules.tools.mcp_out.policy import classify_mcp_tool
from modules.tools.mcp_out.registry import (
    AGENT_CONFIG_KEY as MCP_AGENT_CONFIG_KEY,
    SERVER_NAME_RE,
    TOOL_ID_PREFIX as MCP_PREFIX,
)
from modules.tools.partner.offer import module_state_for_pack, packs_named, partner_tools_enabled
from modules.tools.partner.pack import PackError, parse_pack
from modules.tools.partner.store import (
    AGENTS_KEY as PARTNER_AGENTS_KEY,
    MODULE_ID_KEY,
    PACK_KEY,
    TOOL_ID_PREFIX as PARTNER_PREFIX,
    tool_id_for as partner_tool_id_for,
)
from services.dashboards.telemetry.agent_datasources import telemetry_datasources_named
from services.orchestrator_auto_agent import is_workspace_auto

GRANT_EXPLICIT = "explicit"
GRANT_ALL_APPS = "all_apps"
GRANT_WORKSPACE_AUTO = "workspace_auto"
GRANT_MODULE = "module"

_EXCLUDED_STATUSES = tuple(sorted(set(INACTIVE_AGENT_STATUSES) | {"deleted"}))
_DESTRUCTIVE_TOKENS = frozenset({"destructive", "destructivehint"})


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
    prefix, rest = prefix.strip().lower(), rest.strip()
    if prefix not in ("composio", "tool_cfg", "telemetry") or not rest:
        return None, None
    return prefix, rest


def _load_active_workspace_agent(db: Session, ws_uuid: UUID, agent_id: int) -> Optional[Agent]:
    agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ws_uuid).first()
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
    inheritable: bool,
) -> Tuple[Optional[str], bool, Optional[PolicyDecision]]:
    silo = "composio_connections"
    on, off = assignment_state(db, agent_id, workspace_id=ws_uuid)
    if app_upper in off:
        return None, False, _deny(
            connection_id, silo, "composio_app_switched_off",
            f"App '{app_upper}' is switched off for agent {agent_id}.", scope_tier=scope_tier,
        )
    if app_upper in on:
        return GRANT_EXPLICIT, False, None
    if not on and not off:
        is_wa = (scope_tier or "").lower() == SCOPE_TIER_WRITE_APPROVED
        if not inheritable or is_wa:
            return None, True, _deny(
                connection_id, silo, ERROR_WRITE_NOT_INHERITABLE,
                f"Connection '{app_upper}' is non-inheritable and cannot be inherited.", scope_tier=scope_tier,
            )
        return GRANT_ALL_APPS, True, None
    return None, False, _deny(
        connection_id, silo, "composio_not_assigned",
        f"App '{app_upper}' is not assigned to agent {agent_id}.", scope_tier=scope_tier,
    )


def _check_composio_action_guards(
    db: Session,
    ws_uuid: UUID,
    conn: ComposioConnection,
    app_upper: str,
    action: str,
    connection_id: str,
    *,
    agent_id: int,
    approval_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
) -> Optional[PolicyDecision]:
    silo = "composio_connections"
    try:
        disabled = disabled_actions_for_app(db, ws_uuid, app_upper)
    except Exception:  # noqa: BLE001 — fail closed on malformed/unreadable disabled_actions
        return _deny(
            connection_id, silo, ACTION_DISABLED_ERROR_TYPE,
            f"Could not verify workspace action switches for '{app_upper}'.", scope_tier=conn.scope_tier,
        )
    if is_action_disabled(disabled, app_upper, action):
        return _deny(
            connection_id, silo, ACTION_DISABLED_ERROR_TYPE,
            f"Action '{action}' for '{app_upper}' is switched off in this workspace.", scope_tier=conn.scope_tier,
        )
    return _check_composio_destructive_tag(
        db, ws_uuid, conn, app_upper, action, connection_id,
        agent_id=agent_id, approval_context=approval_context, way_through=way_through,
    )


def _check_composio_destructive_tag(
    db: Session,
    ws_uuid: UUID,
    conn: ComposioConnection,
    app_upper: str,
    action: str,
    connection_id: str,
    *,
    agent_id: int,
    approval_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
) -> Optional[PolicyDecision]:
    row = (
        db.query(ComposioActionCache.tags)
        .filter(
            func.upper(ComposioActionCache.app_name) == app_upper,
            func.upper(ComposioActionCache.action_name) == action.strip().upper(),
        )
        .first()
    )
    tags = row[0] if row and isinstance(row[0], (list, tuple)) else ()
    if not any(str(t).strip().lower() in _DESTRUCTIVE_TOKENS for t in tags):
        return None
    alias = (conn.alias or DEFAULT_ALIAS).lower()
    if _has_verified_approval(
        db, ws_uuid, approval_context, way_through,
        app_name=app_upper, alias=alias, action_name=action.strip().upper(), agent_id=agent_id,
    ):
        return None
    return _deny(
        connection_id, "composio_connections", "destructive_action_requires_approval",
        f"Destructive action '{action}' requires a verified approval grant.", scope_tier=conn.scope_tier,
    )


def _load_composio_conn(db: Session, ws_uuid: UUID, raw_pk: str, connection_id: str) -> Tuple[Optional[ComposioConnection], Optional[PolicyDecision]]:
    silo = "composio_connections"
    try:
        pk = int(raw_pk)
    except ValueError:
        return None, _deny(connection_id, silo, "invalid_connection_id", "Invalid Composio connection id.")
    if not editions.current().calls_composio:
        return None, _deny(connection_id, silo, "composio_disabled", "Composio is disabled in this edition.")
    conn = (
        db.query(ComposioConnection)
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .filter(ComposioConnection.id == pk, ComposioEntity.workspace_id == ws_uuid)
        .first()
    )
    if conn is None:
        return None, _deny(connection_id, silo, "connection_not_found", "Connection not found in workspace.")
    if _composio_status(conn.status) != "active":
        return None, _deny(connection_id, silo, "connection_inactive", f"Connection status is '{conn.status}'.", scope_tier=conn.scope_tier)
    return conn, None


def _check_composio(
    db: Session, ws_uuid: UUID, agent_id: int, raw_pk: str, connection_id: str,
    *, action: Optional[str], is_write: bool, explicit_alias: Optional[str], alias_from_llm: bool,
    approval_context: Optional[Mapping[str, Any]], agent_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
) -> PolicyDecision:
    silo = "composio_connections"
    conn, load_err = _load_composio_conn(db, ws_uuid, raw_pk, connection_id)
    if load_err is not None or conn is None:
        return load_err or _deny(connection_id, silo, "connection_not_found", "Connection not found.")
    conn_alias = (conn.alias or DEFAULT_ALIAS).strip().lower()
    if explicit_alias is not None and explicit_alias.strip().lower() != conn_alias:
        return _deny(
            connection_id, silo, "connection_alias_mismatch",
            f"Explicit alias '{explicit_alias}' does not match connection alias '{conn_alias}'.",
            scope_tier=conn.scope_tier,
        )
    app_upper = (conn.app_name or "").upper().strip()
    grant, inherited, grant_err = _composio_grant_for(
        db, ws_uuid, agent_id, app_upper, connection_id, conn.scope_tier, bool(conn.inheritable),
    )
    if grant_err is not None:
        return grant_err
    if action:
        guard_err = _check_composio_action_guards(
            db, ws_uuid, conn, app_upper, action, connection_id,
            agent_id=agent_id, approval_context=approval_context, way_through=way_through,
        )
        if guard_err is not None:
            return guard_err
    eff_ctx = {**(dict(agent_context) if isinstance(agent_context, Mapping) else {}), **({"inherited": True} if inherited else {})}
    eff_action = action or (f"{app_upper}_WRITE" if is_write else f"{app_upper}_GET")
    refusal = check_connection_execution_policy(
        db, ws_uuid,
        {"scope_tier": conn.scope_tier, "alias": conn.alias, "inheritable": bool(conn.inheritable)},
        app_name=app_upper, action_name=eff_action, explicit_alias=explicit_alias,
        alias_from_llm=alias_from_llm, agent_id=agent_id, approval_context=approval_context,
        agent_context=eff_ctx or None, way_through=way_through,
    )
    if refusal is not None:
        return _deny(connection_id, silo, refusal["error_type"], refusal["error"], scope_tier=conn.scope_tier)
    if is_write and (conn.scope_tier or "").lower() == "read_only":
        return _deny(connection_id, silo, ERROR_READ_ONLY_WRITE_BLOCKED, "Read-only connection cannot execute write actions.", scope_tier=conn.scope_tier)
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=grant, scope_tier=conn.scope_tier)


def _check_tool_config(
    db: Session, ws_uuid: UUID, agent: Agent, raw_pk: str, connection_id: str,
    *, action: Optional[str], is_write: bool, approval_context: Optional[Mapping[str, Any]],
    way_through: Optional[object],
) -> PolicyDecision:
    try:
        pk = int(raw_pk)
    except ValueError:
        return _deny(connection_id, "workspace_tool_config", "invalid_connection_id", "Invalid tool config id.")
    row = db.query(WorkspaceToolConfig).filter(WorkspaceToolConfig.id == pk, WorkspaceToolConfig.workspace_id == ws_uuid).first()
    if row is None:
        return _deny(connection_id, "workspace_tool_config", "connection_not_found", "Connection not found in workspace.")
    if not isinstance(row.configuration, Mapping):
        return _deny(connection_id, "workspace_tool_config", "connection_invalid", "Malformed tool configuration.")
    tid = row.tool_id or ""
    if tid.startswith(PARTNER_PREFIX):
        return _check_partner_pack(db, ws_uuid, agent, row, tid, row.configuration, connection_id, is_write=is_write)
    if tid.startswith(MCP_PREFIX):
        return _check_mcp_server(
            db, ws_uuid, agent, row, tid, row.configuration, connection_id,
            action=action, approval_context=approval_context, way_through=way_through,
        )
    return _deny(connection_id, "workspace_tool_config", "unsupported_connection", f"Unsupported tool_id '{tid}'.")


def _check_partner_module_grant(
    db: Session, ws_uuid: UUID, agent: Agent, module_id: str, connection_id: str, *, is_write: bool,
) -> PolicyDecision:
    silo = "workspace_tool_config:partner"
    state = module_state_for_pack(db, ws_uuid, module_id, agent)
    if state is None:
        return _deny(connection_id, silo, "module_inactive_or_unassigned", f"Agent does not have active access to module '{module_id}'.")
    if is_write and bool(getattr(state, "read_only", False)):
        return _deny(connection_id, silo, "module_read_only", f"Module '{module_id}' is read-only in this workspace.")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_MODULE)


def _parse_valid_partner_pack(tid: str, cfg: Mapping[str, Any]) -> Tuple[Optional[Any], Optional[str]]:
    """Return ``(pack, None)`` when valid and matching ``tid``, else ``(None, reason)``."""
    try:
        pack = parse_pack(cfg.get(PACK_KEY))
    except PackError:
        return None, "Stored partner pack definition is invalid."
    if partner_tool_id_for(pack.name) != tid:
        return None, "Partner pack name mismatch."
    return pack, None


def _check_partner_pack(
    db: Session, ws_uuid: UUID, agent: Agent, row: WorkspaceToolConfig, tid: str,
    cfg: Mapping[str, Any], connection_id: str, *, is_write: bool,
) -> PolicyDecision:
    silo = "workspace_tool_config:partner"
    if not partner_tools_enabled():
        return _deny(connection_id, silo, "partner_tools_disabled", "Partner tools are disabled.")
    if not row.enabled:
        return _deny(connection_id, silo, "connection_inactive", "Partner pack is disabled.")
    pack, pack_err = _parse_valid_partner_pack(tid, cfg)
    if pack is None:
        return _deny(connection_id, silo, "connection_invalid", pack_err or "Invalid partner pack.")
    if is_write and not editions.current().partner_writes:
        return _deny(connection_id, silo, "partner_writes_disabled", "Partner writes are disabled in this edition.")
    module_id = cfg.get(MODULE_ID_KEY)
    if isinstance(module_id, str) and module_id:
        return _check_partner_module_grant(db, ws_uuid, agent, module_id, connection_id, is_write=is_write)
    if int(agent.id) not in _int_id_set(cfg.get(PARTNER_AGENTS_KEY)) or pack.name not in packs_named(agent.configuration):
        return _deny(connection_id, silo, "partner_pack_not_granted", "Partner pack is not granted to this agent.")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_EXPLICIT)


def _check_mcp_server(
    db: Session, ws_uuid: UUID, agent: Agent, row: WorkspaceToolConfig, tid: str,
    cfg: Mapping[str, Any], connection_id: str,
    *, action: Optional[str], approval_context: Optional[Mapping[str, Any]], way_through: Optional[object],
) -> PolicyDecision:
    silo = "workspace_tool_config:mcp"
    if not row.enabled:
        return _deny(connection_id, silo, "connection_inactive", "MCP server is disabled.")
    if not str(cfg.get("endpoint_url") or "").strip().startswith("https://"):
        return _deny(connection_id, silo, "connection_invalid", "MCP server endpoint must use https://.")
    server_name = tid[len(MCP_PREFIX):].strip().lower()
    if int(agent.id) not in _int_id_set(cfg.get("agents")):
        return _deny(connection_id, silo, "mcp_server_not_granted", "MCP server does not allow this agent.")
    if server_name not in _mcp_names_from_cfg(agent.configuration):
        return _deny(connection_id, silo, "mcp_server_not_granted", "Agent configuration does not list this MCP server.")
    if action:
        cached = (row.cached_metadata or {}).get("tools") if isinstance(row.cached_metadata, Mapping) else ()
        target_meta = next((t for t in (cached or ()) if isinstance(t, Mapping) and str(t.get("name") or "") == action), None)
        if target_meta is not None:
            perm, _ = classify_mcp_tool(target_meta, trust_read_only_hints=bool(cfg.get("trust_read_only_hints", False)))
            if perm == "destructive" and not _has_verified_approval(
                db, ws_uuid, approval_context, way_through, app_name=server_name, action_name=action, agent_id=int(agent.id),
            ):
                return _deny(connection_id, silo, "destructive_action_requires_approval", f"Destructive MCP tool '{action}' requires approval.")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=GRANT_EXPLICIT)


def _check_telemetry(
    db: Session, ws_uuid: UUID, agent: Agent, raw_pk: str, connection_id: str, *, is_write: bool,
) -> PolicyDecision:
    silo = "telemetry_datasources"
    ds_uuid = _uuid(raw_pk)
    if ds_uuid is None:
        return _deny(connection_id, silo, "invalid_connection_id", "Invalid telemetry datasource id.")
    ds = db.query(TelemetryDatasource).filter(TelemetryDatasource.id == ds_uuid, TelemetryDatasource.workspace_id == ws_uuid).first()
    if ds is None:
        return _deny(connection_id, silo, "connection_not_found", "Telemetry datasource not found in workspace.")
    if not ds.is_enabled:
        return _deny(connection_id, silo, "connection_inactive", "Telemetry datasource is disabled.", scope_tier="read_only")
    if not ds.allow_agent_read:
        return _deny(connection_id, silo, "telemetry_agent_read_disabled", "Agent read access is disabled for this datasource.", scope_tier="read_only")
    if is_workspace_auto(agent):
        grant = GRANT_WORKSPACE_AUTO
    elif str(ds.id) in telemetry_datasources_named(agent.configuration):
        grant = GRANT_EXPLICIT
    else:
        return _deny(connection_id, silo, "telemetry_not_granted", "Telemetry datasource is not granted to this agent.", scope_tier="read_only")
    if is_write:
        return _deny(connection_id, silo, ERROR_READ_ONLY_WRITE_BLOCKED, "Telemetry datasources are strictly read-only.", scope_tier="read_only")
    return PolicyDecision(allowed=True, connection_id=connection_id, source_silo=silo, reason="allowed", grant=grant, scope_tier="read_only")


def can_agent_use_connection(
    db: Session, workspace_id: Any, agent_id: Any, connection_id: str,
    *, action: Optional[str] = None, is_write: bool = False, explicit_alias: Optional[str] = None,
    alias_from_llm: bool = False, approval_context: Optional[Mapping[str, Any]] = None,
    agent_context: Optional[Mapping[str, Any]] = None, way_through: Optional[object] = None,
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
            db, ws_uuid, aid, raw_pk, connection_id, action=action, is_write=is_write,
            explicit_alias=explicit_alias, alias_from_llm=alias_from_llm,
            approval_context=approval_context, agent_context=agent_context, way_through=way_through,
        )
    if prefix == "tool_cfg":
        return _check_tool_config(
            db, ws_uuid, agent, raw_pk, connection_id,
            action=action, is_write=is_write, approval_context=approval_context, way_through=way_through,
        )
    return _check_telemetry(db, ws_uuid, agent, raw_pk, connection_id, is_write=is_write)


def _fetch_agent_and_assignments(db: Session, ws_uuid: UUID, agent_id: int) -> Optional[Tuple[Agent, Set[str], Set[str]]]:
    """Query 1 of <= 4: workspace ``Agent`` + EXTERNAL ``AgentAppAssignment`` rows via LEFT JOIN."""
    stmt = (
        select(Agent, AgentAppAssignment.app_name, AgentAppAssignment.is_active)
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
    agent = rows[0][0]
    if not _agent_is_active(agent.status, agent.agent_type):
        return None
    on: Set[str] = set()
    off: Set[str] = set()
    for _, app_name, is_active in rows:
        key = str(app_name or "").upper().strip()
        if key:
            (on if is_active else off).add(key)
    return agent, on, off - on


def _composio_row_record(row: Any, on: Set[str], off: Set[str], inherits: bool) -> Optional[AgentConnectionRecord]:
    if _composio_status(row.status) != "active":
        return None
    app_upper = (row.app_name or "").upper().strip()
    if app_upper in off:
        return None
    if app_upper in on:
        grant = GRANT_EXPLICIT
    elif inherits and bool(row.inheritable) and (row.scope_tier or "").lower() != SCOPE_TIER_WRITE_APPROVED:
        grant = GRANT_ALL_APPS
    else:
        return None
    cat, caps = _COMPOSIO_CATEGORY_MAP.get(app_upper, ("custom_api", ("actions",)))
    alias = row.alias or DEFAULT_ALIAS
    label = row.app_name if alias == DEFAULT_ALIAS else f"{row.app_name} ({alias})"
    return AgentConnectionRecord(
        id=f"composio:{row.id}", name=app_upper.lower(), display_name=label, domain_category=cat,
        capabilities=list(caps), provider_kind="composio", status="active",
        source_silo="composio_connections", grant=grant, scope_tier=row.scope_tier, alias=alias,
    )


def _collect_composio_records(db: Session, ws_uuid: UUID, on: Set[str], off: Set[str]) -> List[AgentConnectionRecord]:
    """Query 2 of <= 4: all workspace Composio connections."""
    if not editions.current().calls_composio:
        return []
    rows = db.execute(
        select(
            ComposioConnection.id, ComposioConnection.app_name, ComposioConnection.alias,
            ComposioConnection.scope_tier, ComposioConnection.inheritable, ComposioConnection.status,
        )
        .join(ComposioEntity, ComposioEntity.id == ComposioConnection.entity_id)
        .where(ComposioEntity.workspace_id == ws_uuid)
        .order_by(ComposioConnection.app_name, ComposioConnection.alias, ComposioConnection.id)
    ).all()
    inherits = not on and not off
    return [rec for row in rows if (rec := _composio_row_record(row, on, off, inherits)) is not None]


def _partner_row_record(
    db: Session, ws_uuid: UUID, agent: Agent, row: Any, cfg: Mapping[str, Any],
    agent_packs: Set[str], module_states: Dict[str, Any],
) -> Optional[AgentConnectionRecord]:
    if not partner_tools_enabled():
        return None
    tid = row.tool_id or ""
    pack, _ = _parse_valid_partner_pack(tid, cfg)
    if pack is None:
        return None
    module_id = cfg.get(MODULE_ID_KEY)
    if isinstance(module_id, str) and module_id:
        if module_id not in module_states:
            module_states[module_id] = module_state_for_pack(db, ws_uuid, module_id, agent)
        if module_states[module_id] is None:
            return None
        grant = GRANT_MODULE
    elif int(agent.id) in _int_id_set(cfg.get(PARTNER_AGENTS_KEY)) and pack.name in agent_packs:
        grant = GRANT_EXPLICIT
    else:
        return None
    return AgentConnectionRecord(
        id=f"tool_cfg:{row.id}", name=tid, display_name=row.display_name or tid,
        domain_category="custom_api", capabilities=["actions"], provider_kind="openapi",
        status="active", source_silo="workspace_tool_config:partner", grant=grant,
    )


def _mcp_row_record(row: Any, cfg: Mapping[str, Any], agent_id: int, agent_mcps: Set[str]) -> Optional[AgentConnectionRecord]:
    tid = row.tool_id or ""
    server_name = tid[len(MCP_PREFIX):].strip().lower()
    if not str(cfg.get("endpoint_url") or "").strip().startswith("https://"):
        return None
    if agent_id not in _int_id_set(cfg.get("agents")) or server_name not in agent_mcps:
        return None
    return AgentConnectionRecord(
        id=f"tool_cfg:{row.id}", name=tid, display_name=row.display_name or tid,
        domain_category="custom_api", capabilities=["actions", "data_source"], provider_kind="mcp",
        status="active", source_silo="workspace_tool_config:mcp", grant=GRANT_EXPLICIT,
    )


def _collect_tool_config_records(db: Session, ws_uuid: UUID, agent: Agent) -> List[AgentConnectionRecord]:
    """Query 3 of <= 4: all workspace partner packs (including module-owned) and MCP-Out servers."""
    rows = db.execute(
        select(
            WorkspaceToolConfig.id, WorkspaceToolConfig.tool_id,
            WorkspaceToolConfig.display_name, WorkspaceToolConfig.enabled, WorkspaceToolConfig.configuration,
        )
        .where(WorkspaceToolConfig.workspace_id == ws_uuid)
        .order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id)
    ).all()
    agent_cfg = agent.configuration if isinstance(agent.configuration, Mapping) else {}
    agent_packs, agent_mcps = set(packs_named(agent_cfg)), _mcp_names_from_cfg(agent_cfg)
    module_states: Dict[str, Any] = {}
    out: List[AgentConnectionRecord] = []
    for row in rows:
        if not row.enabled or not isinstance(row.configuration, Mapping):
            continue
        tid = row.tool_id or ""
        rec = (
            _partner_row_record(db, ws_uuid, agent, row, row.configuration, agent_packs, module_states)
            if tid.startswith(PARTNER_PREFIX)
            else _mcp_row_record(row, row.configuration, int(agent.id), agent_mcps)
            if tid.startswith(MCP_PREFIX)
            else None
        )
        if rec is not None:
            out.append(rec)
    return out


def _collect_telemetry_records(db: Session, ws_uuid: UUID, agent: Agent) -> List[AgentConnectionRecord]:
    """Query 4 of <= 4: enabled, agent-readable telemetry datasources authorized for ``agent``."""
    auto = is_workspace_auto(agent)
    stmt = (
        select(TelemetryDatasource.id, TelemetryDatasource.name, TelemetryDatasource.engine)
        .where(
            TelemetryDatasource.workspace_id == ws_uuid,
            TelemetryDatasource.is_enabled.is_(True),
            TelemetryDatasource.allow_agent_read.is_(True),
        )
        .order_by(TelemetryDatasource.name)
    )
    if not auto:
        named = telemetry_datasources_named(agent.configuration)
        if not named:
            return []
        stmt = stmt.where(TelemetryDatasource.id.in_([UUID(ds_id) for ds_id in named]))
    grant = GRANT_WORKSPACE_AUTO if auto else GRANT_EXPLICIT
    return [
        AgentConnectionRecord(
            id=f"telemetry:{row.id}", name=f"telemetry_{(row.engine or 'prometheus').lower()}",
            display_name=row.name, domain_category="observability", capabilities=["data_source"],
            provider_kind="automatos_native", status="active",
            source_silo="telemetry_datasources", grant=grant, scope_tier="read_only",
        )
        for row in db.execute(stmt).all()
    ]


def list_effective_agent_connections(db: Session, workspace_id: Any, agent_id: Any) -> List[AgentConnectionRecord]:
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
    agent, on, off = loaded
    return [
        *_collect_composio_records(db, ws_uuid, on, off),
        *_collect_tool_config_records(db, ws_uuid, agent),
        *_collect_telemetry_records(db, ws_uuid, agent),
    ]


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


def list_connection_agents(db: Session, workspace_id: Any, connection_id: str) -> List[Dict[str, Any]]:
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
    conn, load_err = _load_composio_conn(db, ws_uuid, raw_pk, f"composio:{raw_pk}")
    if load_err is not None or conn is None:
        return []
    app_upper = (conn.app_name or "").upper().strip()
    is_inh = bool(conn.inheritable) and (conn.scope_tier or "").lower() != SCOPE_TIER_WRITE_APPROVED
    rows = agents_using_apps(db, ws_uuid, [app_upper], alias=conn.alias, connection_inheritable=is_inh).get(app_upper, [])
    return [{"id": r["id"], "name": r["name"], "grant": GRANT_ALL_APPS if r["via"] == "all_apps" else GRANT_EXPLICIT} for r in rows]


def _list_partner_agents(db: Session, ws_uuid: UUID, tid: str, cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    if not partner_tools_enabled():
        return []
    pack, _ = _parse_valid_partner_pack(tid, cfg)
    if pack is None:
        return []
    agents = _active_workspace_agents(db, ws_uuid)
    module_id = cfg.get(MODULE_ID_KEY)
    if isinstance(module_id, str) and module_id:
        return [{"id": int(a.id), "name": a.name, "grant": GRANT_MODULE} for a in agents if module_state_for_pack(db, ws_uuid, module_id, a) is not None]
    allowed = _int_id_set(cfg.get(PARTNER_AGENTS_KEY))
    return [{"id": int(a.id), "name": a.name, "grant": GRANT_EXPLICIT} for a in agents if int(a.id) in allowed and pack.name in packs_named(a.configuration)]


def _list_tool_config_agents(db: Session, ws_uuid: UUID, raw_pk: str) -> List[Dict[str, Any]]:
    try:
        pk = int(raw_pk)
    except ValueError:
        return []
    row = db.query(WorkspaceToolConfig).filter(WorkspaceToolConfig.id == pk, WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.enabled.is_(True)).first()
    if row is None or not isinstance(row.configuration, Mapping):
        return []
    tid = row.tool_id or ""
    if tid.startswith(PARTNER_PREFIX):
        return _list_partner_agents(db, ws_uuid, tid, row.configuration)
    if tid.startswith(MCP_PREFIX) and str(row.configuration.get("endpoint_url") or "").strip().startswith("https://"):
        server_name = tid[len(MCP_PREFIX):].strip().lower()
        allowed = _int_id_set(row.configuration.get("agents"))
        return [{"id": int(a.id), "name": a.name, "grant": GRANT_EXPLICIT} for a in _active_workspace_agents(db, ws_uuid) if int(a.id) in allowed and server_name in _mcp_names_from_cfg(a.configuration)]
    return []


def _list_telemetry_agents(db: Session, ws_uuid: UUID, raw_pk: str) -> List[Dict[str, Any]]:
    ds_uuid = _uuid(raw_pk)
    if ds_uuid is None:
        return []
    ds = db.query(TelemetryDatasource).filter(TelemetryDatasource.id == ds_uuid, TelemetryDatasource.workspace_id == ws_uuid, TelemetryDatasource.is_enabled.is_(True), TelemetryDatasource.allow_agent_read.is_(True)).first()
    if ds is None:
        return []
    ds_id_str = str(ds.id)
    return [
        {"id": int(a.id), "name": a.name, "grant": GRANT_WORKSPACE_AUTO if is_workspace_auto(a) else GRANT_EXPLICIT}
        for a in _active_workspace_agents(db, ws_uuid)
        if is_workspace_auto(a) or ds_id_str in telemetry_datasources_named(a.configuration)
    ]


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
