"""PRD-311 Wave 2: surface- and RBAC-guarded telemetry datasource listing for ``platform_list_datasources``.

``platform_list_datasources`` is allowed in rooms and on server-key turns (``room_reads.py``), so its
``telemetry_datasources`` block MUST fail closed on restricted surfaces:
- Suppressed (returns ``None``) when ``DASHBOARD_TELEMETRY_ENABLED`` is off, on room turns, widget turns,
  end-user turns, nobody's-authority turns, viewer/unknown roles, or server-key turns without ``dashboards:read``.
- On server-key turns holding ``dashboards:read``, returns enabled workspace datasources (scoped to ``_agent_id``
  when present) and omits ``tenant_values`` to prevent leaking tenant topology to API keys.
- On human turns (``owner``, ``admin``, or ``editor``), filters by per-agent grants when ``_agent_id`` is present
  (Auto sees all enabled; specialist agents see only their granted enabled datasources).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.auth.scopes import DASHBOARDS_READ
from core.models.dashboards import TelemetryDatasource
from core.security.room_turn import asked_by_an_end_user, in_a_room_turn, nobodys_authority
from core.security.surface import key_reads, server_key_turn, widget_turn
from modules.tools.discovery.handlers_module_pages import role_of_user
from services.dashboards.telemetry.agent_datasources import (
    authorized_datasources_for_agent,
    load_workspace_agent,
)

ALLOWED_HUMAN_ROLES = frozenset({"owner", "admin", "editor"})


def _agent_id_of(params: Mapping[str, Any]) -> Optional[int]:
    raw = params.get("_agent_id")
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None


def _enabled_rows(db: Session, workspace_id: UUID, agent_id: Optional[int]) -> List[TelemetryDatasource]:
    if agent_id is not None:
        agent = load_workspace_agent(db, workspace_id, agent_id)
        return authorized_datasources_for_agent(db, workspace_id, agent)
    return (
        db.query(TelemetryDatasource)
        .filter(
            TelemetryDatasource.workspace_id == workspace_id,
            TelemetryDatasource.is_enabled.is_(True),
        )
        .order_by(TelemetryDatasource.name.asc())
        .all()
    )


def _format_row(row: TelemetryDatasource, *, include_tenant_values: bool) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": str(row.id),
        "name": row.name,
        "engine": row.engine,
        "tenant_label": row.tenant_label,
        "allow_agent_read": bool(row.allow_agent_read),
        "auth_mode": row.auth_mode,
    }
    if include_tenant_values:
        item["tenant_values"] = list(row.tenant_values or [])
    return item


def telemetry_datasources_for_turn(
    db: Session,
    workspace_id: UUID,
    params: Mapping[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """Enabled workspace telemetry datasources visible to this turn, or ``None`` when suppressed."""
    if not config.DASHBOARD_TELEMETRY_ENABLED:
        return None
    if in_a_room_turn() or widget_turn() or asked_by_an_end_user():
        return None
    if server_key_turn():
        if not key_reads(DASHBOARDS_READ):
            return None
        rows = _enabled_rows(db, workspace_id, _agent_id_of(params))
        return [_format_row(row, include_tenant_values=False) for row in rows]
    if nobodys_authority():
        return None
    role = role_of_user(
        db, workspace_id, params.get("_driving_user_id"), params.get("_driving_super_admin") is True
    )
    if role not in ALLOWED_HUMAN_ROLES:
        return None
    rows = _enabled_rows(db, workspace_id, _agent_id_of(params))
    return [_format_row(row, include_tenant_values=True) for row in rows]


__all__ = ["ALLOWED_HUMAN_ROLES", "telemetry_datasources_for_turn"]
