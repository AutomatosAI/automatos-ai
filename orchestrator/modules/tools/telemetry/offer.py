"""PRD-311 Wave 3: offer native read-only telemetry tools on ``tool_router._get_tools_for_agent_core``.

Mirrors ``modules/tools/partner/offer.py`` and ``modules/tools/mcp_out``:
- No-op while ``DASHBOARD_TELEMETRY_ENABLED`` is off.
- Fail-closed on restricted surfaces: widget, server key, room, end-user, nobody's-authority, lean turns.
- Offers ``telemetry_list_metrics`` when the calling agent has >= 1 authorized enabled telemetry datasource.
- Offers ``telemetry_query`` ONLY when >= 1 authorized enabled telemetry datasource has ``allow_agent_read=True`` (D7).
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Dict, List, Optional

from config import config
from core.security.lean_grants import lean_turn
from core.security.room_turn import asked_by_an_end_user, in_a_room_turn, nobodys_authority
from core.security.surface import server_key_turn, widget_turn
from modules.tools.telemetry.actions import (
    TELEMETRY_LIST_METRICS,
    TELEMETRY_QUERY,
    list_metrics_schema,
    query_schema,
)
from services.dashboards.telemetry.agent_datasources import (
    authorized_datasources_for_agent,
    load_workspace_agent,
)

logger = logging.getLogger(__name__)

Schemas = List[Dict[str, Any]]


def telemetry_surface_blocked() -> bool:
    """True when the current turn runs on a surface that must never offer or run native telemetry tools."""
    return (
        not config.DASHBOARD_TELEMETRY_ENABLED
        or widget_turn()
        or server_key_turn()
        or in_a_room_turn()
        or asked_by_an_end_user()
        or nobodys_authority()
        or lean_turn()
    )


def _schema_name(schema: Any) -> Optional[str]:
    fn = schema.get("function") if isinstance(schema, dict) else None
    return fn.get("name") if isinstance(fn, dict) else None


def with_telemetry_tools(
    tools: Schemas,
    db: Any,
    agent_id: Any,
    workspace_id: Any,
) -> Schemas:
    """Append native telemetry tool schemas authorized for ``agent_id`` in ``workspace_id``."""
    if telemetry_surface_blocked() or db is None or agent_id is None or workspace_id is None:
        return tools
    try:
        agent = load_workspace_agent(db, workspace_id, agent_id)
        datasources = authorized_datasources_for_agent(db, workspace_id, agent)
    except Exception:  # noqa: BLE001 — fail-closed if telemetry lookup fails
        logger.warning("[telemetry-tools] failed to load authorized datasources for agent %s", agent_id, exc_info=True)
        return tools
    if not datasources:
        return tools

    taken = {_schema_name(s) for s in tools}
    extra: Schemas = []
    if TELEMETRY_LIST_METRICS not in taken:
        extra.append(list_metrics_schema(datasources))
    if any(bool(ds.allow_agent_read) for ds in datasources) and TELEMETRY_QUERY not in taken:
        extra.append(query_schema(datasources))
    return [*tools, *extra] if extra else tools


def offers_telemetry_tools(core: Callable[..., Schemas]) -> Callable[..., Schemas]:
    """Decorator for ``tool_router._get_tools_for_agent_core``."""

    @functools.wraps(core)
    def wrapped(**kwargs: Any) -> Schemas:
        return with_telemetry_tools(
            core(**kwargs),
            kwargs.get("session_used"),
            kwargs.get("agent_id"),
            kwargs.get("workspace_id"),
        )

    return wrapped


__all__ = ["offers_telemetry_tools", "telemetry_surface_blocked", "with_telemetry_tools"]
