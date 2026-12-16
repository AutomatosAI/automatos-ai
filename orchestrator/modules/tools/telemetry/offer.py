"""PRD-311 Wave 3: offer native read-only telemetry tools on ``tool_router._get_tools_for_agent_core``.

Mirrors ``modules/tools/partner/offer.py`` and ``modules/tools/mcp_out``:
- No-op while ``DASHBOARD_TELEMETRY_ENABLED`` is off.
- Fail-closed on restricted surfaces: widget, server key, room, end-user, product turn, nobody's-authority, lean turns.
- Fail-closed caller allowlist (mirrors ``runner.py:_authorize_caller_sync``):
  1. Interactive human turns -> ``owner``/``admin``/``editor`` (or ``super_admin``) only; workspace ``viewer`` and
     non-members see zero telemetry tool schemas and zero datasource names/IDs.
  2. Verified unattended agent runs (``dashboard_standing.unattended_run`` over ``the_runs_context()`` merged with
     server-bound ``telemetry_offer_context``) -> explicit per-agent grants only (never Auto's implicit wildcard).
  3. Everything else (webhooks, external channels, unattributed fallbacks) -> suppressed fail-closed.
- Offers ``telemetry_list_metrics`` when the calling agent has >= 1 authorized enabled telemetry datasource.
- Offers ``telemetry_query`` ONLY when >= 1 authorized enabled telemetry datasource has ``allow_agent_read=True`` (D7).
"""
from __future__ import annotations

import functools
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

from config import config
from core.database.session_health import rollback_if_aborted
from core.security.driving_user import SUPER_ADMIN
from core.security.driving_user import driving_user_id as extract_driving_user_id
from core.security.end_user_turn import on_a_products_turn
from core.security.lean_grants import lean_turn
from core.security.room_turn import asked_by_an_end_user, in_a_room_turn, nobodys_authority
from core.security.surface import server_key_turn, widget_turn
from modules.tools.discovery.dashboard_standing import unattended_run
from modules.tools.execution.held_context import the_runs_context
from modules.tools.telemetry.actions import (
    TELEMETRY_LIST_METRICS,
    TELEMETRY_QUERY,
    list_metrics_schema,
    query_schema,
)

logger = logging.getLogger(__name__)

Schemas = List[Dict[str, Any]]
ALLOWED_OFFER_ROLES = frozenset({"owner", "admin", "editor"})
_HUMAN_INDICATOR_KEYS = ("driving_user_id", "user_id", "conversation_id", "turn_id", "system_role")
_offer_caller_ctx: ContextVar[Optional[Mapping[str, Any]]] = ContextVar("telemetry_offer_caller_ctx", default=None)


@contextmanager
def telemetry_offer_context(caller_context: Optional[Mapping[str, Any]]) -> Iterator[None]:
    """Bind server-built caller context (e.g. board_task/mission/confirming user) during offer-time tool loading."""
    token = _offer_caller_ctx.set(caller_context if isinstance(caller_context, Mapping) else None)
    try:
        yield
    finally:
        _offer_caller_ctx.reset(token)


def telemetry_surface_blocked() -> bool:
    """True when the current turn runs on a surface that must never offer or run native telemetry tools."""
    return (
        not config.DASHBOARD_TELEMETRY_ENABLED
        or widget_turn()
        or server_key_turn()
        or in_a_room_turn()
        or asked_by_an_end_user()
        or on_a_products_turn()
        or nobodys_authority()
        or lean_turn()
    )


def _schema_name(schema: Any) -> Optional[str]:
    fn = schema.get("function") if isinstance(schema, dict) else None
    return fn.get("name") if isinstance(fn, dict) else None


def _has_human_indicators(ctx: Mapping[str, Any]) -> bool:
    actor = str(ctx.get("actor_type") or "").strip().lower()
    if actor in ("user", "human", "user_direct"):
        return True
    return any(ctx.get(key) not in (None, "") for key in _HUMAN_INDICATOR_KEYS)


def _offer_explicit_only(
    db: Any,
    workspace_id: Any,
    driving_user_id: Optional[int],
    is_super_admin: bool,
) -> Optional[bool]:
    """Return ``False`` (interactive human allowed), ``True`` (verified unattended explicit-only), or ``None`` (suppress)."""
    from modules.tools.discovery.handlers_module_pages import role_of_user

    if driving_user_id is not None or is_super_admin:
        role = role_of_user(db, workspace_id, driving_user_id, is_super_admin is True)
        return False if role in ALLOWED_OFFER_ROLES else None
    held = _offer_caller_ctx.get()
    if isinstance(held, Mapping) and _has_human_indicators(held):
        uid = extract_driving_user_id(held)
        super_admin = held.get("system_role") == SUPER_ADMIN
        role = role_of_user(db, workspace_id, uid, super_admin)
        return False if role in ALLOWED_OFFER_ROLES else None
    effective_ctx: Dict[str, Any] = {**(the_runs_context() or {}), **(held or {})}
    return True if unattended_run(effective_ctx) is not None else None


def with_telemetry_tools(
    tools: Schemas,
    db: Any,
    agent_id: Any,
    workspace_id: Any,
    *,
    driving_user_id: Optional[int] = None,
    is_super_admin: bool = False,
) -> Schemas:
    """Append native telemetry tool schemas authorized for ``agent_id`` in ``workspace_id``."""
    if telemetry_surface_blocked() or db is None or agent_id is None or workspace_id is None:
        return tools
    try:
        explicit_only = _offer_explicit_only(db, workspace_id, driving_user_id, is_super_admin)
        if explicit_only is None:
            return tools
        from services.dashboards.telemetry.agent_datasources import (
            authorized_datasources_for_agent,
            load_workspace_agent,
        )

        agent = load_workspace_agent(db, workspace_id, agent_id)
        datasources = authorized_datasources_for_agent(db, workspace_id, agent, explicit_only=explicit_only)
    except Exception:  # noqa: BLE001 — fail-closed if telemetry lookup fails; keep session healthy
        logger.warning("[telemetry-tools] failed to load authorized datasources for agent %s", agent_id, exc_info=True)
        rollback_if_aborted(db, "telemetry tools")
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
            driving_user_id=kwargs.get("driving_user_id"),
            is_super_admin=bool(kwargs.get("is_super_admin", False)),
        )

    return wrapped


__all__ = [
    "ALLOWED_OFFER_ROLES",
    "offers_telemetry_tools",
    "telemetry_offer_context",
    "telemetry_surface_blocked",
    "with_telemetry_tools",
]
