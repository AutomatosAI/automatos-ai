"""PRD-311 D1: per-agent workspace telemetry datasource grants (mirrors PRD-297 ``agent_modules.py``).

One least-privilege rule for an agent and a telemetry datasource:
* **Workspace Auto** (``is_workspace_auto``): authorized for all enabled telemetry datasources in its workspace.
* **Specialist agents** (e.g. an SRE agent): zero implicit access; authorized ONLY for datasource UUIDs
  explicitly listed in ``agent.configuration["telemetry_datasources"]``, granted by a workspace manager
  (``workspace:manage``) on the agent's Tools tab.

Disabling or deleting a datasource later leaves any saved UUID fail-closed at offer/execution time without
trapping unrelated agent edits or preventing removal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.models.core import Agent
from core.models.dashboards import TelemetryDatasource
from services.dashboards.makers import MAKER_AGENT, maker_of
from services.module_host.module_pages import PageCaller
from services.orchestrator_auto_agent import is_workspace_auto

CONFIG_KEY = "telemetry_datasources"
AGENT_DATASOURCE_DENIED = (
    "This agent is not authorized to access telemetry datasource '{name}'. "
    "Grant it under the agent's Tools tab first."
)
AGENT_DATASOURCE_DENIED_GENERIC = (
    "This agent is not authorized to access that telemetry datasource. "
    "Grant it under the agent's Tools tab first."
)


@dataclass(frozen=True)
class AgentPageCaller(PageCaller):
    """A human-driven ``PageCaller`` acting through a specific workspace agent (PRD-311 D1)."""

    agent_id: int


def _canonical_uuid(value: Any) -> Optional[str]:
    if isinstance(value, UUID):
        return str(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return str(UUID(text))
    except ValueError:
        return None


def max_telemetry_datasources_per_agent() -> int:
    """Maximum telemetry datasources one agent may hold in ``configuration.telemetry_datasources``."""
    return max(int(getattr(config, "AGENT_MAX_TELEMETRY_DATASOURCES", 10)), 0)


def telemetry_datasources_named(configuration: Any) -> Tuple[str, ...]:
    """Valid canonical datasource UUID strings in ``configuration.telemetry_datasources``, deduplicated in order."""
    raw = configuration.get(CONFIG_KEY) if isinstance(configuration, Mapping) else None
    if not isinstance(raw, (list, tuple)):
        return ()
    out: List[str] = []
    seen: set[str] = set()
    for item in raw:
        canon = _canonical_uuid(item)
        if canon is not None and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return tuple(out)


def without_workspace_telemetry_datasources(configuration: Any) -> Any:
    """Return ``configuration`` without workspace-specific ``telemetry_datasources`` grants (for cloning/export)."""
    if not isinstance(configuration, Mapping) or CONFIG_KEY not in configuration:
        return configuration
    return {key: value for key, value in configuration.items() if key != CONFIG_KEY}


def added_telemetry_datasources(configuration: Any, *, previous: Any = None) -> Tuple[str, ...]:
    """Datasource UUIDs added in ``configuration`` relative to ``previous``."""
    if not isinstance(configuration, Mapping) or CONFIG_KEY not in configuration:
        return ()
    existing = frozenset(telemetry_datasources_named(previous))
    return tuple(ds_id for ds_id in telemetry_datasources_named(configuration) if ds_id not in existing)


def canonicalize_telemetry_datasources_configuration(configuration: Any) -> Any:
    """Return a copy of ``configuration`` with ``telemetry_datasources`` canonicalized & deduplicated (when a list)."""
    if not isinstance(configuration, Mapping) or CONFIG_KEY not in configuration:
        return configuration
    raw = configuration.get(CONFIG_KEY)
    if raw is None or not isinstance(raw, (list, tuple)):
        return dict(configuration)
    return {**configuration, CONFIG_KEY: list(telemetry_datasources_named(configuration))}


def telemetry_datasource_list_errors(configuration: Any, *, previous: Any = None) -> List[str]:
    """Shape errors (empty when valid) for ``configuration.telemetry_datasources``; absent or null means none."""
    raw = configuration.get(CONFIG_KEY) if isinstance(configuration, Mapping) else None
    if raw is None:
        return []
    limit = max_telemetry_datasources_per_agent()
    if not isinstance(raw, (list, tuple)):
        return [f"configuration.{CONFIG_KEY} must be a list of at most {limit} datasource UUIDs"]
    if any(_canonical_uuid(item) is None for item in raw):
        return [f"configuration.{CONFIG_KEY} must contain valid telemetry datasource UUIDs"]
    deduped = telemetry_datasources_named(configuration)
    if len(raw) > limit:
        existing = frozenset(telemetry_datasources_named(previous))
        if not (existing and len(raw) == len(deduped) and set(deduped).issubset(existing)):
            return [f"configuration.{CONFIG_KEY} may name at most {limit} telemetry datasources"]
    return []


def workspace_telemetry_datasource_errors(
    db: Session,
    workspace_id: Any,
    configuration: Any,
    *,
    previous: Any = None,
) -> List[str]:
    """Errors for any newly added datasource UUID that is not currently an enabled datasource in ``workspace_id``.

    Only newly added entries relative to ``previous`` are checked so disabling or deleting a datasource later
    never traps unrelated edits to the agent or prevents removing it.
    """
    added = added_telemetry_datasources(configuration, previous=previous)
    if not added:
        return []
    uuids = [UUID(ds_id) for ds_id in added]
    rows = (
        db.query(TelemetryDatasource.id)
        .filter(
            TelemetryDatasource.workspace_id == workspace_id,
            TelemetryDatasource.id.in_(uuids),
            TelemetryDatasource.is_enabled.is_(True),
        )
        .all()
    )
    enabled_ids = {str(row.id) for row in rows}
    errors: List[str] = []
    for ds_id in added:
        if ds_id not in enabled_ids:
            errors.append(
                f"Telemetry datasource {ds_id} is not enabled in this workspace, so it cannot be chosen for this agent."
            )
    return errors


def load_workspace_agent(db: Session, workspace_id: Any, agent_id: Optional[int]) -> Optional[Agent]:
    """Load an ``Agent`` belonging strictly to ``workspace_id``, or None."""
    if not isinstance(agent_id, int) or isinstance(agent_id, bool) or agent_id <= 0:
        return None
    return (
        db.query(Agent)
        .filter(Agent.workspace_id == workspace_id, Agent.id == agent_id)
        .first()
    )


def agent_can_use_telemetry_datasource(
    db: Session,
    agent: Any,
    datasource_id: Any,
    *,
    explicit_only: bool = False,
) -> bool:
    """True iff ``agent`` is authorized to access ``datasource_id``.

    When ``explicit_only=True`` (unattended runs, PRD-311 D4.1), even Auto requires an explicit grant
    in ``agent.configuration["telemetry_datasources"]`` rather than implicit workspace access.
    """
    if agent is None:
        return False
    canon = _canonical_uuid(datasource_id)
    if canon is None:
        return False
    if not explicit_only and is_workspace_auto(agent):
        return True
    return canon in telemetry_datasources_named(getattr(agent, "configuration", None))


def authorized_datasources_for_agent(
    db: Session,
    workspace_id: Any,
    agent: Any,
    *,
    explicit_only: bool = False,
) -> List[TelemetryDatasource]:
    """All enabled workspace ``TelemetryDatasource`` rows that ``agent`` is authorized to use, ordered by name."""
    if agent is None:
        return []
    agent_ws = getattr(agent, "workspace_id", None)
    if agent_ws is None or workspace_id is None or str(agent_ws) != str(workspace_id):
        return []
    query = db.query(TelemetryDatasource).filter(
        TelemetryDatasource.workspace_id == workspace_id,
        TelemetryDatasource.is_enabled.is_(True),
    )
    if explicit_only or not is_workspace_auto(agent):
        granted = telemetry_datasources_named(getattr(agent, "configuration", None))
        if not granted:
            return []
        query = query.filter(TelemetryDatasource.id.in_([UUID(ds_id) for ds_id in granted]))
    return query.order_by(TelemetryDatasource.name.asc()).all()


def calling_agent_id_of(caller: Optional[PageCaller]) -> Optional[int]:
    """Server-verified workspace agent id behind ``caller`` (interactive chat OR unattended agent maker), or None."""
    if caller is None:
        return None
    if isinstance(caller, AgentPageCaller):
        return caller.agent_id
    maker = maker_of(caller)
    if maker is not None and maker.kind == MAKER_AGENT:
        try:
            parsed = int(maker.id)
            return parsed if parsed > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def datasource_allows_agent_read(db: Session, workspace_id: Any, datasource_id: Any) -> bool:
    """True iff ``datasource_id`` is an enabled datasource in ``workspace_id`` with ``allow_agent_read=True``."""
    canon = _canonical_uuid(datasource_id)
    if canon is None or workspace_id is None:
        return False
    row = (
        db.query(TelemetryDatasource.allow_agent_read)
        .filter(
            TelemetryDatasource.workspace_id == workspace_id,
            TelemetryDatasource.id == UUID(canon),
            TelemetryDatasource.is_enabled.is_(True),
        )
        .first()
    )
    return bool(row[0]) if row is not None and isinstance(row[0], bool) else False


def agent_id_can_use_datasource(
    db: Session,
    workspace_id: Any,
    agent_id: Optional[int],
    datasource_id: Any,
) -> bool:
    """When ``agent_id`` is None (direct human API/CLI call), returns True; otherwise enforces agent grant."""
    if agent_id is None:
        return True
    agent = load_workspace_agent(db, workspace_id, agent_id)
    return agent_can_use_telemetry_datasource(db, agent, datasource_id)


__all__ = [
    "AGENT_DATASOURCE_DENIED",
    "AGENT_DATASOURCE_DENIED_GENERIC",
    "CONFIG_KEY",
    "AgentPageCaller",
    "added_telemetry_datasources",
    "agent_can_use_telemetry_datasource",
    "agent_id_can_use_datasource",
    "authorized_datasources_for_agent",
    "calling_agent_id_of",
    "canonicalize_telemetry_datasources_configuration",
    "datasource_allows_agent_read",
    "load_workspace_agent",
    "max_telemetry_datasources_per_agent",
    "telemetry_datasource_list_errors",
    "telemetry_datasources_named",
    "without_workspace_telemetry_datasources",
    "workspace_telemetry_datasource_errors",
]
