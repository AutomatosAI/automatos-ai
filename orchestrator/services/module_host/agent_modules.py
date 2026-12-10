"""PRD-297 §5.1 (US-101): which modules an agent works with.

One fact about an agent and a module: the agent **works with** the module, or it does not.

* **Without being told:** the module's own agents (workspace copies whose ``cloned_from_id`` points at a source row
  the module owns, ``module_paused.module_of``) and the workspace's Auto (``orchestrator_auto_agent.is_workspace_auto``).
* **Chosen by a person:** any agent whose ``configuration.modules`` lists the module's id, set on the agent's page
  by someone with ``agents:update``. At most ``config.AGENT_MAX_MODULES`` (10 by default) per agent, and only a
  module that is on in the workspace (``states.ON``) may be chosen when the agent is saved.

While a module is off in the workspace, nothing of it is offered to anyone (the record tools' ``require_on``, and
future waves' tool/pack checks); leaving an off module in a previously saved list does not block unrelated edits
to the agent, and removing it is always allowed.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Tuple

from sqlalchemy.orm import Session

from config import config
from core.models.core import Agent
from services.module_host.ids import is_module_id
from services.module_host.module_paused import module_of
from services.module_host.packages import package_of
from services.module_host.states import ON, state_of
from services.orchestrator_auto_agent import is_workspace_auto

CONFIG_KEY = "modules"


def max_modules_per_agent() -> int:
    """The most modules one agent may be set to work with (``config.AGENT_MAX_MODULES``)."""
    return max(int(getattr(config, "AGENT_MAX_MODULES", 10)), 0)


def modules_named(configuration: Any) -> Tuple[str, ...]:
    """The valid module ids ``configuration.modules`` lists, deduplicated in order; empty for anything else."""
    raw = configuration.get(CONFIG_KEY) if isinstance(configuration, Mapping) else None
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(mid for mid in raw if isinstance(mid, str) and is_module_id(mid)))


def without_workspace_modules(configuration: Any) -> Any:
    """Return ``configuration`` without workspace-specific ``modules`` grants (for cross-workspace cloning)."""
    if not isinstance(configuration, Mapping) or CONFIG_KEY not in configuration:
        return configuration
    return {key: value for key, value in configuration.items() if key != CONFIG_KEY}


def module_list_errors(configuration: Any, *, previous: Any = None) -> List[str]:
    """Shape errors (empty when valid) for ``configuration.modules``; absent or null means no modules."""
    raw = configuration.get(CONFIG_KEY) if isinstance(configuration, Mapping) else None
    if raw is None:
        return []
    limit = max_modules_per_agent()
    if not isinstance(raw, (list, tuple)):
        return [f"configuration.{CONFIG_KEY} must be a list of at most {limit} module ids"]
    if any(not isinstance(mid, str) or not is_module_id(mid) for mid in raw):
        return [f"configuration.{CONFIG_KEY} must contain valid module ids (<namespace>.<slug>)"]
    if len(raw) > limit:
        existing = frozenset(modules_named(previous))
        if not existing or not set(raw).issubset(existing):
            return [f"configuration.{CONFIG_KEY} may name at most {limit} modules"]
    return []


def workspace_module_errors(
    db: Session,
    workspace_id: Any,
    configuration: Any,
    *,
    previous: Any = None,
) -> List[str]:
    """Errors (empty when valid) for any newly chosen module id that is not currently on in ``workspace_id``.

    Only modules added relative to ``previous`` are checked so that switching a module off later never traps
    unrelated agent edits or prevents removing that module from the agent.
    """
    if not isinstance(configuration, Mapping) or CONFIG_KEY not in configuration:
        return []
    existing = frozenset(modules_named(previous))
    added = [mid for mid in modules_named(configuration) if mid not in existing]
    if not added:
        return []
    errors: List[str] = []
    for module_id in added:
        package = package_of(db, module_id)
        state = state_of(db, workspace_id, package) if package is not None else None
        if state is None or state.state != ON:
            errors.append(
                f"Module {module_id} is not on in this workspace, so it cannot be chosen for this agent."
            )
    return errors


def agent_works_with(db: Session, agent: Any, module_id: str) -> bool:
    """Whether ``agent`` (a row of the module's workspace, or None) works with ``module_id``."""
    if agent is None or not is_module_id(module_id):
        return False
    if is_workspace_auto(agent):
        return True
    if module_of(db, agent, Agent) == module_id:
        return True
    return module_id in modules_named(getattr(agent, "configuration", None))


__all__ = [
    "CONFIG_KEY",
    "agent_works_with",
    "max_modules_per_agent",
    "module_list_errors",
    "modules_named",
    "without_workspace_modules",
    "workspace_module_errors",
]
