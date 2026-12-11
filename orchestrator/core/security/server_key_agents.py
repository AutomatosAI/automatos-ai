"""PRD-299 Wave 2 (US-201): the agents a server key's call may change, under its scope ``agents:write``.

A key's call is made by no agent, so the hierarchy check (``core.security.hierarchy_permissions``) has no
actor to scope by an org chart, and it lends a key nobody's standing: not an admin's, not Auto's. For a
server key's call the answer is the target's own: the agent is in the key's workspace and is not a
protected one. The key's scope already opened the action at the executor's gate.

Protected, never a key's to change or delete:

- a system agent: Auto, Auto CTO and the platform's other seeded agents (``is_system_agent``, or
  ``agent_type`` ``system``);
- an agent only a role sees (``required_role``: the onboarding agents, the CTO);
- a row another owner holds (``owner_type`` other than the workspace's: a module's or the marketplace's
  source row).

A copy of a module's agent in the workspace is the workspace's own: the platform guards only its status
(``services.agent_status``), and that guard holds for a key's change as for anyone's.

Another workspace's agent answers exactly as one that does not exist. A key names the agent it changes
by ``agent_id``: a name is read only after this check, so a call that names its agent by name alone is
refused, saying so.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from sqlalchemy import text

PROTECTED = "protected_agent"
NOT_FOUND = "target_not_found"
NO_ID = "missing_target"
PROTECTED_REFUSAL = ("Auto and the platform's own agents are not a key's to change: a person changes "
                     "them in Studio.")
NOT_FOUND_REFUSAL = "No agent with that id in this workspace."
NAME_IT_BY_ID = ("A key names the agent it changes by agent_id: platform_list_agents gives each agent's "
                 "id.")
SYSTEM_TYPE = "system"
WORKSPACE_OWNER = "workspace"

_AGENT_ROW = text(
    "SELECT is_system_agent, agent_type, required_role, owner_type FROM agents "
    "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)"
)


def is_protected_agent(row: Any) -> bool:
    """Whether ``row`` (an agent, or a row of its columns) is one no key changes (module docstring)."""
    return (
        bool(getattr(row, "is_system_agent", False))
        or getattr(row, "agent_type", None) == SYSTEM_TYPE
        or getattr(row, "required_role", None) is not None
        or (getattr(row, "owner_type", None) or WORKSPACE_OWNER) != WORKSPACE_OWNER
    )


def key_agent_refusal(db: Any, workspace_id: Any, target_id: Any) -> Optional[Tuple[str, str]]:
    """Why a server key's call may not change the agent ``target_id`` names, as (reason, sentence); None
    when it may: an agent of ``workspace_id`` that is not protected."""
    if target_id is None or target_id == "":
        return NO_ID, NAME_IT_BY_ID
    agent_id = _as_int(target_id)
    if agent_id is None or workspace_id is None:
        return NOT_FOUND, NOT_FOUND_REFUSAL
    row = db.execute(_AGENT_ROW, {"id": agent_id, "ws": str(workspace_id)}).first()
    if row is None:
        return NOT_FOUND, NOT_FOUND_REFUSAL
    if is_protected_agent(row):
        return PROTECTED, PROTECTED_REFUSAL
    return None


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = ["NAME_IT_BY_ID", "NOT_FOUND", "NOT_FOUND_REFUSAL", "NO_ID", "PROTECTED", "PROTECTED_REFUSAL",
           "is_protected_agent", "key_agent_refusal"]
