"""PRD-299 Wave 4 (socials): what the Socials campaign and post tools share.

* ``closed``: the refusal when Socials is off for the workspace (D1, either switch), as every Socials tool
  answers it (``handlers_socials``): nothing is read or written then.
* ``refused``: a tool's failed answer.
* ``actor``: who a Socials write is recorded as: on a server key's turn the key (``sdk:<key id>``), never a
  name from the call; on an agent's turn ``agent:<id>`` as the server minted it, or ``agent``.
* ``on_a_keys_turn``: whether the turn is a server key's.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

AGENT_ACTOR = "agent"  # handlers_socials.AGENT_ACTOR
UNNAMED_KEY = "sdk"  # a key's turn whose key could not be read (agent_made_by.KEY_PREFIX without its id)


def refused(message: str, **extra: Any) -> Dict[str, Any]:
    """A tool's failed answer: its sentence, and what else the refusal carries."""
    return {"success": False, "error": message, **extra}


def closed(db: Any, workspace_id: Any) -> Optional[Dict[str, Any]]:
    """The refusal when Socials is off for the workspace, or None when it is on."""
    from core.models.workspaces import Workspace
    from modules.socials.settings import socials_off_reason

    reason = socials_off_reason(db.get(Workspace, workspace_id))
    return None if reason is None else refused(reason, socials_off=True)


def on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def actor(params: Mapping[str, Any]) -> str:
    """Who a write is recorded as (see the module)."""
    from core.security.surface import server_key_principal

    if on_a_keys_turn():
        return server_key_principal() or UNNAMED_KEY
    agent_id = params.get("_agent_id")
    return f"{AGENT_ACTOR}:{agent_id}" if agent_id else AGENT_ACTOR


__all__ = ["AGENT_ACTOR", "UNNAMED_KEY", "actor", "closed", "on_a_keys_turn", "refused"]
