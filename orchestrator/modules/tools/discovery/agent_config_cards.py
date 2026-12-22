"""PRD-299 wave 4 (agents): what the confirmation card of a persona delete and of a key's plugin set names.

``modules.tools.execution.subject_targets.resolve_targets`` gives each card's ``(found, missing)`` here last:

- ``platform_delete_persona``, on every turn: the persona by its stored name, and how many of the workspace's
  agents use it and go back to no persona (``persona_key_writes.delete_card``). A call that names no persona
  of the workspace's own asks nobody;
- ``platform_set_agent_plugins``, on a server key's turn (the only turn it waits on): each plugin added and
  taken away by name and slug, and the skills it switches on (``agent_config_key_writes.plugins_card``). The
  agent is named by ``subject_targets`` itself.

Every other action's card comes back as it came. A card that cannot be named is not raised: the call is
answered in ``COULD_NOT_NAME`` and nothing is asked.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]
Namer = Callable[[Any, Any, Mapping[str, Any], List[Any], List[Any]], Targets]

DELETE_PERSONA = "platform_delete_persona"
SET_PLUGINS = "platform_set_agent_plugins"
COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."


def _delete_persona(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                    missing: List[Any]) -> Targets:
    from modules.tools.discovery.persona_key_writes import delete_card

    return delete_card(db, workspace_id, params, found, missing)


def _set_plugins(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Targets:
    from core.security.surface import server_key_turn
    from modules.tools.discovery.agent_config_key_writes import plugins_card

    if not server_key_turn():
        return found, missing
    return plugins_card(db, workspace_id, params, found, missing)


NAMERS: Dict[str, Namer] = {DELETE_PERSONA: _delete_persona, SET_PLUGINS: _set_plugins}


def named_on_the_card(db: Any, workspace_id: Any, params: Any, action: Optional[str], found: List[Any],
                      missing: List[Any]) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call, with what this module names added (see the
    module); for every other action, as they came."""
    namer = NAMERS.get(action or "")
    if namer is None or not isinstance(params, Mapping):
        return found, missing
    try:
        return namer(db, workspace_id, params, list(found), list(missing))
    except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
        logger.exception("[agent-config-cards] could not name what %s acts on; nothing asked", action)
        from modules.tools.execution.subject_targets import Target

        return found, [*missing, Target("", None, "item", why=COULD_NOT_NAME)]


__all__ = ["COULD_NOT_NAME", "NAMERS", "named_on_the_card"]
