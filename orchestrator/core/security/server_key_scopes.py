"""PRD-299 — what a server key's turn may call, by its key's scopes.

A server key's turn (core.security.surface.server_key_turn) is made for nobody:
never an admin, a super admin, autonomous or the person whose instruction
approves a card. What it may call at all is decided here, in the shape of
core.security.widget_scopes: the tool executor refuses, on the resolved action
(platform_execute's inner action included), anything this module does not
allow, before the policy gate and before any handler runs.

``ACTION_SCOPES`` maps each offered action's name to the one scope that grants
it: ``core.security.server_key_actions.OFFERED``, each with its ``SCOPE_OF``
scope. An action not offered is refused on every server key's turn, whatever
the key holds. This module imports nothing from the app but that list.
"""
from __future__ import annotations

import logging
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, Mapping, Optional

from core.security.server_key_actions import OFFERED, SCOPE_OF

logger = logging.getLogger(__name__)

SERVER_KEY_REFUSAL = "That action isn't available to this key."

ACTION_SCOPES: Mapping[str, str] = MappingProxyType({name: SCOPE_OF[name] for name in sorted(OFFERED)})


def allowed_actions(scopes: Iterable[str]) -> FrozenSet[str]:
    """The action names a server key's turn may call with these key scopes."""
    granted = frozenset(scope for scope in (scopes or ()) if isinstance(scope, str))
    return frozenset(name for name, scope in ACTION_SCOPES.items() if scope in granted)


def server_key_may_call(tool_name: str, scopes: Iterable[str]) -> bool:
    """A server key's turn with these key scopes may call ``tool_name`` (the
    resolved action, for platform_execute)."""
    return isinstance(tool_name, str) and tool_name in allowed_actions(scopes)


def server_key_refusal(tool_name: str, resolve: Callable[[], Any], trace: str) -> Optional[Dict[str, Any]]:
    """The executor's refusal for a server key's turn calling what its key's
    scopes do not grant; None when the call may run or the turn is not a server
    key's. ``resolve`` names the action the call resolves to; it is read only
    on a server key's turn. Fails closed: a name that cannot be resolved is
    refused."""
    from core.security.surface import server_key_scopes, server_key_turn

    if not server_key_turn():
        return None
    effective_name = _resolved(tool_name, resolve)
    if effective_name is not None and server_key_may_call(effective_name, server_key_scopes()):
        return None
    logger.warning(
        "[tool-trace %s] server key turn refused '%s' (resolved '%s'): not granted by the key's scopes",
        trace, tool_name, effective_name,
    )
    return {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL, "tool": tool_name}


def key_turn_refusal() -> str:
    """What a key's turn is told when a call is refused: a widget's (F155) or a server key's."""
    from core.security.surface import widget_turn
    from core.security.widget_scopes import WIDGET_REFUSAL

    return WIDGET_REFUSAL if widget_turn() else SERVER_KEY_REFUSAL


def _resolved(tool_name: str, resolve: Callable[[], Any]) -> Optional[str]:
    """The action ``resolve`` names, or None when it cannot say."""
    try:
        name = resolve()
    except Exception:
        logger.exception("[server-key] could not resolve the action '%s' calls; refused", tool_name)
        return None
    return name if isinstance(name, str) and name else None


__all__ = ["ACTION_SCOPES", "SERVER_KEY_REFUSAL", "allowed_actions", "key_turn_refusal", "server_key_may_call",
           "server_key_refusal"]
