"""PRD-299 US-301 (governance): what a server key's turn reads through ``platform_validate_agent`` and
``platform_check_budget``.

A key holding ``governance:read`` reads the workspace's blueprints and checks one of its agents against
one. The check's answer is governance's own: whether the agent passes, what it fails and what it is warned
of. It also names the agent, and an agent's name is the agents category's: on a server key's turn it is
given only where the key also holds ``agents:read``, as the agent ranking gives it
(``modules.tools.discovery.analytics_key_reads``). The key named the agent by its id, and reads the check
by that id.

``platform_check_budget`` gives a key one Mission of its workspace's spend, and where that spend stands against
the budget the owner set, never the budget itself. The ceilings (``budget_config``) are the owner's setting,
which ``missions:read`` withholds too, and so is anything that gives them back: ``remaining_cost`` and
``remaining_tokens`` (spend plus what remains is the ceiling), and the alert's own words, which quote both
figures and the share used. On a server key's turn the answer is the Mission's id, its ``state``
(``BUDGET_STATES``: within, near or over its budget; a Mission with no budget set reads as within, so the
answer does not say whether a ceiling exists) and its ``alert``, one fixed sentence per state
(``BUDGET_ALERTS``) or None. Its spend in the documented shape (``SPENT``, ``SPENT_KEYS``) is the Missions
category's: it is given only to a key that also holds ``missions:read``. A ``run_id`` that is not a Mission's id
answers as one not found; any other failure is one fixed sentence (``BUDGET_UNREAD``), never the handler's
error text.

Any other turn reads each answer exactly as before.
"""
from __future__ import annotations

import functools
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional
from uuid import UUID

Handler = Callable[..., Awaitable[Dict[str, Any]]]

AGENT_NAME = "agent_name"  # the agents category's, in the check's answer
RUN_ID = "run_id"
RUN_ID_REQUIRED = "run_id is required"  # the handler's own words
MISSION_NOT_FOUND = "Mission not found"
BUDGET_UNREAD = "This Mission's budget could not be read just now."
# ``blueprint_validator.check_mission_budget``'s status, as a key reads it.
BUDGET_STATES: Mapping[str, str] = MappingProxyType({"ok": "within", "warning": "near", "exceeded": "over"})
BUDGET_ALERTS: Mapping[str, str] = MappingProxyType({
    "near": "This Mission's spend is near its budget.",
    "over": "This Mission's spend is over its budget.",
})
SPENT_KEYS = ("cost", "tokens")  # ``orchestration_runs.budget_spent``'s documented spend
SPENT = "spent"  # given only to a key that also holds missions:read


def _names_agents() -> bool:
    """Whether this turn reads an agent's name: any turn but a server key's, and a server key's whose key
    also holds ``agents:read``."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads, server_key_turn

    return not server_key_turn() or key_reads(AGENTS_READ)


def check_as_a_key_reads_it(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` (``platform_validate_agent``'s) as this turn reads it: on a server key's turn without
    ``agents:read``, without the agent's name, in a new dict; on any other turn, ``answer`` itself."""
    if _names_agents() or not isinstance(answer, Mapping):
        return answer
    return {key: value for key, value in answer.items() if key != AGENT_NAME}


def agent_named_by_scope(handler: Handler) -> Handler:
    """Wrap ``handler`` (the agent's check) so its answer is read by ``check_as_a_key_reads_it``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return check_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _reads_missions() -> bool:
    """Whether this server key also holds ``missions:read``, the scope a Mission's spend is read under."""
    from core.auth.scopes import MISSIONS_READ
    from core.security.surface import key_reads

    return key_reads(MISSIONS_READ)


def _spent(stored: Any) -> Dict[str, Any]:
    """The Mission's spend in its documented shape: each of ``SPENT_KEYS`` that holds a number."""
    if not isinstance(stored, Mapping):
        return {}
    return {key: stored[key] for key in SPENT_KEYS
            if isinstance(stored.get(key), (int, float)) and not isinstance(stored.get(key), bool)}


def _a_mission_id(raw: Any) -> bool:
    try:
        UUID(str(raw))
    except (TypeError, ValueError):
        return False
    return True


def budget_as_a_key_reads_it(answer: Any, run_id: Any) -> Dict[str, Any]:
    """``answer`` (``platform_check_budget``'s) as a server key reads it (see the module), a new dict."""
    if not isinstance(answer, Mapping) or answer.get("success") is not True:
        return {"success": False, "error": BUDGET_UNREAD}
    state = BUDGET_STATES.get(str(answer.get("status")))
    if state is None:  # the service's own "Mission not found", status "error"
        return {"success": False, "error": MISSION_NOT_FOUND}
    read = {"success": True, RUN_ID: str(run_id), "state": state, "alert": BUDGET_ALERTS.get(state)}
    return {**read, SPENT: _spent(answer.get("budget_spent"))} if _reads_missions() else read


def _refused_before_the_read(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A key's call that names no Mission (the handler's own words) or an id no Mission has (not found)."""
    raw = params.get(RUN_ID)
    if not raw:
        return {"success": False, "error": RUN_ID_REQUIRED}
    return None if _a_mission_id(raw) else {"success": False, "error": MISSION_NOT_FOUND}


def budget_read_by_a_key(handler: Handler) -> Handler:
    """Wrap ``handler`` (the budget check) so a server key's turn reads it as ``budget_as_a_key_reads_it``
    gives it; any other turn as before."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _server_key_turn():
            return await handler(db, workspace_id, params)
        refused = _refused_before_the_read(params)
        if refused is not None:
            return refused
        return budget_as_a_key_reads_it(await handler(db, workspace_id, params), params.get(RUN_ID))
    return wrapped


__all__ = ["BUDGET_ALERTS", "BUDGET_STATES", "BUDGET_UNREAD", "MISSION_NOT_FOUND", "agent_named_by_scope",
           "budget_as_a_key_reads_it", "budget_read_by_a_key", "check_as_a_key_reads_it"]
