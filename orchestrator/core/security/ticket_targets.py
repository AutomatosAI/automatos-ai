"""The hierarchy gate checks the ticket an agent's call will change (Gerard, 7 Oct).

A ticket reference an agent gives ("#0892", "0892", "892") is the ticket with that board
number (``services.ticket_numbers.read_bare_refs``), and the ticket tools read it so
(``services.ticket_refs.by_ticket_number``). The executor's hierarchy gate (PRD-140) read the
same ``task_id`` as a row id: "892" had #0708's owner checked for a call that changes #0892,
and "#0892" named no row, so every agent's call by number went to Auto.

So, for a call from an agent's platform tool, the gate reads the ticket the way the tools do,
before it looks up the ticket's owner. A ref that names no ticket is checked as given. The
gate's own callers with a row id (and every other target) are unchanged.

PRD-299 wave 2: a server key's call is made by no agent (the gate sees no actor), so the agents'
reporting lines do not apply to it. A ticket tool a key's scopes open (tasks:write) passes the gate
on the key's turn: the key changes its own workspace's board, and each ticket tool reads the ticket
in the call's workspace only, so another workspace's ticket answers there as one that does not exist
(``modules/tools/discovery/key_ticket_changes.py`` says what of a card is the key's to change). No
agent's call, and no widget visitor's, is changed.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, Dict

# The executor's source for an agent's platform tool call (platform_executor._run_cleared).
PLATFORM_TOOL = "platform_tool"
# Why the gate lets a server key's ticket change through.
KEY_SCOPE = "server_key_scope"

Gate = Callable[..., Any]


def reads_the_ticket_named(task_target: str) -> Callable[[Gate], Gate]:
    """Wrap ``can_actor_modify``: a ``task_target`` an agent's tool call names is the ticket the tools act on,
    and a server key's ticket change passes on the key's turn (see the module)."""
    def decorate(gate: Gate) -> Gate:
        @functools.wraps(gate)
        def wrapped(db: Any, **kwargs: Any) -> Any:
            if kwargs.get("target_type") == task_target and kwargs.get("source") == PLATFORM_TOOL:
                kwargs = {**kwargs, "target_id": ticket_named(db, kwargs.get("workspace_id"), kwargs.get("target_id"))}
                if a_keys_ticket_change(kwargs.get("actor_agent_id")):
                    return _the_keys_decision(kwargs)
            return gate(db, **kwargs)
        return wrapped
    return decorate


def a_keys_ticket_change(actor_agent_id: Any) -> bool:
    """A ticket change no agent makes, on a server key's turn whose key holds tasks:write."""
    from core.auth.scopes import TASKS_WRITE
    from core.security.surface import server_key_scopes, server_key_turn

    return actor_agent_id is None and server_key_turn() and TASKS_WRITE in server_key_scopes()


def _the_keys_decision(kwargs: Dict[str, Any]) -> Any:
    """The gate's yes to a server key's ticket change."""
    from core.security.hierarchy_permissions import PermissionDecision

    target_id = kwargs.get("target_id")
    return PermissionDecision(allowed=True, reason=KEY_SCOPE, target_type=kwargs.get("target_type"),
                              target_id=None if target_id is None else str(target_id),
                              change_type=kwargs.get("change_type"), source=kwargs.get("source"))


def ticket_named(db: Any, workspace_id: Any, target_id: Any) -> Any:
    """The id of the ticket ``target_id`` names, read as the ticket tools read it; ``target_id``
    as given when it names none. In a savepoint, as the gate's owner lookup is: a lookup that
    fails leaves the call's transaction usable, and the gate denies the call."""
    if target_id in (None, ""):
        return target_id
    from services.ticket_refs import ticket_id_named

    with db.begin_nested():
        found, _ = ticket_id_named(db, workspace_id, target_id)
    return target_id if found is None else found


__all__ = ["KEY_SCOPE", "PLATFORM_TOOL", "a_keys_ticket_change", "reads_the_ticket_named", "ticket_named"]
