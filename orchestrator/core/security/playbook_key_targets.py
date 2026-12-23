"""PRD-299 wave 2: the Playbooks a server key's turn may change.

A key holding playbooks:write changes a Playbook of its own workspace that the workspace owns
(``owner_type`` workspace: the workspace's own Playbooks, and its copies of a Marketplace or a module's
Playbook, which the owner edits too). It never changes a system Playbook (``is_system``: the Playbook routes
refuse to edit or delete one, ``api/workflow_recipes.py``). A Marketplace listing and a module's own source
row have no workspace, so no key reaches them. Any other Playbook answers as one that is not there.

Two gates read the rule:

- the executor's hierarchy check (``core.security.hierarchy_permissions.can_actor_modify``, PRD-140) decides
  a Playbook edit by the person the call is made for (F133). A key's call is made for nobody and by no agent,
  so that check would refuse every one of them. On a server key's turn it is this rule instead: the key's
  scope opened the action (the executor's key gate, before), and the Playbook is one the key may change;
- a confirmation card never names a Playbook the key may not change (``subject_targets``): nothing is asked,
  and the call answers as one naming no Playbook.

Every other turn is decided as before. Raw SQL on the few columns the rule reads, in a savepoint, as the
hierarchy check reads its own.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

PLAYBOOKS_TABLE = "workflow_recipes"
WORKSPACE_OWNED = "workspace"
KEY_MAY_CHANGE = "server_key_may_change"
NOT_THE_KEYS = "target_not_found"
NO_TARGET = "missing_target"
# The refusal's words, the same for another workspace's Playbook, a protected one and one that is not there.
SAYS = {NOT_THE_KEYS: "Playbook not found", NO_TARGET: "Name the Playbook by its playbook_id."}

_CHANGEABLE = text(
    "SELECT 1 FROM workflow_recipes "
    "WHERE id = :id AND workspace_id = CAST(:ws AS uuid) AND owner_type = :owned AND is_system IS NOT TRUE"
)

Gate = Callable[..., Any]


def playbook_number(value: Any) -> Optional[int]:
    """The Playbook id ``value`` names: a whole number (42), or a string of the digits 0 to 9 and nothing else
    ("42"). None for any other form (true, 42.0, "42.0", "+42", " 42", "4_2", a name, nothing), so the rules
    read an id one way only and hand the handler that number."""
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return None


def key_may_change(db: Any, workspace_id: Any, playbook_id: Any) -> bool:
    """Whether a server key of ``workspace_id`` may change Playbook ``playbook_id`` (see the module)."""
    number = playbook_number(playbook_id)
    if number is None or workspace_id is None:
        return False
    with db.begin_nested():
        row = db.execute(_CHANGEABLE, {"id": number, "ws": str(workspace_id), "owned": WORKSPACE_OWNED}).first()
    return row is not None


def out_of_a_keys_reach(db: Any, workspace_id: Any, table: str, ident: Any) -> bool:
    """On a server key's turn, whether the ``table`` row ``ident`` is a Playbook the key may not change (a
    confirmation card names nothing then). False on every other turn and for every other table."""
    from core.security.surface import server_key_turn

    return table == PLAYBOOKS_TABLE and server_key_turn() and not key_may_change(db, workspace_id, ident)


def a_key_changes_its_playbooks(playbook_target: str) -> Callable[[Gate], Gate]:
    """Wrap ``can_actor_modify``: on a server key's turn, a ``playbook_target`` change is decided by
    ``key_may_change``; every other call is decided by the gate as before."""
    def decorate(gate: Gate) -> Gate:
        @functools.wraps(gate)
        def wrapped(db: Any, **kwargs: Any) -> Any:
            from core.security.surface import server_key_turn

            if kwargs.get("target_type") != playbook_target or not server_key_turn():
                return gate(db, **kwargs)
            return _the_keys_decision(db, kwargs)
        return wrapped
    return decorate


def _the_keys_decision(db: Any, call: Any) -> Any:
    """The hierarchy decision for a server key's Playbook change: allowed for a Playbook the key may change;
    else refused as a target that is not there, the same for another workspace's, a protected one and none."""
    from core.security.hierarchy_permissions import PermissionDecision

    target_id = call.get("target_id")
    if target_id in (None, ""):
        reason, allowed = NO_TARGET, False
    else:
        allowed = key_may_change(db, call.get("workspace_id"), target_id)
        reason = KEY_MAY_CHANGE if allowed else NOT_THE_KEYS
    if not allowed:
        logger.warning("[hierarchy] a server key's %s of playbook %s refused: %s", call.get("change_type"),
                       target_id, reason)
    return PermissionDecision(allowed=allowed, reason=reason, target_type=call.get("target_type"),
                              target_id=None if target_id is None else str(target_id),
                              change_type=call.get("change_type"), source=call.get("source"),
                              message=None if allowed else SAYS[reason])


__all__ = ["NO_TARGET", "PLAYBOOKS_TABLE", "SAYS", "a_key_changes_its_playbooks", "key_may_change",
           "out_of_a_keys_reach", "playbook_number"]
