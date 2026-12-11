"""PRD-299 wave 4 (memory): who may call an end-user action.

An end user's facts were given to a product under their consent, and PRD-274 keeps them out of what the
workspace reads (``memory_key_reads``: no memory action of the workspace reaches an end user's namespace).
The six end-user actions (``actions_end_users``) reach them by name, so each call is put to ``caller_refusal``
before its handler does anything:

- **in a room** (``core.security.room_turn``): refused. What is said in a room stays in the room, and an end
  user's facts are no one's in it to read or change;
- **on an end user's own turn** (``core.security.end_user_turn.current_end_user``: a product's chat turn for
  one of its end users, its tools included): refused, so one end user's turn never reads or changes another
  end user's facts, and never erases its own end user mid-turn (that turn already writes its own facts);
- **on a server key's turn**: allowed. The key's scopes were checked when it was offered the action
  (``memory:read`` for a read, ``memory:write`` for the rest), as the REST routes check them;
- **on a public widget's turn**: refused (a widget is granted no memory: ``core.security.widget_scopes``);
- **for a person** (a chat turn the executor says is made for a person, ``_driving_user_id``): allowed only
  when that person's workspace role holds the REST route's member permission (``PERMISSION_OF``:
  ``knowledge:read`` to read, ``knowledge:create`` to store or record consent, ``knowledge:delete`` to delete
  or erase), read fresh;
- **on a lane with no person and no key** (a heartbeat, a board ticket, a Mission, a Playbook run): refused.

A check that cannot be made refuses (logged). The handler runs only for a call this lets through.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

BROWSE = "platform_browse_end_user_memories"
RESUME = "platform_resume_end_user"
STORE = "platform_store_end_user_memory"
CONSENT = "platform_record_end_user_consent"
DELETE = "platform_delete_end_user_memory"
ERASE = "platform_erase_end_user"
# The member permission each action needs, as its REST route needs it (api.end_user_memory).
PERMISSION_OF: Dict[str, str] = {BROWSE: "knowledge:read", RESUME: "knowledge:read", STORE: "knowledge:create",
                                 CONSENT: "knowledge:create", DELETE: "knowledge:delete", ERASE: "knowledge:delete"}
END_USER_ACTIONS = frozenset(PERMISSION_OF)

NOT_IN_A_ROOM = ("An end user's memory is not read or changed in a room: what is said in a room stays in the "
                 "room. Ask in your own chat. Nothing was done.")
NOT_ON_AN_END_USERS_TURN = ("This conversation is an end user's own: it does not read or change an end user's "
                            "memory through this action. Nothing was done.")
NOT_FOR_A_WIDGET = "A public widget does not read or change an end user's memory. Nothing was done."
NO_PERSON = ("An end user's memory is read and changed for a product's key, or for a person of this workspace in "
             "their own chat. This run is made for no one, so nothing was done.")
NOT_PERMITTED = ("The person this call is made for may not do this with an end user's memory in this workspace "
                 "(it needs {permission}). Nothing was done.")
CALLER_UNREAD = "Who this call is made for could not be checked just now, so nothing was done. Try again."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _turn_refusal() -> Optional[str]:
    """Why this turn may not call an end-user action at all (a room's, an end user's, a widget's), or None."""
    from core.security.end_user_turn import current_end_user
    from core.security.room_turn import in_a_room_turn
    from core.security.surface import widget_turn

    if in_a_room_turn():
        return NOT_IN_A_ROOM
    if current_end_user() is not None:
        return NOT_ON_AN_END_USERS_TURN
    return NOT_FOR_A_WIDGET if widget_turn() else None


def _persons_refusal(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[str]:
    """Why the person the call is made for may not make it: there is no person, or their role does not hold the
    action's member permission; None when it does."""
    from uuid import UUID

    from modules.policy.roles import workspace_has_permission
    from modules.tools.discovery.handlers_module_pages import role_of_user

    person, super_admin = params.get("_driving_user_id"), params.get("_driving_super_admin") is True
    if person is None and not super_admin:
        return NO_PERSON
    workspace = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    permission = PERMISSION_OF[action]
    role = role_of_user(db, workspace, person, super_admin)
    return None if workspace_has_permission(role, permission) else NOT_PERMITTED.format(permission=permission)


def _turn_allows_it() -> Optional[str]:
    """``""`` when the turn alone allows the call (a server key's), a sentence when it refuses it, None when it
    is left to the person the call is made for. Read on the loop: the turn's marks are context variables."""
    from core.security.surface import server_key_turn

    refusal = _turn_refusal()
    if refusal:
        return refusal
    return "" if server_key_turn() else None


async def caller_refusal(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[str]:
    """Why this call of the end-user action ``action`` is refused for who makes it (module docstring); None when
    it may go on. The person's role is read in the threadpool."""
    by_the_turn = _turn_allows_it()
    if by_the_turn is not None:
        return by_the_turn or None
    return await run_in_threadpool(_persons_refusal, db, workspace_id, action, params)


def for_its_callers(action: str) -> Callable[[Handler], Handler]:
    """Wrap an end-user action's handler: the call is put to ``caller_refusal`` first and refused in its
    sentence; a check that fails refuses with ``CALLER_UNREAD`` (logged). Only a call it lets through reaches
    the handler."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            given = params if isinstance(params, dict) else {}
            try:
                refusal = await caller_refusal(db, workspace_id, action, given)
            except Exception:  # noqa: BLE001 — logged; fails closed: nothing is read or changed
                logger.exception("[end-users] who may call %s could not be checked", action)
                return _failed(CALLER_UNREAD)
            if refusal:
                return _failed(refusal)
            return await handler(db, workspace_id, given)
        return wrapped
    return decorate


__all__ = ["BROWSE", "CALLER_UNREAD", "CONSENT", "DELETE", "END_USER_ACTIONS", "ERASE", "NOT_FOR_A_WIDGET",
           "NOT_IN_A_ROOM", "NOT_ON_AN_END_USERS_TURN", "NOT_PERMITTED", "NO_PERSON", "PERMISSION_OF", "RESUME",
           "STORE", "caller_refusal", "for_its_callers"]
