"""PRD-299 wave 4: a server key's ``platform_delete_task``, under ``tasks:write``.

Deleting a ticket removes it for good, so the registry asks for confirmation and a key's call waits for a person on
every call (W3). Before anybody is asked, the call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``);
the handler's wrapper (``a_keys_delete``) holds the same rule again on the run after the yes, since the board may
have changed, and gives the handler the ticket the rule read (a ``TicketId``), never the reference the call sent.

A key's delete:

- names one ticket of its own workspace in ``task_id``, read once as the ticket tools read a reference
  (``key_ticket_refs.card_named``: the board's number, a Mission step's number, or bare digits). Another
  workspace's ticket, a number in another spelling, a list, true or false each answer ``Task <ref> not found``,
  and nobody is asked;
- is refused a Mission's card or one of its steps' (``A_MISSIONS_CARD``): the Mission's board bridge writes to
  that card, and it goes with its Mission;
- is refused a ticket in progress (``IN_PROGRESS``): its run would go on with its card gone. A key stops it first
  with ``platform_update_task_status``.

A rule that cannot be checked refuses the call (``COULD_NOT_CHECK``). Every other turn is untouched.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Judged = Tuple[Optional[Dict[str, Any]], Dict[str, Any]]

DELETE = "platform_delete_task"
TASK_ID = "task_id"
IN_PROGRESS_STATUS = "in_progress"
MISSION_SOURCES = ("orchestration", "orchestration_task")
NO_TICKET_NAMED = "task_id is required: the ticket's number as the board shows it, e.g. #0042. Nothing was deleted."
A_MISSIONS_CARD = ("{label} is a Mission's card: it goes with its Mission, so a key does not delete it. To stop the "
                   "Mission, use platform_cancel_mission. Nothing was asked or deleted.")
IN_PROGRESS = ("{label} is in progress: stop it first with platform_update_task_status, then delete it. Nothing was "
               "asked or deleted.")
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or deleted. Try again."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _a_missions(card: Any) -> bool:
    """Whether ``card`` is a Mission's card or one of its steps'."""
    return (card.source_type in MISSION_SOURCES or card.orchestration_run_id is not None
            or card.orchestration_task_id is not None)


def _label(db: Any, card: Any) -> str:
    from services.ticket_numbers import ticket_label, ticket_number

    return ticket_label(card, ticket_number(db, card), capital=True)


def judged(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    """(the refusal or None, the call the handler is given: ``task_id`` as the ``TicketId`` read here)."""
    from modules.tools.discovery.key_ticket_refs import NOT_IN_THIS_WORKSPACE, card_named
    from services.ticket_numbers import TicketId

    ref = params.get(TASK_ID)
    if ref is None or ref == "":
        return _failed(NO_TICKET_NAMED), params
    if isinstance(ref, bool) or not isinstance(ref, (str, int)):
        return _failed(NOT_IN_THIS_WORKSPACE.format(ref=ref)), params
    card, why = card_named(db, workspace_id, ref)
    if card is None:
        return _failed(why or NOT_IN_THIS_WORKSPACE.format(ref=ref)), params
    if _a_missions(card):
        return _failed(A_MISSIONS_CARD.format(label=_label(db, card))), params
    if card.status == IN_PROGRESS_STATUS:
        return _failed(IN_PROGRESS.format(label=_label(db, card))), params
    return None, {**params, TASK_ID: TicketId(card.id)}


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call of ``action``, before anybody is asked: None when it may be asked about, or the
    refusal that is the call's answer. Fails closed: an error is logged and the call is refused."""
    if action != DELETE:
        return None
    try:
        return (await run_in_threadpool(judged, db, workspace_id, dict(params or {})))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-ticket-delete] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)


def a_keys_delete(handler: Handler) -> Handler:
    """Wrap the delete's handler: on a server key's turn the call is put to the rule again and the handler is
    given the ticket the rule read; every other turn is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        try:
            refusal, call = await run_in_threadpool(judged, db, workspace_id, dict(params or {}))
        except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
            logger.exception("[prd299-ticket-delete] could not check a key's delete")
            return _failed(COULD_NOT_CHECK)
        return refusal if refusal is not None else await handler(db, workspace_id, call)
    return wrapped


__all__ = ["A_MISSIONS_CARD", "COULD_NOT_CHECK", "DELETE", "IN_PROGRESS", "NO_TICKET_NAMED", "a_keys_delete",
           "judged", "key_rule"]
