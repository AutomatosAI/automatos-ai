"""PRD-299 wave 4: a server key deletes a finished Mission (``platform_delete_mission``, ``missions:write``).

A delete removes the Mission's record, its steps, its events and the board cards linked to it, and cannot be
undone (PRD-299 W3), so the registry asks for confirmation: a key's call waits for a person on every call.

Before anyone is asked (``key_rule``, read by ``modules.tools.execution.key_pre_ask``), and again on the run
after the yes (``a_keys_mission_delete``), a key's call is put to the rule:

- ``mission_id`` names a Mission by its own id (a key's turn reads no card number for a Mission it changes,
  ``mission_refs.takes_card_numbers``). An id that is no Mission of the key's workspace, a malformed one
  included, answers ``Mission <id> not found``, and nobody is asked;
- the Mission is finished (completed, failed or cancelled). One that is pending, planning, awaiting approval,
  running or paused is refused with the route's own sentence (``services.mission_delete.NOT_FINISHED``: cancel
  it first), and nobody is asked.

The approval card names the Mission by its goal (its first ``SHOWN`` characters), its state, and how many board
cards go with it (``card_targets``). A card that cannot be written refuses the call. Every other turn runs the
handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

DELETE = "platform_delete_mission"
MISSION_ID = "mission_id"
NOT_FOUND = "Mission {mission_id} not found"
COULD_NOT_CHECK = "This call could not be checked, so nothing was deleted. Try again."
CARD_LABEL = "Mission {mission_id} ({state}), with its {cards} board cards"
NOUN = "Mission"
SHOWN = 120


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _the_run(db: Any, workspace_id: Any, said: Any) -> Any:
    """The workspace's Mission ``said`` names by its own id, or None."""
    from uuid import UUID

    from core.models.orchestration import OrchestrationRun

    try:
        run_id = said if isinstance(said, UUID) else UUID(str(said))
    except (TypeError, ValueError, AttributeError):
        return None
    return db.query(OrchestrationRun).filter(OrchestrationRun.id == run_id,
                                             OrchestrationRun.workspace_id == workspace_id).first()


def _judged(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """(the refusal or None, the call the handler is given: the Mission by its own id)."""
    from services.mission_delete import NOT_FINISHED, is_finished

    said = params.get(MISSION_ID)
    run = _the_run(db, workspace_id, said)
    if run is None:
        return _failed(NOT_FOUND.format(mission_id=said)), params
    if not is_finished(run.state):
        return _failed(NOT_FINISHED.format(state=run.state)), params
    return None, {**params, MISSION_ID: str(run.id)}


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's delete, before anybody is asked: None when it may be asked about, or the refusal
    that is the call's answer. Fails closed: an error is logged and the call is refused."""
    try:
        return (await run_in_threadpool(_judged, db, workspace_id, dict(params or {})))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-missions] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)


def a_keys_mission_delete(handler: Handler) -> Handler:
    """Wrap the delete's handler: on a server key's turn the rule holds again and the handler is given the
    Mission the rule judged; every other turn is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from services.mission_key_record import key_principal

        if key_principal() is None:
            return await handler(db, workspace_id, params)
        try:
            refusal, call = await run_in_threadpool(_judged, db, workspace_id, dict(params or {}))
        except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
            logger.exception("[prd299-missions] could not check a key's %s", DELETE)
            return _failed(COULD_NOT_CHECK)
        return refusal if refusal is not None else await handler(db, workspace_id, call)
    return wrapped


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Targets:
    """On a key's card: the Mission by its goal, its state and how many board cards go with it; a Mission the
    call names none of is missing, with the rule's own words (nobody is asked)."""
    from modules.tools.execution.subject_targets import Target
    from services.mission_delete import linked_cards

    said = params.get(MISSION_ID)
    run = _the_run(db, workspace_id, said)
    if run is None:
        return found, [*missing, Target(MISSION_ID, said, NOUN, why=NOT_FOUND.format(mission_id=said))]
    cards = linked_cards(db, run.id).count()
    label = CARD_LABEL.format(mission_id=run.id, state=run.state, cards=cards)
    goal = str(run.goal or "")[:SHOWN] or None
    return [*found, Target(MISSION_ID, str(run.id), NOUN, goal, label)], missing


__all__ = ["CARD_LABEL", "COULD_NOT_CHECK", "DELETE", "NOT_FOUND", "a_keys_mission_delete", "card_targets",
           "key_rule"]
