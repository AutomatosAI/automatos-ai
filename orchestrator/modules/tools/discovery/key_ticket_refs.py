"""The cards a server key's ticket call names, read once and handed on as read (PRD-299 wave 2).

On a server key's turn the key's rules (``key_ticket_changes``) judge the cards a call names, and the
tool then changes them. Both act on the same cards:

- each card the call names, in ``task_id`` and in each entry of ``task_ids``, is read here as the
  ticket tools read a reference (``services.ticket_refs.ticket_id_named``: a board number, a mission
  step's number, or bare digits), in the call's workspace only;
- a reference that names no card of the workspace answers as a card that does not exist, and the tool
  is not called. That holds for another spelling of a number than the board's, a JSON true or false, a
  list, and another workspace's card alike. One such entry in ``task_ids`` refuses the whole call, and
  nothing is changed. So does a ``task_ids`` that is not a list, or one longer than a bulk call takes;
- the tool is given a copy of the call whose references are the ids read here, each a ``TicketId``,
  which every reader after this one takes as that id and nothing else.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

TASK_ID, TASK_IDS = "task_id", "task_ids"

NOT_IN_THIS_WORKSPACE = "Task {ref} not found"
NOT_A_LIST = "task_ids must be a list of task IDs. Nothing was changed."
TOO_MANY = "task_ids carries {count} ids; the maximum is {limit} per call. Nothing was changed."


@dataclass(frozen=True)
class CardsNamed:
    """What a key's call names: the call with its references as read (``params``), the card ``task_id``
    names (``card``), the cards ``task_ids`` names in order (``listed``), or why the call names a card that
    is not there (``refusal``)."""

    params: Dict[str, Any]
    card: Any = None
    listed: Tuple[Any, ...] = ()
    refusal: Optional[str] = None

    @property
    def cards(self) -> List[Any]:
        """Every card the call names, each once, ``task_id``'s first."""
        named = ([self.card] if self.card is not None else []) + list(self.listed)
        return list({card.id: card for card in named}.values())


def cards_named(db: Session, workspace_id: Any, params: Optional[Dict[str, Any]]) -> CardsNamed:
    """The cards a key's call names, read once (see the module)."""
    from services.ticket_numbers import TicketId

    params = dict(params or {})
    refusal = _list_refusal(params.get(TASK_IDS))
    if refusal:
        return CardsNamed(params=params, refusal=refusal)
    card, refusal = card_named(db, workspace_id, params.get(TASK_ID))
    listed: List[Any] = []
    for ref in params.get(TASK_IDS) or []:
        if refusal:
            break
        found, refusal = card_named(db, workspace_id, ref)
        refusal = refusal or (NOT_IN_THIS_WORKSPACE.format(ref=ref) if found is None else None)
        listed.append(found)
    if refusal:
        return CardsNamed(params=params, refusal=refusal)
    read = dict(params)
    if card is not None:
        read[TASK_ID] = TicketId(card.id)
    if isinstance(params.get(TASK_IDS), list):
        read[TASK_IDS] = [TicketId(found.id) for found in listed]
    return CardsNamed(params=read, card=card, listed=tuple(listed))


def _list_refusal(listed: Any) -> Optional[str]:
    """Why ``task_ids`` names no cards a bulk call takes: not a list, or too long; None when it does (or
    when the call gives none)."""
    from modules.tools.discovery.handlers_board_tasks import MAX_BULK_TASK_IDS

    if listed is None or listed == []:
        return None
    if not isinstance(listed, list):
        return NOT_A_LIST
    if len(listed) > MAX_BULK_TASK_IDS:
        return TOO_MANY.format(count=len(listed), limit=MAX_BULK_TASK_IDS)
    return None


def card_named(db: Session, workspace_id: Any, ref: Any) -> Tuple[Any, Optional[str]]:
    """(the card ``ref`` names in this workspace, None) or (None, why it names none); (None, None) when the
    call gives no reference, which the tool answers itself."""
    from core.models.core import BoardTask
    from services.ticket_refs import ticket_id_named

    if ref is None or ref == "":
        return None, None
    try:
        with db.begin_nested():  # a reference the database cannot hold leaves the call's transaction usable
            task_id, why = ticket_id_named(db, workspace_id, ref)
    except (ValueError, SQLAlchemyError):
        logger.exception("[key_ticket_refs] a key's call named a card by a reference that could not be read")
        return None, NOT_IN_THIS_WORKSPACE.format(ref=ref)
    card = (db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
            if task_id is not None else None)
    if card is None:
        return None, why or NOT_IN_THIS_WORKSPACE.format(ref=ref)
    return card, None


__all__ = ["NOT_A_LIST", "NOT_IN_THIS_WORKSPACE", "TOO_MANY", "CardsNamed", "card_named", "cards_named"]
