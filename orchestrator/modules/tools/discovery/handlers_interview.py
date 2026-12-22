"""``platform_ask_interview`` (PRD-306): Auto asks a few decisions at once, as a card under its reply.

The handler checks the interview (``grill_me_card.card_of_spec``) and that what it is linked to is in this workspace,
and writes nothing (it is a ``read``). The card goes to the reply under ``frontend_data`` (``consumers/chatbot/
turn_parts.py`` saves it as the ``grill_me_card@1`` part); the model reads only the card's id, how many questions it
asks, and that it now waits. A turn with no person (a ticket, a Mission, a widget visitor, a server key) is refused:
nobody is there to answer.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict

from sqlalchemy import text

from modules.tools.execution.grill_me_card import CARD_KEY, SpecRefused, card_of_spec
from modules.tools.execution.params_text import json_container

SPEC_PARAMS = ("title", "context", "questions")
SPEC_REFUSED, NO_PERSON, NO_TARGET, SWITCHED_OFF = (
    "interview_refused", "no_person", "target_not_found", "interviews_off")
NOBODY_TO_ASK = "Nobody is here to answer an interview. Ask one only in a person's own chat or room."
OFF = "Interview cards are switched off on this install. Ask your questions in words."
NO_SUCH_TICKET = "No ticket {ref} in this workspace. Leave target_task_id out, or give one that exists."
NO_SUCH_DELIVERABLE = "No Deliverable {ref} in this workspace. Leave target_deliverable_id out, or give one that exists."
ASKED = ("The interview is under your reply. End your turn now: say in one or two sentences what needs deciding, and "
         "stop. Do not answer the questions yourself. The answers come back as the person's next message.")
_DELIVERABLE_IN_WORKSPACE = text(
    "SELECT title FROM v_workspace_outputs WHERE CAST(id AS text) = :id "
    "AND CAST(workspace_id AS text) = :workspace_id AND deleted_at IS NULL LIMIT 1")


def _refused(sentence: str, code: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence, "error_code": code}


def _named(value: Any) -> Any:
    """``value``, or None when it is blank."""
    return None if value is None or (isinstance(value, str) and not value.strip()) else value


def _linked_ticket(db: Any, workspace_id: Any, ref: Any) -> Dict[str, Any]:
    """The ticket ``ref`` names, by its number as the ticket tools read it, and its name; ``SpecRefused`` for none."""
    if _named(ref) is None:
        return {}
    from core.models.core import BoardTask
    from services.ticket_numbers import ticket_number
    from services.ticket_refs import ticket_id_named

    task_id, why = ticket_id_named(db, workspace_id, ref)
    if task_id is None:
        raise SpecRefused(why)
    task = db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
    if task is None:
        raise SpecRefused(NO_SUCH_TICKET.format(ref=str(ref)[:64]))
    return {"target_task_id": task_id, "target_task_label": f"{ticket_number(db, task) or ''} {task.title}"}


def _linked_deliverable(db: Any, workspace_id: Any, ref: Any) -> Dict[str, Any]:
    """The Deliverable and its title when this workspace holds it; ``SpecRefused`` when it does not."""
    if _named(ref) is None:
        return {}
    wanted = str(ref).strip()
    row = db.execute(_DELIVERABLE_IN_WORKSPACE, {"id": wanted, "workspace_id": str(workspace_id)}).first()
    if row is None:
        raise SpecRefused(NO_SUCH_DELIVERABLE.format(ref=wanted[:64]))
    return {"target_deliverable_id": wanted, "target_deliverable_label": row[0]}


def _linked(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """What the interview is linked to; ``SpecRefused`` when this workspace does not hold it."""
    return {**_linked_ticket(db, workspace_id, params.get("target_task_id")),
            **_linked_deliverable(db, workspace_id, params.get("target_deliverable_id"))}


async def ask_interview(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The interview's card for the screen and its receipt for the model, or why it is refused."""
    from config import config

    params = params if isinstance(params, dict) else {}
    if not config.GRILL_ME_CARDS_ENABLED:
        return _refused(OFF, SWITCHED_OFF)
    if params.get("_driving_user_id") is None:
        return _refused(NOBODY_TO_ASK, NO_PERSON)
    spec = {**{key: params.get(key) for key in SPEC_PARAMS}, "questions": json_container(params.get("questions"))}
    try:
        linked = await asyncio.to_thread(_linked, db, workspace_id, params)
    except SpecRefused as refused:
        return _refused(str(refused), NO_TARGET)
    try:
        card = card_of_spec(spec, **linked)
    except SpecRefused as refused:
        return _refused(str(refused), SPEC_REFUSED)
    return {
        "success": True, "card_id": card["card_id"], "question_count": len(card["questions"]),
        "awaiting_user_answers": True, "message": ASKED, "frontend_data": {CARD_KEY: card},
    }


__all__ = ["ask_interview"]
