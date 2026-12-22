"""``platform_ask_interview`` (PRD-306): Auto asks a few decisions at once, as a card under its reply.

The handler checks the interview (``grill_me_card.card_of_spec``) and that what it is linked to is in this workspace,
and writes nothing (it is a ``read``). The card goes to the reply under ``frontend_data`` (``consumers/chatbot/
turn_parts.py`` saves it as the ``grill_me_card@1`` part); the model reads only the card's id, how many questions it
asks, and that it now waits. A turn with no person (a ticket, a Mission, a widget visitor, a server key) is refused:
nobody is there to answer.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from sqlalchemy import text

from modules.tools.execution.grill_me_card import CARD_KEY, SpecRefused, card_of_spec
from modules.tools.execution.params_text import json_container

SPEC_PARAMS = ("title", "context", "questions")
SPEC_REFUSED, NO_PERSON, NO_TARGET, SWITCHED_OFF = (
    "interview_refused", "no_person", "target_not_found", "interviews_off")
NOBODY_TO_ASK = "Nobody is here to answer an interview. Ask one only in a person's own chat or room."
OFF = "Interview cards are switched off on this install. Ask your questions in words."
NO_SUCH_DELIVERABLE = "No Deliverable {ref} in this workspace. Leave target_deliverable_id out, or give one that exists."
ASKED = ("The interview is under your reply. End your turn now: say in one or two sentences what needs deciding, and "
         "stop. Do not answer the questions yourself. The answers come back as the person's next message.")
_DELIVERABLE_IN_WORKSPACE = text(
    "SELECT 1 FROM v_workspace_outputs WHERE CAST(id AS text) = :id "
    "AND CAST(workspace_id AS text) = :workspace_id AND deleted_at IS NULL LIMIT 1")


def _refused(sentence: str, code: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence, "error_code": code}


def _named(value: Any) -> Any:
    """``value``, or None when it is blank."""
    return None if value is None or (isinstance(value, str) and not value.strip()) else value


def _task_id(db: Any, workspace_id: Any, ref: Any) -> Optional[int]:
    """The id of the ticket ``ref`` names, by its number as the ticket tools read it; ``SpecRefused`` for none."""
    if _named(ref) is None:
        return None
    from services.ticket_refs import ticket_id_named

    task_id, why = ticket_id_named(db, workspace_id, ref)
    if task_id is None:
        raise SpecRefused(why)
    return task_id


def _deliverable_id(db: Any, workspace_id: Any, ref: Any) -> Optional[str]:
    """The Deliverable's id when this workspace holds it; ``SpecRefused`` when it does not."""
    if _named(ref) is None:
        return None
    wanted = str(ref).strip()
    if db.execute(_DELIVERABLE_IN_WORKSPACE, {"id": wanted, "workspace_id": str(workspace_id)}).first() is None:
        raise SpecRefused(NO_SUCH_DELIVERABLE.format(ref=wanted[:64]))
    return wanted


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
        card = card_of_spec(spec)
    except SpecRefused as refused:
        return _refused(str(refused), SPEC_REFUSED)
    try:
        linked = {"target_task_id": _task_id(db, workspace_id, params.get("target_task_id")),
                  "target_deliverable_id": _deliverable_id(db, workspace_id, params.get("target_deliverable_id"))}
    except SpecRefused as refused:
        return _refused(str(refused), NO_TARGET)
    return {
        "success": True, "card_id": card["card_id"], "question_count": len(card["questions"]),
        "awaiting_user_answers": True, "message": ASKED, "frontend_data": {CARD_KEY: {**card, **linked}},
    }


__all__ = ["ask_interview"]
