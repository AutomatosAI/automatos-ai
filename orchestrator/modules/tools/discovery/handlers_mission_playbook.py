"""PRD-299 wave 4: ``platform_save_mission_as_playbook`` (``POST /api/missions/{mission_id}/save-as-routine``).

A completed Mission's steps become a reusable Playbook's, with its goal as a ``{{goal}}`` input, through the
route's own function (``services.mission_to_playbook.save_mission_as_playbook``). The Mission is named by its id,
its card's number (#0188) or its title when one Mission has it; on a server key's turn a number or a title only
for a key that also holds ``tasks:read``. The call is checked as the route checks its body (a name of at most 255
characters, a description of at most 2,000, at most 20 tags), and on a key's turn by the key's rule
(``mission_playbook_key_writes``). The answer is ``{success, template_id, playbook_id, name, task_count,
steps_without_agent}``; a failure reads as one fixed sentence (the detail is in the log). On a person's chat turn the save waits for their
click, as ``platform_create_playbook`` does (``owner_only``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.mission_playbook_key_writes import a_keys_save, maker, prompt_limit

logger = logging.getLogger(__name__)

NAME_CHARS, DESCRIPTION_CHARS, MOST_TAGS, TAG_CHARS = 255, 2_000, 20, 50
NO_NAME = "name is required: what the new Playbook is called."
NAME_TOO_LONG = "name is at most 255 characters. Nothing was saved."
DESCRIPTION_TOO_LONG = "description is at most 2,000 characters. Nothing was saved."
TAGS_REFUSED = "tags are a list of at most 20 words. Nothing was saved."
NO_MISSION = "mission_id is required: the completed Mission's id, its card's number (#0188), or its title."
NUMBER_NEEDS_TASKS = ("A key that does not hold tasks:read names a Mission by its id: platform_list_missions gives "
                      "each Mission's id. Nothing was saved.")
NOT_A_MISSIONS_CARD = "{label} is not a Mission's card, so nothing was saved. platform_list_missions lists them."
NOT_SAVED = "The Mission could not be saved as a Playbook just now. Nothing was saved. Try again later."


def _body_problem(params: Dict[str, Any]) -> Optional[str]:
    """Why the call's name, description or tags are refused, as the route refuses its body; None when they fit."""
    name, description, tags = params.get("name"), params.get("description"), params.get("tags")
    if not isinstance(name, str) or not name.strip():
        return NO_NAME
    if len(name) > NAME_CHARS:
        return NAME_TOO_LONG
    if description is not None and (not isinstance(description, str) or len(description) > DESCRIPTION_CHARS):
        return DESCRIPTION_TOO_LONG
    if tags is not None and (not isinstance(tags, list) or len(tags) > MOST_TAGS
                             or not all(isinstance(tag, str) for tag in tags)):
        return TAGS_REFUSED
    return None


def _tags(tags: Any) -> List[str]:
    """The tags as the route keeps them: trimmed, at most 50 characters each, blanks dropped."""
    return [tag.strip()[:TAG_CHARS] for tag in tags or [] if tag.strip()]


def _numbers_refused() -> bool:
    """Whether this turn may not name a Mission by a card's number or title: a key's that does not hold
    tasks:read."""
    from core.auth.scopes import TASKS_READ
    from core.security.surface import key_reads, server_key_turn

    return server_key_turn() and not key_reads(TASKS_READ)


def mission_named(db: Session, workspace_id: Any, said: Any) -> Tuple[Optional[UUID], Optional[str]]:
    """(the Mission ``mission_id`` names, None) or (None, why it names none)."""
    from modules.tools.discovery.mission_refs import card_named, is_uuid, mission_of_card
    from services.ticket_numbers import ticket_label

    if said is None or said == "":
        return None, NO_MISSION
    if is_uuid(said):
        return UUID(str(said)), None
    if _numbers_refused():
        return None, NUMBER_NEEDS_TASKS
    card, why = card_named(db, workspace_id, said)
    if card is None:
        return None, why
    run_id = mission_of_card(db, card)
    if run_id is None:
        return None, NOT_A_MISSIONS_CARD.format(label=ticket_label(card, capital=True))
    return run_id, None


def _saved(db: Session, workspace_id: Any, run_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    from services.mission_to_playbook import save_mission_as_playbook as save

    made = {"name": params["name"].strip(), "description": params.get("description"), "tags": _tags(params.get("tags")),
            **maker(params)}
    saved = save(db, workspace_id, run_id, made, prompt_limit=prompt_limit())
    if not saved.get("success"):
        return {"success": False, "error": saved.get("error")}
    db.commit()
    return saved


@a_keys_save  # PRD-299 wave 4: a key's save needs missions:read, is bounded and is recorded as the key's
async def save_mission_as_playbook(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Save a completed Mission as a Playbook (see the module)."""
    problem = _body_problem(params)
    if problem:
        return {"success": False, "error": problem}
    try:
        run_id, refusal = mission_named(db, workspace_id, params.get("mission_id"))
        if refusal:
            return {"success": False, "error": refusal}
        return _saved(db, workspace_id, run_id, params)
    except Exception:  # noqa: BLE001 — logged; the caller reads one fixed sentence
        logger.exception("[platform_save_mission_as_playbook] could not save %s in %s", params.get("mission_id"),
                         workspace_id)
        db.rollback()
        return {"success": False, "error": NOT_SAVED}


__all__ = ["DESCRIPTION_TOO_LONG", "NAME_TOO_LONG", "NOT_A_MISSIONS_CARD", "NOT_SAVED", "NO_MISSION", "NO_NAME",
           "NUMBER_NEEDS_TASKS", "TAGS_REFUSED", "mission_named", "save_mission_as_playbook"]
