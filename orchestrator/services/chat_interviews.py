"""Submitting an interview card (PRD-306): one person's answers lock it, once.

``platform_ask_interview`` saves its card unlocked in the reply's ``Message.parts``. ``lock_interview`` takes the
message's row ``FOR UPDATE``, so of two people who submit at once the second reads the first one's locked card and is
told so (:class:`AlreadySubmitted`); checks the answers against the questions as they were saved; and writes a new
parts list holding the locked card. Only the four lock fields change.

``save_decision_log`` writes the decisions as a Markdown Deliverable for a card linked to one. It runs after the lock
is committed, holds no lock while the workspace's files are written, and a failure is answered, never raised over a
lock that stands.

Who may open the chat or post in the room, and who may write what the card is linked to, is the route's to judge
(``api/chat_interviews.py``).
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy.orm import Session

from core.models.core import Chat, Message
from core.workspace_client import WorkspaceClient
from modules.tools.execution.grill_me_answers import checked_answers, decision_log, locked_card
from modules.tools.execution.grill_me_card import GRILL_ME_CARD_PART
from services.board_consent import actor_from_user_id
from services.deliverable_service import DeliverableService
from services.pdlc.living_spec import (
    TicketContext,
    compile_living_spec,
    register_living_spec_deliverable,
    write_living_spec_file,
)

logger = logging.getLogger(__name__)

ASSISTANT_ROLE = "assistant"
DECISIONS_FOLDER = "decisions"
SUMMARY = "Decisions from an interview card."


class InterviewNotFound(LookupError):
    """No such card on that message in this workspace."""


class AlreadySubmitted(Exception):
    """The card was locked before; ``card`` is it, with its answers."""

    def __init__(self, card: Mapping[str, Any]) -> None:
        super().__init__("already submitted")
        self.card = dict(card)


def reply_in_workspace(db: Session, workspace_id: Any, message_id: uuid.UUID, *, lock: bool = False) -> Message:
    """The reply ``message_id`` names in this workspace, its row locked and read afresh with ``lock``;
    :class:`InterviewNotFound` for a message of another workspace, a person's message, or none."""
    query = db.query(Message).filter(
        Message.id == message_id, Message.workspace_id == workspace_id, Message.role == ASSISTANT_ROLE)
    message = (query.populate_existing().with_for_update() if lock else query).first()
    if message is None:
        raise InterviewNotFound
    return message


def hold_room(db: Session, chat_id: Any) -> None:
    """Hold the room's row until the caller commits, so nobody is erased from the room between the read of their
    membership and the lock of their answers: erasure (``services.rooms.erasure``) locks the same row first, and it
    clears only cards already answered. :class:`InterviewNotFound` when the room is gone."""
    if db.query(Chat.id).filter(Chat.id == chat_id).with_for_update(read=True).first() is None:
        raise InterviewNotFound


def _is_the_card(part: Any, card_id: str) -> bool:
    return isinstance(part, Mapping) and part.get("type") == GRILL_ME_CARD_PART and part.get("card_id") == card_id


def card_on(message: Message, card_id: str) -> Dict[str, Any]:
    """The interview card ``card_id`` on ``message``; :class:`InterviewNotFound` when it holds none."""
    card = next((part for part in message.parts or () if _is_the_card(part, card_id)), None)
    if card is None:
        raise InterviewNotFound
    return dict(card)


def lock_interview(db: Session, *, workspace_id: Any, message_id: uuid.UUID, card_id: str,
                   answers: Sequence[Mapping[str, Any]], user_id: int) -> Dict[str, Any]:
    """The card, locked with ``answers`` by ``user_id``; the caller commits. :class:`AlreadySubmitted` when it was
    locked before, ``AnswersRefused`` when the answers do not fit its questions."""
    message = reply_in_workspace(db, workspace_id, message_id, lock=True)
    card = card_on(message, card_id)
    if card.get("locked"):
        raise AlreadySubmitted(card)
    locked = locked_card(card, checked_answers(card, answers), answered_by=actor_from_user_id(user_id),
                         answered_at=datetime.now(timezone.utc).isoformat())
    parts: List[Any] = [locked if _is_the_card(part, card_id) else part for part in message.parts]
    message.parts = parts   # a new list: a JSONB column does not see a change made inside it
    db.flush()
    return locked


def _log_path(card: Mapping[str, Any], message_id: uuid.UUID) -> str:
    return f"{DECISIONS_FOLDER}/{str(card['answered_at'])[:10]}_{card['card_id']}_{message_id.hex}.md"


async def write_decision_file(workspace_id: Any, card: Mapping[str, Any], message_id: uuid.UUID) -> Optional[str]:
    """The decision log written to the workspace's files; its path, or None when it was not written (logged)."""
    path = _log_path(card, message_id)
    written = await WorkspaceClient(str(workspace_id)).write_file(path, decision_log(card))
    if written.get("success"):
        return path
    logger.warning("[interviews] the decision log of %s was not written: %s", card["card_id"], written.get("error"))
    return None


def register_decision_log(db: Session, workspace_id: Any, card: Mapping[str, Any], path: str, *, user_id: int) -> bool:
    """List the written log as a Deliverable that names the one it is for; whether it was listed."""
    made = DeliverableService(db, workspace_id).register(
        file_path=path, title=f"Decisions: {card['title']}", source_type="chat", artifact_type="document",
        file_type="md", summary=SUMMARY, created_by_user_id=user_id,
        extra={"card_id": card["card_id"], "target_deliverable_id": card["target_deliverable_id"]})
    return made.get("success") is True


def compile_interview_living_spec(
    card: Mapping[str, Any],
    *,
    message_id: uuid.UUID,
    ticket_id: int,
    title: str,
    repo: str,
    base_branch: str = "main",
    ticket_number: Optional[str] = None,
) -> Any:
    """Compile a locked PRD-306 interview card into a GDPR-safe ``living_spec@1`` artifact."""
    ticket = TicketContext(
        ticket_id=int(ticket_id),
        title=title or str(card.get("title") or f"Ticket #{ticket_id}"),
        repo=repo or "workspace/local",
        base_branch=base_branch or "main",
        ticket_number=ticket_number,
    )
    return compile_living_spec(card, ticket, source_message_id=str(message_id))


async def save_living_spec_for_interview(workspace_id: Any, spec: Any) -> Optional[str]:
    """Write the rendered GDPR-safe Living Spec file to workspace storage (no DB lock held)."""
    return await write_living_spec_file(workspace_id, spec)


def register_living_spec(
    db: Session,
    workspace_id: Any,
    spec: Any,
    path: str,
    *,
    user_id: int,
    source_type: str = "chat",
    target_task_id: Optional[int] = None,
) -> Optional[str]:
    """Register the written Living Spec via ``DeliverableService``; return deliverable ID or None."""
    return register_living_spec_deliverable(
        db, workspace_id, spec, path,
        user_id=user_id, source_type=source_type, target_task_id=target_task_id,
    )


__all__ = [
    "AlreadySubmitted",
    "InterviewNotFound",
    "card_on",
    "compile_interview_living_spec",
    "hold_room",
    "lock_interview",
    "register_decision_log",
    "register_living_spec",
    "reply_in_workspace",
    "save_living_spec_for_interview",
    "write_decision_file",
]
