"""``PATCH /api/chat/messages/{message_id}/interviews/{card_id}`` (PRD-306): submit an interview card's answers.

One route for a personal chat and a room. In order: 404 while ``GRILL_ME_CARDS_ENABLED`` is off; 403 for a server key
(a person answers); the workspace permission to post; then the chat: a personal chat is its owner's
(``personal_chat``), a room is open to its members and answered by those who may post in it. The first submit locks
the card (200); any later one is told who answered and when (409), with the locked card, so its page can show it.

Once the lock is committed, a card linked to a ticket adds its decisions to the ticket's notes, and one linked to a
Deliverable saves a decision log, each only when the person may write there. Otherwise the answer says why it was
skipped (``linked_write_skipped``); the lock stands either way.

The answer carries ``follow_up``, the words the person's page sends next as their own message, so a chat and a room
say the same. This route runs no agent.
"""
from __future__ import annotations

import asyncio
import logging
import textwrap
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Awaitable, Dict, List, Mapping, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.board_task_patch import add_operator_note
from api.chat import get_user_id
from api.dashboards_common import refuse_key_credential
from api.rooms import POSTING_ROLES, VIEWERS_READ
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.server_key_gate import is_server_key
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.core import BoardTask, Chat
from modules.tools.execution.grill_me_answers import AnswersRefused, decision_lines, follow_up_text
from modules.tools.execution.grill_me_card import ID_PATTERN, OPTIONS_MAX, QUESTIONS_MAX
from services import chat_interviews as interviews
from services.board_events import notify_board_event, notify_room_event
from services.rooms.access import is_room, personal_chat, room_for_member

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

POST = "rooms:post"                    # every workspace role holds it
WRITE_TASKS = "missions:update"        # as PATCH /api/tasks/{task_id} asks
WRITE_DELIVERABLES = "documents:create"
NOT_FOUND = "This interview can't be answered right now. If the reply is still being written, try again in a moment."
ALREADY = "This interview has already been submitted."
KEY_REFUSED = "A server key can't answer an interview. A person in the chat can."
OTHER_TEXT_RAW_MAX = 8000              # as sent, before it is trimmed and held to OTHER_TEXT_MAX
ONE_PERSON = "you"                     # as the board names its operator on an edition with one person
NOTE_CHARS = 1000                      # api.board_tasks.MAX_TASK_NOTE_CHARS
NOTE_STARTS = "Decisions: "
NO_PERMISSION, TARGET_GONE, WRITE_FAILED = "insufficient_permission", "not_found", "write_failed"


class InterviewAnswer(BaseModel):
    """One question's answer."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., pattern=ID_PATTERN)
    selected_option_ids: List[Annotated[str, Field(pattern=ID_PATTERN)]] = Field(default_factory=list, max_length=OPTIONS_MAX)
    other_text: Optional[str] = Field(None, max_length=OTHER_TEXT_RAW_MAX)
    skipped: bool = False


class SubmitInterviewRequest(BaseModel):
    """The answers, and nothing else: a client never sends a question, an option, a target or who answered."""

    model_config = ConfigDict(extra="forbid")

    answers: List[InterviewAnswer] = Field(..., min_length=1, max_length=QUESTIONS_MAX)


@dataclass(frozen=True)
class Submitted:
    """A locked card, and what its linked writes need to know."""

    card: Dict[str, Any]
    user_id: int


def interviews_enabled() -> None:
    """404 while interview cards are switched off."""
    if not config.GRILL_ME_CARDS_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)


def _person_who_may_answer(db: Session, ctx: RequestContext, chat: Optional[Chat]) -> int:
    """The caller's ``users.id`` when they may answer in ``chat``: its owner, or a member who may post in the room."""
    if is_server_key(ctx):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=KEY_REFUSED)
    if not is_room(chat):
        user_id = get_user_id(db, ctx)
        personal_chat(chat, user_id)
        return user_id
    if not config.ROOMS_ENABLED:
        raise interviews.InterviewNotFound
    interviews.hold_room(db, chat.id)   # before the membership is read: see hold_room
    member = room_for_member(db, ctx, chat.id).member
    if member.role not in POSTING_ROLES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=VIEWERS_READ)
    return member.user_id


def _submit(db: Session, ctx: RequestContext, message_id: uuid.UUID, card_id: str,
            answers: List[Dict[str, Any]]) -> Submitted:
    """Lock the card and commit; a refusal leaves nothing written and no lock held."""
    try:
        message = interviews.reply_in_workspace(db, ctx.workspace_id, message_id)
        chat = db.get(Chat, message.chat_id)
        user_id = _person_who_may_answer(db, ctx, chat)
        card = interviews.lock_interview(db, workspace_id=ctx.workspace_id, message_id=message_id, card_id=card_id,
                                         answers=answers, user_id=user_id)
        if is_room(chat):
            notify_room_event(db, workspace_id=ctx.workspace_id, chat_id=chat.id, message_id=message_id)
    except Exception:
        db.rollback()
        raise
    db.commit()
    return Submitted(card=card, user_id=user_id)


# --------------------------------------------------------------------------- what the card is linked to


def _notes(card: Mapping[str, Any]) -> List[str]:
    """The decisions as ticket notes, each within a note's length, none cut short, and each saying what it is."""
    room = NOTE_CHARS - len(NOTE_STARTS)
    lines = [card["title"], *decision_lines(card)]
    notes: List[str] = []
    for piece in (piece for line in lines for piece in textwrap.wrap(line, room)):
        joined = f"{notes[-1]}\n{piece}" if notes else piece
        notes = [*notes[:-1], joined] if notes and len(joined) <= room else [*notes, piece]
    return [f"{NOTE_STARTS}{note}" for note in notes]


def _write_to_the_ticket(db: Session, ctx: RequestContext, card: Mapping[str, Any]) -> Optional[str]:
    """Add the decisions to the linked ticket's notes; None when written, else why not."""
    if not workspace_permission_granted(db, ctx, WRITE_TASKS):
        return NO_PERMISSION
    by = card["answered_by"] if editions.current().multi_person else ONE_PERSON
    try:
        task = db.query(BoardTask).filter(
            BoardTask.id == card["target_task_id"], BoardTask.workspace_id == ctx.workspace_id,
        ).with_for_update().first()
        if task is None:
            db.rollback()
            return TARGET_GONE
        for note in _notes(card):
            add_operator_note(task, note, by=by)
        task.lock_version = int(task.lock_version or 1) + 1
        notify_board_event(db, workspace_id=ctx.workspace_id, task_id=task.id, status=task.status, event="task_updated")
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("[interviews] the decisions of %s were not added to their ticket", card["card_id"])
        return WRITE_FAILED
    return None


async def _write_to_the_deliverable(db: Session, ctx: RequestContext, submitted: Submitted,
                                    message_id: uuid.UUID) -> Optional[str]:
    """Save the decision log beside the linked Deliverable; None when written, else why not."""
    card = submitted.card
    allowed = await asyncio.to_thread(workspace_permission_granted, db, ctx, WRITE_DELIVERABLES)
    await asyncio.to_thread(db.rollback)   # no transaction is held open while the file is written
    if not allowed:
        return NO_PERMISSION
    path = await interviews.write_decision_file(ctx.workspace_id, card, message_id)
    if path is None:
        return WRITE_FAILED
    listed = await asyncio.to_thread(
        interviews.register_decision_log, db, ctx.workspace_id, card, path, user_id=submitted.user_id)
    return None if listed else WRITE_FAILED


async def _attempted(write: Awaitable[Optional[str]], target: str, card: Mapping[str, Any]) -> Optional[str]:
    """``write``'s outcome; a failure of any kind is logged and answered, since the lock is already committed and the
    person must still get the words to send."""
    try:
        return await write
    except Exception:
        logger.exception("[interviews] the linked %s of %s was not written", target, card["card_id"])
        return WRITE_FAILED


def _is_living_spec_interview(card: Mapping[str, Any]) -> bool:
    return (
        card.get("target_task_id") is not None
        or card.get("source_type") == "pdlc"
        or card.get("pdlc") is True
    )


def _read_ticket_spec_meta(db: Session, workspace_id: uuid.UUID, card: Mapping[str, Any]) -> Dict[str, Any]:
    task_id = card.get("target_task_id")
    meta = {
        "ticket_id": int(task_id) if task_id is not None else 1,
        "title": str(card.get("title") or "PDLC Interview"),
        "repo": str(card.get("repo") or "workspace/local"),
        "base_branch": str(card.get("base_branch") or "main"),
        "ticket_number": None,
    }
    if task_id is not None:
        task = db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
        if task is not None:
            meta["title"] = str(task.title or meta["title"])
            if task.workspace_seq is not None:
                meta["ticket_number"] = f"#{int(task.workspace_seq):04d}"
    return meta


async def _write_living_spec(
    db: Session, ctx: RequestContext, submitted: Submitted, message_id: uuid.UUID,
) -> tuple[Optional[str], Optional[str]]:
    """Compile and register a GDPR-safe Living Spec for ticket-linked or PDLC interviews.

    Holds NO DB lock while writing the file to workspace storage. Returns ``(deliverable_id, skip_reason)``.
    """
    card = submitted.card
    allowed = await asyncio.to_thread(workspace_permission_granted, db, ctx, WRITE_DELIVERABLES)
    if not allowed:
        await asyncio.to_thread(db.rollback)
        return None, NO_PERMISSION
    meta = await asyncio.to_thread(_read_ticket_spec_meta, db, ctx.workspace_id, card)
    await asyncio.to_thread(db.rollback)  # release read transaction before file I/O
    spec = interviews.compile_interview_living_spec(card, message_id=message_id, **meta)
    path = await interviews.save_living_spec_for_interview(ctx.workspace_id, spec)
    if path is None:
        return None, WRITE_FAILED
    source_type = "pdlc" if card.get("source_type") == "pdlc" or card.get("pdlc") is True else "chat"
    deliverable_id = await asyncio.to_thread(
        interviews.register_living_spec, db, ctx.workspace_id, spec, path,
        user_id=submitted.user_id, source_type=source_type, target_task_id=card.get("target_task_id"),
    )
    return (deliverable_id, None) if deliverable_id else (None, WRITE_FAILED)


async def _linked_writes(db: Session, ctx: RequestContext, submitted: Submitted,
                         message_id: uuid.UUID) -> Dict[str, Any]:
    """What was written to the card's linked ticket, Deliverable, and Living Spec, and why one was not."""
    card = submitted.card
    outcomes: Dict[str, Optional[str]] = {}
    if card.get("target_task_id") is not None:
        outcomes = {**outcomes, "task": await _attempted(
            asyncio.to_thread(_write_to_the_ticket, db, ctx, card), "ticket", card)}
    if card.get("target_deliverable_id") is not None:
        outcomes = {**outcomes, "deliverable": await _attempted(
            _write_to_the_deliverable(db, ctx, submitted, message_id), "Deliverable", card)}
    result: Dict[str, Any] = {
        "linked_writes": [target for target, why in outcomes.items() if why is None],
        "linked_write_skipped": next((why for why in outcomes.values() if why is not None), None),
    }
    if _is_living_spec_interview(card):
        try:
            spec_id, skip = await _write_living_spec(db, ctx, submitted, message_id)
        except Exception:
            logger.exception("[interviews] living spec compile/register failed for %s", card["card_id"])
            spec_id, skip = None, WRITE_FAILED
        result["living_spec_deliverable_id"] = spec_id
        result["living_spec_skipped"] = skip
    return result


# --------------------------------------------------------------------------- the route


def _already(card: Mapping[str, Any]) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={
        "detail": ALREADY, "answered_by": card.get("answered_by"), "answered_at": card.get("answered_at"),
        "card": dict(card)})


@router.patch(
    "/messages/{message_id}/interviews/{card_id}", response_model=None,
    dependencies=[Depends(interviews_enabled), Depends(refuse_key_credential(KEY_REFUSED))],
)
async def submit_interview(
    message_id: uuid.UUID,
    card_id: str,
    body: SubmitInterviewRequest,
    ctx: RequestContext = Depends(require_workspace_permission(POST)),
    db: Session = Depends(get_db),
) -> Any:
    """Lock the interview card with the caller's answers (module docstring)."""
    answers = [answer.model_dump() for answer in body.answers]
    try:
        submitted = await asyncio.to_thread(_submit, db, ctx, message_id, card_id, answers)
    except interviews.InterviewNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND) from None
    except interviews.AlreadySubmitted as earlier:
        return _already(earlier.card)
    except AnswersRefused as refused:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(refused)) from None
    linked = await _linked_writes(db, ctx, submitted, message_id)
    return {"card": submitted.card, "follow_up": follow_up_text(submitted.card), **linked}
