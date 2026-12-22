"""PRD-299 Wave 3 (governance:write): what a server key's ``platform_ask_human`` does.

A key's question puts a Task's card on hold until a person answers it, so on a server key's turn:

- **It holds tasks:write too.** Parking a card is a change to the board, so a key without ``tasks:write``
  (``core.security.surface.key_reads``) is refused with a sentence naming the scope, and nothing is asked.
- **Only on a card the key may move.** The card is judged by the rule wave 2 set for a key's
  ``platform_update_task_status`` to Blocked (``key_ticket_changes.move_refusal``): never a card in Review or
  Done, never one a person stopped, one that waits for a person, or one cancelled or closed. A card of
  another workspace answers as a card that does not exist (the handler's own sentence), and nothing changes.
- **Asked as the key's.** The question's approval row records the key as its asker
  (``key_asks.asked_by(the_asking_key(...))`` on its ``details``) and nothing as an agent's
  (``asked_by_agent_id`` and ``agent_id`` stay empty). What the person reads opens with the key's name, in
  the wording approval cards use for a key (``key_asks.said_by``): on the card, in the bell and on Telegram.
  The notice to the owner (bell, Telegram) goes out as it does for an agent's question.
- **Bounded.** A key's question is at most ``QUESTION_MAX_CHARS`` characters, said in the refusal.
- **A cap.** A key has at most ``OPEN_QUESTIONS_PER_KEY`` questions waiting for an answer at once, counted
  from the pending, unexpired question rows whose details name the key. One key's questions are counted one
  at a time (a transaction lock named for the key, taken only if free, held until the question is filed);
  a count that cannot be read asks nothing.

Every other turn's question is the agents' path, unchanged.
"""
from __future__ import annotations

import contextvars
import functools
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.execution.owner_reasons import OWNER_REASON, SENT_WRONG

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

OPEN_QUESTIONS_PER_KEY = 5
QUESTION_MAX_CHARS = 4_000
BOARD_TASK = "board_task"
BLOCKED = "blocked"
# One key's questions, one at a time: a transaction lock named for the key, taken only if it is free.
ONE_KEYS_QUESTIONS = "SELECT pg_try_advisory_xact_lock(hashtext(:key))"
QUESTIONS_LOCK_KEY = "key-questions:{principal}"

NEEDS_TASKS_WRITE = ("A question puts a Task's card on hold, so a key asks one only when it also holds tasks:write. "
                     "Nothing was asked.")
QUESTION_TOO_LONG = f"A key's question is at most {QUESTION_MAX_CHARS:,} characters. Nothing was asked."
NOT_FOUND = "board task not found in this workspace"
OVER_THE_CAP = (f"This key already has {OPEN_QUESTIONS_PER_KEY} questions waiting for an answer, so nothing was "
                "asked. Ask again once a person has answered some of them.")
NOT_COUNTED = "The question could not be asked just now, so nothing was asked. Try again later."


def _owner_reason_for(why: str) -> str:
    if why == NOT_FOUND or why.startswith("No ticket") or "no ticket" in why.lower():
        return "that board task wasn't found in this workspace"
    if why == NEEDS_TASKS_WRITE:
        return "this API key doesn't have permission to update board tasks"
    if why == QUESTION_TOO_LONG:
        return "the question was too long to send"
    if why == OVER_THE_CAP:
        return "this API key already has the maximum number of open questions waiting"
    if why == NOT_COUNTED:
        return "the question couldn't be filed just now"
    if "must be a ticket's number" in why:
        return SENT_WRONG
    return "that board task can't be parked in its current state"


def _refused(why: str) -> Dict[str, Any]:
    return {"success": False, "parked": False, "error": why, OWNER_REASON: _owner_reason_for(why)}


def the_card(db: Session, workspace_id: Any, ref: Any) -> Tuple[Any, Optional[str]]:
    """The card ``ref`` names in the key's workspace, read as the handler reads it; ``(None, why)`` when a
    number names no card, ``(None, None)`` when it names none of the workspace's."""
    from core.models.core import BoardTask
    from modules.tools.discovery.ask_ticket_numbers import ticket_asked_about

    task_id, why = ticket_asked_about(db, workspace_id, ref)
    if why:
        return None, why
    try:
        pk = int(str(task_id).strip())
    except (TypeError, ValueError):
        return None, None
    card = (db.query(BoardTask)
            .filter(BoardTask.id == pk, BoardTask.workspace_id == UUID(str(workspace_id))).first())
    return card, None


def open_questions(db: Session, workspace_id: Any, principal: str) -> int:
    """How many of ``principal``'s questions wait for an answer (pending, not past their expiry)."""
    from sqlalchemy import or_

    from core.models.approval_grants import KIND_QUESTION, ApprovalGrant, GrantStatus
    from modules.tools.execution.key_asks import ASKED_BY

    now = datetime.now(timezone.utc)
    return (db.query(ApprovalGrant.id)
            .filter(ApprovalGrant.workspace_id == UUID(str(workspace_id)),
                    ApprovalGrant.kind == KIND_QUESTION,
                    ApprovalGrant.status == GrantStatus.PENDING.value,
                    or_(ApprovalGrant.expires_at.is_(None), ApprovalGrant.expires_at > now),
                    ApprovalGrant.details[ASKED_BY]["key"].astext == principal)
            .count())


def _under_the_cap(db: Session, workspace_id: Any, principal: str) -> Optional[str]:
    """Under the key's own lock, why a new question is refused for the cap; None when it may be asked."""
    try:
        mine = db.execute(text(ONE_KEYS_QUESTIONS),
                          {"key": QUESTIONS_LOCK_KEY.format(principal=principal)}).scalar()
        if not mine:
            return NOT_COUNTED
        return OVER_THE_CAP if open_questions(db, workspace_id, principal) >= OPEN_QUESTIONS_PER_KEY else None
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is asked that the cap could not see
        logger.exception("[ask-key] could not count the open questions of %s", principal)
        return NOT_COUNTED


def key_question_refusal(db: Session, workspace_id: Any, params: Dict[str, Any], principal: str) -> Optional[str]:
    """On a server key's turn, why its question is refused before anything is asked: no tasks:write, a question
    past its bound, a card the key may not put on hold (or none of the workspace's), or the cap. None when it
    may be asked, and for a subject that is not a Task's card (the handler refuses it)."""
    from core.security.surface import key_reads
    from modules.tools.discovery.key_ticket_changes import move_refusal

    if not key_reads("tasks:write"):
        return NEEDS_TASKS_WRITE
    if len(str(params.get("question") or "").strip()) > QUESTION_MAX_CHARS:
        return QUESTION_TOO_LONG
    ref = params.get("subject_id")
    if str(params.get("subject_type") or "").strip() != BOARD_TASK or ref in (None, ""):
        return None
    card, why = the_card(db, workspace_id, ref)
    if why or card is None:
        return why or NOT_FOUND
    return move_refusal(card, BLOCKED, principal) or _under_the_cap(db, workspace_id, principal)


def asked_as(db: Session, workspace_id: Any, question: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """The question as the person reads it and its row's ``details``: on a server key's turn opened with the
    key's name and recorded as asked by the key (``key_asks``); on any other turn as given, with none."""
    from modules.tools.execution.key_asks import asked_by, said_by, the_asking_key

    asker = the_asking_key(db, workspace_id)
    if asker is None:
        return question, None
    return f"{said_by(asker)}{question}", asked_by(asker)


def asks_as_the_key(handler: Handler) -> Handler:
    """Wrap ``ask_human`` (outside its ticket-number wrapper): on a server key's turn the question is refused
    as this module says before anything is asked; every other turn is the handler's, unchanged."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_principal, server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        principal = server_key_principal()
        if not principal:  # a key's turn names its key; none named asks nothing
            return _refused(NOT_COUNTED)
        given = dict(params or {})
        # The turn's ContextVars go with the call into the thread: its rules read the key's scopes there.
        refusal = await run_in_threadpool(contextvars.copy_context().run, key_question_refusal, db, workspace_id,
                                          given, principal)
        return _refused(refusal) if refusal else await handler(db, workspace_id, given)
    return wrapped


__all__ = ["NEEDS_TASKS_WRITE", "NOT_COUNTED", "NOT_FOUND", "OPEN_QUESTIONS_PER_KEY", "OVER_THE_CAP",
           "QUESTION_MAX_CHARS", "QUESTION_TOO_LONG", "asked_as", "asks_as_the_key", "key_question_refusal",
           "open_questions", "the_card"]
