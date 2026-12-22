"""PRD-225 — handler for ``platform_ask_human``: park, notify, return.

Contract (US-002): validate the subject in the caller's workspace, stage a
``kind='question'`` grant row, park the subject, fire ``question_pending`` through
the dispatcher (urgent when the blocked cascade is large), and RETURN IMMEDIATELY
with ``{ask_id, parked: True}``. No sleep, no poll — the tool never waits for the
answer. The asker is the server-minted ``_agent_id`` (exec_platform strips any
caller-supplied one), never a tool parameter.
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.ask_key_writes import asked_as, asks_as_the_key
from modules.tools.discovery.ask_ticket_numbers import NOT_ON_THE_BOARD, asks_by_ticket_number
from modules.tools.execution.owner_reasons import SENT_WRONG, refused

logger = logging.getLogger(__name__)

_SUBJECTS = ("board_task", "playbook_run", "tool_call")
# A terminal board task can neither be parked nor resumed by an answer
# (_requeue_blocked_task only re-queues a 'blocked' task), so asking against one
# is rejected up front rather than fabricating a Parked confirmation (P225-RVW-8).
# done/failed are the canonical board terminals (board_tasks.VALID_STATUSES);
# 'cancelled' is included defensively, matching services/ask_cascade.
_TERMINAL_STATUSES = ("done", "failed", "cancelled")

# Why a question was not filed, as the person reads it (PRD-312 US-312-03).
NO_TICKET_NAMED = "it named no ticket to ask about, so no question was filed"
NO_QUESTION = "it held no question, so none was filed"
ONLY_ON_A_TICKET = "a question can be parked only on a ticket, so none was filed"
TICKET_FINISHED = "that ticket is already finished, so no question was filed"

# F091 (night 3): a question card ended in raw "</question><options>…</invoke>"
# — the asking model wrote the tool call's own markup into the question text.
_CALL_MARKUP = re.compile(r"</?(?:question|options?|parameter|invoke|function_calls)\b[^>]*>", re.IGNORECASE)
_OPTIONS_MARKUP = re.compile(r"<options?\b[^>]*>(?P<body>.*?)(?:</options?>|$)", re.IGNORECASE | re.DOTALL)


def clean_question(question: str, options: Optional[list]) -> Tuple[str, Optional[List[str]]]:
    """The question without any tool-call markup the model wrote into it, and
    the options that markup carried when none were passed separately."""
    text = question or ""
    first = _CALL_MARKUP.search(text)
    if first is None:
        return text, options
    tail = text[first.start():]
    if not options:
        found = _OPTIONS_MARKUP.search(tail)
        if found:
            body = _CALL_MARKUP.sub("", found.group("body")).strip()
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = [line.strip(" -*\t") for line in body.splitlines()]
            if isinstance(parsed, list):
                options = [str(o).strip() for o in parsed if str(o).strip()] or None
    return text[:first.start()].rstrip(), options


def _not_asked(error: str, owner_reason: str) -> Dict[str, Any]:
    """A question that was not filed: ``error`` for the model, ``owner_reason`` for the person (PRD-312 US-312-03:
    without one the receipt read the model's text back to them)."""
    return {**refused(error, owner_reason), "parked": False}


def _not_an_ask(subject_type: str, subject_id: str, question: str, options: Any) -> Optional[Dict[str, Any]]:
    """The refusal of a call that is not a question on a board task, before anything is read; None when it is one."""
    if subject_type not in _SUBJECTS:
        return _not_asked(f"subject_type must be one of {_SUBJECTS}", SENT_WRONG)
    if not subject_id:
        return _not_asked("subject_id is required", NO_TICKET_NAMED)
    if not question:
        return _not_asked("question is required", NO_QUESTION)
    if options is not None and not isinstance(options, list):
        return _not_asked("options must be a list of strings", SENT_WRONG)
    # Only a board task has a working park→answer→resume path: the status flip
    # parks it and _requeue_blocked_task re-queues it on answer, and the agent
    # re-reads the answer from planning_data.human_qa. A tool_call / playbook_run
    # question carries no re-dispatchable action, so its answer no-ops the resume
    # (_resume_tool_call / resume_playbook_run_grant record 'no stored action')
    # while the human is still told the work "resumed" (P225-RVW-11). Refuse
    # those subjects up front — honestly, the way a terminal board task is
    # refused (P225-RVW-8) — rather than staging a row whose answer resumes
    # nothing. The action's schema offers ``board_task`` alone (PRD-312); a call
    # that names another subject anyway is told why.
    if subject_type != "board_task":
        return _not_asked(f"platform_ask_human cannot park a '{subject_type}' subject: only board_task questions "
                          "resume on answer in this version", ONLY_ON_A_TICKET)
    return None


def _ticket_to_park(db: Session, workspace_id: UUID, subject_id: str) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """The workspace's board task the question parks, or the refusal of one that is not there or is finished."""
    from core.models.core import BoardTask

    try:
        task_pk = int(subject_id)
    except (TypeError, ValueError):
        return None, _not_asked("board_task subject_id must be an integer id", NOT_ON_THE_BOARD)
    board_task = db.query(BoardTask).filter(BoardTask.id == task_pk, BoardTask.workspace_id == workspace_id).first()
    if board_task is None:
        return None, _not_asked("board task not found in this workspace", NOT_ON_THE_BOARD)
    # A finished task can't be parked, and answering later would no-op the
    # resume while still telling the human it "resumed" — refuse honestly
    # before staging any row (P225-RVW-8).
    if board_task.status in _TERMINAL_STATUSES:
        return None, _not_asked(f"board task {subject_id} is already {board_task.status}; "
                                "a finished task cannot be parked or resumed by an answer", TICKET_FINISHED)
    return board_task, None


@asks_as_the_key  # PRD-299 Wave 3: a server key asks only on a card it may move, under its cap
@asks_by_ticket_number  # P256-FIX-N15-9 (F429): the ticket by its board number, and said by it
async def ask_human(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Raise a human question that parks its subject and returns at once."""
    from core.services.approval_grants import DEFAULT_TTL_SECONDS

    subject_type = (params.get("subject_type") or "").strip()
    subject_id = str(params.get("subject_id") or "").strip()
    question = (params.get("question") or "").strip()
    options = params.get("options")
    expires_hours = params.get("expires_hours")

    # Asker identity is the trusted, server-minted runtime agent id — NEVER a
    # tool parameter (exec_platform re-injects _agent_id and strips any spoof).
    asked_by_agent_id = params.get("_agent_id")
    agent_name = params.get("_agent_name")

    refusal = _not_an_ask(subject_type, subject_id, question, options)
    if refusal is not None:
        return refusal
    board_task, refusal = _ticket_to_park(db, workspace_id, subject_id)
    if refusal is not None:
        return refusal

    try:
        ttl_seconds = (
            int(expires_hours) * 3600 if expires_hours else DEFAULT_TTL_SECONDS
        )
    except (TypeError, ValueError):
        ttl_seconds = DEFAULT_TTL_SECONDS

    # Terminal subjects were rejected above, so a found board task always parks. PRD-299: a server key's
    # question opens with the key's name and its row records the key as its asker (ask_key_writes.asked_as).
    asked, details = await run_in_threadpool(contextvars.copy_context().run, asked_as, db, workspace_id, question)
    return await stage_question(
        db, workspace_id,
        subject_type=subject_type, subject_id=subject_id, question=asked, options=options,
        ttl_seconds=ttl_seconds,
        asked_by_agent_id=(int(asked_by_agent_id) if asked_by_agent_id else None),
        agent_name=agent_name, park=board_task, details=details,
    )


async def stage_question(
    db: Session,
    workspace_id: UUID,
    *,
    subject_type: str,
    subject_id: str,
    question: str,
    options: Optional[list] = None,
    ttl_seconds: Optional[int] = None,
    asked_by_agent_id: Optional[int] = None,
    agent_name: Optional[str] = None,
    park: Any = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The SHARED ask internals — stage the ``kind='question'`` row, park the
    subject, ring the bell, send the Telegram message, return at once.

    ``platform_ask_human`` (``ask_human`` above, after validation) and the PRD-229
    ladder reach this through ``ask_human``; PRD-245's session holds call it
    directly with ``park=None`` — the ticket keeps RUNNING while the host waits
    for the answer — and a ``details`` marker the answer path reads. No parallel
    construction, no HTTP self-call.

    ``park`` — the board-task row to flip to ``blocked`` behind the ask, or
    ``None`` to leave the subject as it is. The caller has validated the subject.

    F105: the row, the park and the cascade count run in the threadpool, and the bell
    and Telegram message go out with the caller's transaction ended, on a short-lived
    session of their own (``_tell_the_owner``). A session host's event flush raised
    these while its request's connection sat idle in transaction for both sends.
    """
    from core.models.approval_grants import KIND_QUESTION
    from core.services.approval_grants import DEFAULT_TTL_SECONDS, create_grant

    question, options = clean_question(question, options)

    def _file() -> _Filed:
        grant = create_grant(
            db, workspace_id,
            subject_type=subject_type,
            subject_id=subject_id,
            kind=KIND_QUESTION,
            question_md=question,
            options=options,
            asked_by_agent_id=asked_by_agent_id,
            agent_id=asked_by_agent_id,
            reason="Awaiting human answer",
            ttl_seconds=int(ttl_seconds) if ttl_seconds else DEFAULT_TTL_SECONDS,
            details=details,
        )
        return _park_and_count(db, workspace_id, grant, park, subject_type, subject_id)

    filed = await run_in_threadpool(_file)
    channel_refs = await _tell_the_owner(workspace_id, filed, question=question, agent_name=agent_name)
    await run_in_threadpool(_keep_channel_refs, db, filed, channel_refs)
    return _staged(filed, park is not None, subject_type, subject_id)


@dataclass(frozen=True)
class _Filed:
    """A committed ask as its sends need it, read in the threadpool: they never touch its row."""

    grant: Any
    ask_id: int
    asked_by: Optional[int]
    channel_refs: Optional[Dict[str, Any]]
    downstream: int


def _park_and_count(
    db: Session, workspace_id: UUID, grant: Any, park: Any, subject_type: str, subject_id: str,
) -> _Filed:
    """Park the subject behind the staged row, commit both, and count the cascade blocked
    behind it. The caller's transaction ends here, so the sends never hold it (F105)."""
    from core.database.database import end_open_transaction
    from services.ask_cascade import count_downstream_blocked

    if park is not None:
        park.status = "blocked"
        park.blocked_at = datetime.now(timezone.utc)
        park.blocked_reason = f"Awaiting human answer (ask #{grant.id})"

    # Durably park first, then notify — a notification fault leaves a working
    # in-app ask (the tab reads grants, not notifications).
    db.commit()

    try:
        downstream = count_downstream_blocked(db, workspace_id, subject_type, subject_id)
    except Exception:  # noqa: BLE001 — the row is committed; a cascade count must not unfile the ask
        logger.warning("[asks] downstream count failed for %s %s (ask #%s)", subject_type, subject_id, grant.id, exc_info=True)
        downstream = 0
    filed = _Filed(grant=grant, ask_id=grant.id, asked_by=grant.asked_by_agent_id,
                   channel_refs=grant.channel_refs, downstream=downstream)
    # The count's read ends here, so nothing of it is held across the sends. A commit, not a
    # rollback: a caller joined to an outer transaction loses nothing to it (end_open_transaction).
    end_open_transaction(db)
    return filed


def _sends_session() -> Optional[Session]:
    """The bell's and Telegram's own session, its connection taken from the pool here, in
    the threadpool, never on the event loop. None, logged, when there is none to take: the
    ask is committed and stands in the Questions tab, which reads grants."""
    from core.database.database import SessionLocal

    sends = SessionLocal()
    try:
        sends.connection()
    except SQLAlchemyError:
        logger.exception("[asks] no connection for the question's bell and Telegram message; it stands in-app")
        sends.close()
        return None
    return sends


async def _tell_the_owner(
    workspace_id: UUID, filed: _Filed, *, question: str, agent_name: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Ring the bell and send the Telegram message for a committed ask, on their own
    short-lived session (F105). Returns the row's ``channel_refs`` as the Telegram send
    left them, for the caller's session to keep."""
    from services.ask_cascade import is_urgent_cascade

    sends = await run_in_threadpool(_sends_session)
    if sends is None:
        return filed.channel_refs
    sent = SimpleNamespace(id=filed.ask_id, channel_refs=filed.channel_refs)
    try:
        await _dispatch_question_pending(
            sends, workspace_id, grant_id=filed.ask_id, question=question,
            agent_id=filed.asked_by, agent_name=agent_name,
            urgent=is_urgent_cascade(filed.downstream),
        )
        # PRD-225 US-005: send the correlated Telegram message to the workspace
        # default chat and record its message_id, so a reply answers the question.
        await _capture_question_telegram(
            sends, workspace_id, sent, agent_name=agent_name, question=question,
        )
        await run_in_threadpool(sends.commit)
    finally:
        await run_in_threadpool(sends.close)
    return sent.channel_refs


def _keep_channel_refs(db: Session, filed: _Filed, channel_refs: Optional[Dict[str, Any]]) -> None:
    """Telegram's message onto the row (a reply to it answers the question), committed."""
    if channel_refs != filed.channel_refs:
        filed.grant.channel_refs = channel_refs
    db.commit()


def _staged(filed: _Filed, parked: bool, subject_type: str, subject_id: str) -> Dict[str, Any]:
    """What ``stage_question`` answers its caller."""
    return {
        "success": True,
        "ask_id": filed.ask_id,
        "parked": parked,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "downstream_blocked": filed.downstream,
        "message": (
            f"Parked {subject_type} {subject_id} and asked the human (ask #{filed.ask_id}). "
            "Move on to other work — the answer will resume it."
            if parked else
            f"Asked the human about {subject_type} {subject_id} (ask #{filed.ask_id}); the work carries on meanwhile."
        ),
    }


async def _dispatch_question_pending(
    db: Session,
    workspace_id: UUID,
    *,
    grant_id: int,
    question: str,
    agent_id: Optional[int],
    agent_name: Optional[str],
    urgent: bool,
) -> None:
    """Fire ``question_pending`` through the canonical dispatcher. Best-effort:
    a dispatch fault never breaks the (already-committed) park."""
    try:
        from core.services.notification_dispatcher import NotificationDispatcher

        await NotificationDispatcher(db, str(workspace_id)).dispatch(
            event_type="question_pending",
            title=f"Question from {agent_name}" if agent_name else "A question needs your answer",
            message=question,
            link_type="question",
            link_id=str(grant_id),
            agent_id=agent_id,
            agent_name=agent_name,
            status="action_required",
            severity="urgent" if urgent else None,
        )
    except Exception:  # noqa: BLE001 — notification must never break the ask
        logger.warning(
            "[handlers_asks] question_pending dispatch failed for ask %s",
            grant_id, exc_info=True,
        )


def _telegram_question_text(agent_name: Optional[str], question: str, ask_id: int) -> str:
    """The Telegram body: the ask plus how to answer it from the phone."""
    who = f"Question from {agent_name}" if agent_name else "A question needs your answer"
    return (
        f"❓ {who}\n\n{question}\n\n"
        f"Reply to this message to answer — or send: /answer {ask_id} <your answer>"
    )


async def _capture_question_telegram(
    db: Session,
    workspace_id: UUID,
    grant: Any,
    *,
    agent_name: Optional[str],
    question: str,
) -> None:
    """Send the question to the workspace's default Telegram chat and record
    ``channel_refs.telegram = {chat_id, message_id}`` so a reply correlates back.

    Best-effort + rebuild-don't-mutate: no Telegram connected, or a send fault,
    leaves a perfectly usable in-app question (fail-soft, matching sender.py)."""
    try:
        from channels.sender import send_to_channel

        result = await send_to_channel(
            db=db,
            workspace_id=str(workspace_id),
            platform="telegram",
            text=_telegram_question_text(agent_name, question, grant.id),
        )
        if getattr(result, "ok", False) and getattr(result, "message_id", None):
            refs = dict(grant.channel_refs or {})
            grant.channel_refs = {
                **refs,
                "telegram": {
                    "chat_id": result.target,
                    "message_id": result.message_id,
                },
            }
    except Exception:  # noqa: BLE001 — correlation is best-effort
        logger.warning(
            "[handlers_asks] telegram correlation capture failed for ask %s",
            getattr(grant, "id", None), exc_info=True,
        )
