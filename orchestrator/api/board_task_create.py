"""POST /api/v1/tasks: what a request may file, and what the create answers (F276).

F276 (night 7b, report friction 3): every card the owner filed on the board
(#0178 to #0181, #0197) came back with ``number: null``, so to learn a new card's
number they had to list the board. The create answered the row's own columns
(``BoardTask.to_dict``), while the list and the ticket view serve every ticket
through ``board_dict``, its number included. The create now answers as they do.
Auto's ``platform_create_task`` already answered with the number (#0182), through
``services.ticket_refs.by_ticket_number``.

What a request may file is checked here, before anything is written. It moved
out of api/board_tasks.py, which is over 800 lines and does not grow.

F293 (night 8): a new card has had no work on it, so it never starts in Review or
Done. Auto made #0251 and #0386 straight into Review, with no run and no answer, and
Needs you counted them as the owner's to judge. The create took no status, so a
request that asked for Review was quietly filed in the Inbox; it is now refused and
told where a new card goes. A card that carries an action for the owner to approve
(publish a post) still starts in Review: that approval is what it asks for.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.board_tasks import (
    USER_CREATABLE_SOURCE_TYPES, VALID_PRIORITIES, VALID_REVIEW_MODES, _agent_id_of, _note_no_host_for_cli, _one_of,
    _text_of,
)
from core.auth.dependencies import RequestContext
from core.auth.server_key_gate import API_KEY_FILER
from core.models import Agent
from core.models.core import BoardTask
from services.board_consent import (
    WHY_CREATED_AND_ASSIGNED, actor_ref, consent_for_created_ticket, filed_by_a_person,
)
from services.board_dispatcher import notify_task_available
from services.board_events import notify_board_event
from services.board_sla import PRIORITY_SLA_HOURS
from services.board_task_view import board_dict
from services.module_host.module_keys import module_tag, without_host_tags
from services.module_host.module_paused import agent_pause_refusal
from services.ticket_numbers import ticket_number

logger = logging.getLogger(__name__)

DEFAULT_PRIORITY = "medium"
DEFAULT_REVIEW_MODE = "auto"
DEFAULT_SOURCE_TYPE = "user"
NO_SUCH_AGENT = "Assigned agent not found in workspace"
NO_SUCH_PARENT = "Parent ticket not found in workspace"
PARENT_ID_REFUSAL = "parent_task_id must be a ticket's id (a whole number), or null"
MAX_TICKET_ID = 2**31 - 1  # board_tasks.id is a Postgres integer
# F293: the columns that hold finished work, which no new card starts in.
FINISHED_COLUMNS = {"review": "Review", "done": "Done"}
NOTHING_DONE_YET = ("A new card has had no work on it yet, so it can't start in {column}: it goes to the Inbox, "
                    "or to Assigned when it has an agent, and comes to Review once its agent has worked on it. "
                    "Nothing was filed.")


def new_ticket_columns(db: Session, workspace_id: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    """The columns a request's ``body`` gives a new ticket. Every field is checked
    before anything is written: a field of the wrong kind is a 422 (F195), and so
    is a kind of ticket only the platform files (F194); an agent or a parent
    ticket of another workspace is a 404."""
    title = _text_of(body.get("title"), "title")
    if not title:
        raise HTTPException(status_code=422, detail="title is required")
    agent_id = _assignee(db, workspace_id, body.get("assigned_agent_id"))
    parent_id = parent_ticket_id(db, workspace_id, body.get("parent_task_id"))
    priority = _named(body, "priority", VALID_PRIORITIES, DEFAULT_PRIORITY)
    review_mode = _named(body, "review_mode", VALID_REVIEW_MODES, DEFAULT_REVIEW_MODE)
    planning_data = _planning_data(body)
    _no_finished_start(body.get("status"), planning_data)
    attachment_ids = _attachments(body)
    first_status = _first_status(planning_data, agent_id)
    if first_status != "inbox" or agent_id is not None:
        from api.board_task_patch import EVER_LEFT_INBOX_KEY

        planning_data = {**(planning_data or {}), EVER_LEFT_INBOX_KEY: True}
    return {
        "title": title, "description": body.get("description"), "raw_prompt": body.get("raw_prompt"),
        "status": first_status, "priority": priority, "review_mode": review_mode,
        "assigned_agent_id": agent_id, "parent_task_id": parent_id,
        "source_type": _source_type(body), "source_id": body.get("source_id"), "tags": body.get("tags", []),
        "planning_data": planning_data, "attachment_ids": attachment_ids,
    }


def created_ticket_answer(db: Session, task: BoardTask) -> Dict[str, Any]:
    """What the create answers: the new ticket as the board lists it, with its
    number (#0042), so nobody lists the board to learn it."""
    return board_dict(task, ticket_number(db, task))



def with_module_tag(ctx: Any, columns: Dict[str, Any]) -> Dict[str, Any]:
    """``columns`` with the tag ``module:<id>`` when a module's key files the ticket (PRD-288 D17), so the
    board shows which module made it. Any tag only the module host gives (``module:...``,
    ``module-install``) that the request sent is dropped first: a module names itself and no other, and
    a person or a plain key names no module. Only the host's own install request (its source type, which
    no request may give) files those tags; ``columns`` with no such tag to drop is returned as it is."""
    from services.module_host.install_request import SOURCE_TYPE as FILED_BY_THE_HOST

    module_id = getattr(ctx, "module_id", None)
    if not module_id and columns.get("source_type") == FILED_BY_THE_HOST:
        return columns
    tags = columns.get("tags")
    listed = list(tags) if isinstance(tags, (list, tuple)) else ([tags] if tags else [])
    kept = without_host_tags(listed)
    if not module_id:
        return columns if len(kept) == len(listed) else {**columns, "tags": kept}
    return {**columns, "tags": [*kept, module_tag(module_id)]}


def file_ticket(db: Session, ctx: RequestContext, columns: Dict[str, Any],
                attach: Optional[Callable[[Session, BoardTask], None]] = None) -> BoardTask:
    """Files a ticket with checked ``columns`` and, when it is created assigned to an agent,
    hands it to the dispatch loop. The board's create route and an agent's
    ``POST /api/agents/{id}/execute`` (``api.agent_execute``) both file through here. ``attach``
    adds rows that belong to the ticket (a run's callback) in the same commit, before the
    dispatch loop can claim it. A ticket a module's key files carries the tag ``module:<id>`` (PRD-288)."""
    task = BoardTask(
        workspace_id=ctx.workspace_id,
        created_by_type=_filer_type(ctx),
        created_by_id=ctx.user.clerk_user_id or ctx.user.id,
        sla_deadline=datetime.now(timezone.utc) + timedelta(hours=PRIORITY_SLA_HOURS.get(columns["priority"], 24)),
        **with_module_tag(ctx, columns),
    )
    if task.status != "inbox" or task.assigned_agent_id is not None:
        from api.board_task_patch import mark_left_inbox

        mark_left_inbox(task)
    db.add(task)
    db.flush()  # the id the consent and the notice carry
    if attach is not None:
        attach(db, task)
    dispatched = task.status == "assigned" and bool(task.assigned_agent_id) and task.source_type != "recipe"
    # PRD-234 D16: the operator created AND assigned it — on the local edition that
    # is the approval, staged here so it commits with the ticket: committed after it,
    # the dispatcher could claim the row first and park it. PRD-274 W1: a server key
    # is not the operator; its ticket meets the workspace's approval policy. 2026-12-18: on every
    # edition a person's own ticket is their approval (board_consent.filed_by_a_person).
    if dispatched and task.created_by_type != API_KEY_FILER:
        consent_for_created_ticket(
            db, workspace_id=ctx.workspace_id, task=task,
            actor=actor_ref(ctx), why=WHY_CREATED_AND_ASSIGNED, commit=False,
            by_a_person=filed_by_a_person(ctx),
        )

    # PRD-180 S1 (F090): push the new card to subscribed Command Centres.
    # F118: a NOTIFY is delivered when its transaction commits — issue it before the commit
    # (after it, the request's closing rollback drops it).
    notify_board_event(
        db, workspace_id=ctx.workspace_id, task_id=task.id, status=task.status,
        event="task_created",
    )
    db.commit()
    db.refresh(task)

    # PRD-161: assignment = immediate dispatch via the board loop (Q39/Q40).
    # A created-as-assigned task notifies the claimant; the dispatch loop claims
    # it (FOR UPDATE SKIP LOCKED) and runs it — no inline launch, no heartbeat wait.
    if dispatched:
        _note_no_host_for_cli(db, task)
        notify_task_available(db, workspace_id=ctx.workspace_id, task_id=task.id)
        db.commit()  # F118: the wake rides this commit

    logger.info("[BoardTasks] Created task %d in workspace %s", task.id, ctx.workspace_id)
    return task



def _filer_type(ctx: RequestContext) -> str:
    """Who filed it: a person ("user"), or a product's server key ("api_key", PRD-274 W1). A
    key's input is never the owner's own words (``created_by_type == "user"`` means that)."""
    from core.auth.server_key_gate import is_server_key

    return API_KEY_FILER if is_server_key(ctx) else DEFAULT_SOURCE_TYPE

def _assignee(db: Session, workspace_id: Any, raw: Any) -> Optional[int]:
    """The agent the ticket is given to, one of this workspace's; None for none."""
    agent_id = _agent_id_of(raw)
    if agent_id is None:
        return None
    agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail=NO_SUCH_AGENT)
    paused = agent_pause_refusal(db, agent)  # PRD-290 US-103: an agent its module paused takes no ticket
    if paused is not None:
        raise HTTPException(status_code=409, detail=paused)
    return agent_id


def parent_ticket_id(db: Session, workspace_id: Any, raw: Any) -> Optional[int]:
    """The ticket a new ticket is filed under, one of this workspace's; None for none.
    Anything but a whole number is a 422; a ticket of another workspace answers as one
    that does not exist, a 404. The board's create and Auto's filing both check here."""
    if raw is None:
        return None
    parent_id = _whole_number(raw)
    if parent_id is None:
        raise HTTPException(status_code=422, detail=PARENT_ID_REFUSAL)
    found = 0 < parent_id <= MAX_TICKET_ID and db.query(BoardTask.id).filter(
        BoardTask.id == parent_id, BoardTask.workspace_id == workspace_id).first() is not None
    if not found:
        raise HTTPException(status_code=404, detail=NO_SUCH_PARENT)
    return parent_id


def _whole_number(raw: Any) -> Optional[int]:
    """``raw`` as a whole number (an int, or a string of digits), else None; true is not 1."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return int(raw)
    text = raw.strip() if isinstance(raw, str) else ""
    return int(text) if text.isascii() and text.isdigit() else None


def _named(body: Dict[str, Any], field: str, allowed: Any, default: str) -> str:
    """A field that names one of ``allowed``: a list or an object is a 422, not the
    500 its lookup raised (F195)."""
    value = body.get(field, default)
    if not _one_of(value, allowed):
        raise HTTPException(status_code=422, detail=f"Invalid {field}: {value}")
    return value


def _planning_data(body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The ticket's planning data: an object (stripped of server-only keys), or none."""
    from api.board_task_patch import EVER_LEFT_INBOX_KEY
    from services.rooms.ticket_handoff import strip_room_handoff

    planning_data = body.get("planning_data")
    if planning_data is not None and not isinstance(planning_data, dict):
        raise HTTPException(status_code=422, detail="planning_data must be an object, or null")
    cleaned = strip_room_handoff(planning_data)
    if isinstance(cleaned, dict) and EVER_LEFT_INBOX_KEY in cleaned:
        cleaned = {k: v for k, v in cleaned.items() if k != EVER_LEFT_INBOX_KEY}
    return cleaned


def _no_finished_start(requested: Any, planning_data: Optional[Dict[str, Any]]) -> None:
    """A request that asks for a finished column is a 422 (F293: #0251, #0386), unless
    the card carries an action for the owner to approve, which starts it in Review."""
    column = FINISHED_COLUMNS.get(requested) if isinstance(requested, str) else None
    if column and not (planning_data and planning_data.get("approval_action")):
        raise HTTPException(status_code=422, detail=NOTHING_DONE_YET.format(column=column))


def _first_status(planning_data: Optional[Dict[str, Any]], agent_id: Optional[int]) -> str:
    """In Review when it carries an action for the owner to approve; otherwise
    assigned when it has an agent, and in the Inbox when it has none."""
    if planning_data and planning_data.get("approval_action"):
        return "review"
    return "assigned" if agent_id else "inbox"


def _attachments(body: Dict[str, Any]) -> List[Any]:
    """PRD-127: the ticket's ephemeral attachments, a list."""
    attachment_ids = body.get("attachment_ids", [])
    if attachment_ids and not isinstance(attachment_ids, list):
        raise HTTPException(status_code=422, detail="attachment_ids must be a list")
    return attachment_ids


def _source_type(body: Dict[str, Any]) -> str:
    """What the ticket came from: 'user' when the request does not say. PRD-221 S14:
    a Command Centre activity card says 'activity', so the board card links back.
    F194: only a person's kinds. A mission's or a playbook's step, a session or a
    lane's ticket is filed by the platform: a request claiming one made a ticket
    the dispatcher and the host treat as the platform's own."""
    source_type = body.get("source_type") or DEFAULT_SOURCE_TYPE
    if not isinstance(source_type, str):
        raise HTTPException(status_code=422, detail=(
            f"source_type is one of {sorted(USER_CREATABLE_SOURCE_TYPES)}, or left out."))
    if source_type not in USER_CREATABLE_SOURCE_TYPES:
        raise HTTPException(status_code=422, detail=(
            f"source_type '{source_type}' is filed by the platform, not by a request. "
            f"Use one of {sorted(USER_CREATABLE_SOURCE_TYPES)}, or leave it out."))
    return source_type


__all__ = ["created_ticket_answer", "new_ticket_columns", "parent_ticket_id"]
