"""The general PATCH /{task_id}'s checks and writes (F259).

``api/board_tasks.update_task`` reads the body, refuses what it can't store or what
the board would refuse, writes the fields, and moves the ticket the board's way
(``_move_by_hand``, shared with the drag's PATCH /status). The checks and the writes
are here. Every refusal comes before anything is written: a field the route can't
store as sent is a 422, then a status change the board refuses is a 409, judged on
the ticket as the PATCH leaves its agent and its result (#1094).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from core.models import Agent
from core.models.core import BoardTask
from services.board_drag_rules import as_patched, drag_refusal
from services.lesson_record import LESSON_WRITERS
from services.key_work_marks import (WORDED_BY_KEYS, WORDED_BY_PEOPLE, mark_ticket_worded_by, prompt_planning_changed,
                                     words_the_ticket)
from services.module_host.module_keys import without_host_tags
from services.module_host.module_paused import agent_pause_refusal

# The fields a PATCH writes as they were sent (checked by check_fields first).
FIELDS_AS_SENT = ("description", "priority", "review_mode", "result", "error_message", "tags", "planning_data")
EVER_LEFT_INBOX_KEY = "_ever_left_inbox"
_SERVER_PLANNING_KEYS = ("previous_runs", EVER_LEFT_INBOX_KEY, WORDED_BY_KEYS, WORDED_BY_PEOPLE, LESSON_WRITERS)


def mark_left_inbox(task: BoardTask) -> None:
    """Stamp an immutable server marker once ``task`` has left ``inbox`` or been dispatched."""
    current = task.planning_data if isinstance(task.planning_data, dict) else {}
    if not current.get(EVER_LEFT_INBOX_KEY):
        task.planning_data = {**current, EVER_LEFT_INBOX_KEY: True}


def _merge_preserved_planning_data(existing: Any, incoming: Any) -> Any:
    """Preserve server-managed ``planning_data`` markers across user PATCHes (even ``{}`` or ``None``)."""
    from services.rooms.ticket_handoff import ROOM_HANDOFF_KEY, strip_room_handoff

    cleaned = strip_room_handoff(incoming)
    if isinstance(cleaned, dict):
        cleaned = {k: v for k, v in cleaned.items() if k != EVER_LEFT_INBOX_KEY}
    prev = existing if isinstance(existing, dict) else {}
    preserved = {k: prev[k] for k in (ROOM_HANDOFF_KEY, *_SERVER_PLANNING_KEYS) if prev.get(k) is not None}
    if not preserved:
        return cleaned
    if isinstance(cleaned, dict):
        return {**cleaned, **preserved}
    return dict(preserved)


def patch_status(db: Session, task: BoardTask, body: Dict[str, Any]) -> Optional[str]:
    """The status this PATCH sets, checked, or None when it sets none."""
    from api import board_tasks as bt

    # F060: this route accepted any key, returned 200 and echoed the task back,
    # while storing only the eleven fields below. `review_feedback` — the field
    # a reviewer's verdict travels in — went in and vanished, so a rejection
    # looked accepted and nothing was rejected. A PATCH that silently drops
    # what it was given is worse than one that refuses: refuse.
    unknown = sorted(set(body) - bt.PATCHABLE_TASK_FIELDS)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown field(s) for a board task: {unknown}. "
                f"This route stores exactly: {sorted(bt.PATCHABLE_TASK_FIELDS)}. "
                "Nothing was changed."
            ),
        )
    if "status" not in body:
        return None
    # F195's candidates: a status is checked before anything compares it (a list was a 500).
    if not bt._one_of(body["status"], bt.VALID_STATUSES):
        raise HTTPException(status_code=422, detail=f"Invalid status: {body['status']}")
    return body["status"]


def patch_agent(db: Session, workspace_id: Any, task: BoardTask, body: Dict[str, Any]) -> Optional[int]:
    """The ticket's agent once this PATCH lands: the one the body sets, read as an
    id first (#1094 review LOW: never by the truth of what was sent) and found in
    this workspace, or the ticket's own."""
    from api import board_tasks as bt

    if "assigned_agent_id" not in body:
        return task.assigned_agent_id
    agent_id = bt._agent_id_of(body["assigned_agent_id"])
    if agent_id is None:
        return None
    agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Assigned agent not found in workspace")
    # PRD-290 US-103: a new assignee its module paused takes no ticket (409, as a create says it)
    paused = agent_pause_refusal(db, agent) if agent_id != task.assigned_agent_id else None
    if paused is not None:
        raise HTTPException(status_code=409, detail=paused)
    return agent_id


def refuse_the_patch(db: Session, task: BoardTask, body: Dict[str, Any], new_status: Optional[str],
                     agent: Optional[int], *, ctx: Any) -> None:
    """Every refusal of the PATCH, before anything is written. A repeat of the
    ticket's own status moves nothing, so nothing refuses it. ``ctx`` is who sent it: a
    person's move to Done is never refused for the card's artifact (PRD-256 US-005)."""
    from api import board_tasks as bt

    check_fields(body)
    from api.board_mission_card import starts_its_mission

    starts = new_status in bt.STARTING_STATUSES and not starts_its_mission(db, task, new_status)  # F291
    owned = bt.mission_runs_it(db, task) if starts else None
    if owned:
        raise HTTPException(status_code=409, detail=owned)
    if new_status is None or new_status == task.status:
        return
    after = as_patched(task, assigned_agent_id=agent, result=body.get("result", task.result))
    refusal = drag_refusal(after, new_status, running=bt._running_now(db, task),
                           mission_ticket=task.source_type in bt.MISSION_TICKET_TYPES) \
        or bt.done_refusal(db, after, new_status, ctx=ctx)  # PRD-256 US-005: only a person's skips the artifact
    if refusal:
        raise HTTPException(status_code=409, detail=refusal)


_MAX_INT4 = 2_147_483_647


def _parse_optional_user_id(raw: Any, field_name: str) -> Optional[int]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (bool, float)):
        raise HTTPException(status_code=422, detail=f"{field_name} must be an integer user id or null")
    try:
        uid = int(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{field_name} must be an integer user id or null") from exc
    if uid < 1 or uid > _MAX_INT4:
        raise HTTPException(status_code=422, detail=f"{field_name} must be a positive integer")
    return uid


def patch_human_assignees(db: Session, workspace_id: Any, task: BoardTask, body: Dict[str, Any]) -> None:
    """Validate and store ``owner_user_id`` / ``reviewer_user_id`` strictly for active workspace members."""
    from sqlalchemy import text

    validated: Dict[str, Optional[int]] = {}
    for field in ("owner_user_id", "reviewer_user_id"):
        if field not in body:
            continue
        uid = _parse_optional_user_id(body[field], field)
        if uid is not None:
            member = db.execute(
                text(
                    "SELECT 1 FROM workspace_members wm "
                    "JOIN users u ON u.id = wm.user_id "
                    "WHERE wm.workspace_id = CAST(:ws AS uuid) "
                    "  AND wm.user_id = :uid "
                    "  AND wm.is_active = TRUE "
                    "  AND u.is_active IS NOT FALSE "
                    "LIMIT 1"
                ),
                {"ws": str(workspace_id), "uid": uid},
            ).fetchone()
            if not member:
                raise HTTPException(status_code=404, detail=f"{field} is not an active member of this workspace")
        validated[field] = uid
    for field, uid in validated.items():
        setattr(task, field, uid)


def check_fields(body: Dict[str, Any]) -> None:
    """A field the PATCH can't store as sent is a 422."""
    from api import board_tasks as bt

    if "title" in body and not bt._text_of(body["title"], "title"):
        raise HTTPException(status_code=422, detail="title cannot be empty")
    if "priority" in body and not bt._one_of(body["priority"], bt.VALID_PRIORITIES):
        raise HTTPException(status_code=422, detail=f"Invalid priority: {body['priority']}")
    if "review_mode" in body and not bt._one_of(body["review_mode"], bt.VALID_REVIEW_MODES):
        raise HTTPException(status_code=422, detail=f"Invalid review_mode: {body['review_mode']}")


def _operator_note_by(ctx: Any) -> str:
    """Attribute a human operator note to ``user:<id>`` on multi-person human sessions, else ``'you'``.

    Supports Clerk (``clerk``) and Enterprise OIDC browser sessions (``session``). Uses
    ``claimed_user_pk`` on the session lane (where ``ctx.user.id`` holds email) and refuses any
    identifier containing ``'@'`` so raw email PII is never stored in
    ``runtime_ref.session_notes[].by``.
    """
    from core import editions
    from core.auth.principal import CLERK_AUTH_TYPE, claimed_user_pk
    from core.auth.session_lane import SESSION_AUTH_TYPE
    from services.board_consent import actor_from_user_id

    if ctx is None or not editions.current().multi_person:
        return "you"
    auth_type = getattr(ctx, "auth_type", None)
    if auth_type not in (CLERK_AUTH_TYPE, SESSION_AUTH_TYPE):
        return "you"
    uid: Any = claimed_user_pk(ctx) if auth_type == SESSION_AUTH_TYPE else None
    if uid is None:
        uid = getattr(ctx, "user_id", None) or getattr(ctx, "internal_user_id", None)
    if uid is None and auth_type == CLERK_AUTH_TYPE:
        uid = getattr(getattr(ctx, "user", None), "id", None)
    if not uid or "@" in str(uid):
        return "you"
    return actor_from_user_id(uid)


def patch_fields(task: BoardTask, body: Dict[str, Any], *, ctx: Any = None) -> None:
    """Write the fields the PATCH sets, all but its agent and its status. A tag only the module host
    gives (``module:<id>``, ``module-install``) that the body sent is dropped."""
    from api import board_tasks as bt

    planning_before = task.planning_data
    if "review_feedback" in body:
        # The reviewer's verdict. The dispatcher folds it into the prompt of the
        # next attempt (see _ticket_prompt) and clears it once consumed.
        feedback = body["review_feedback"]
        task.review_feedback = str(feedback)[:bt.MAX_REVIEW_FEEDBACK_CHARS] if feedback else None
    if "title" in body:
        task.title = bt._text_of(body["title"], "title")
    for field in FIELDS_AS_SENT:
        if field in body:
            value = body[field] if field != "tags" else without_host_tags(body[field])   # never a host's tag
            if field == "planning_data":
                value = _merge_preserved_planning_data(task.planning_data, value)
            setattr(task, field, value)
    if body.get("note"):
        add_operator_note(task, body["note"], by=_operator_note_by(ctx))
    if words_the_ticket(body) or prompt_planning_changed(planning_before, task.planning_data):  # PRD-300 §5.9
        mark_ticket_worded_by(task, _the_person(task, ctx))  # the person who worded it (services.key_work_marks)


def _the_person(task: BoardTask, ctx: Any) -> Any:
    """The ``users.id`` of the person who sent the PATCH, read on the ticket's own session; nothing when it names
    none (then the ticket names an unknown person, who is no manager)."""
    from sqlalchemy import inspect

    from core.auth.principal import resolve_user_pk

    state = inspect(task, raiseerr=False)
    db = state.session if state is not None else None
    return resolve_user_pk(db, ctx) if db is not None and ctx is not None else None


def note_a_close_by_hand(db: Session, ctx: Any, task: BoardTask, new_status: Optional[str]) -> None:
    """PRD-256 US-005 (#0065): a person's drag or PATCH of ``task`` to Done closes it whatever it
    lacks, and the card says what was missing (``done_needs_an_artifact.closed_without``). The
    note is an operator note on the row this request writes (``add_operator_note``), as the
    PATCH's own note is, so neither write overwrites the other. Nothing for any other move, a
    card already Done, or a caller that is not a person (its move was refused before this)."""
    from services.done_needs_an_artifact import DONE, a_persons_request, closed_without

    if new_status != DONE or task.status == DONE or not a_persons_request(ctx):
        return
    add_operator_note(task, closed_without(db, task) or "")


def note_the_assign(db: Session, task: BoardTask, agent: Optional[int], *, ctx: Any = None) -> None:
    """F294 (#0313, #0332): the board's Assign says on the card who it went to, as
    Auto's does ("Auto · Gave this to Analyst, in chat."). Nothing when the agent is
    the same."""
    from api.board_card_moves import assign_note

    said = assign_note(db, task.workspace_id, task.assigned_agent_id, agent)
    if said:
        add_operator_note(task, said, by=_operator_note_by(ctx))


def add_operator_note(task: BoardTask, note: Any, *, by: str = "you") -> None:
    """An operator note — a remark on the ticket that is NOT a rejection.

    Night 1 (2026-09-18): the only way to say anything to a ticket was to
    reject it into a redo, so a correction and a comment were the same gesture.
    Notes land beside the session's own progress notes, in the same list the
    card already renders.
    """
    from api import board_tasks as bt

    note_text = str(note).strip()[:bt.MAX_TASK_NOTE_CHARS]
    if not note_text:
        return
    author = (by or "").strip() or "you"
    ref = dict(task.runtime_ref or {})
    ref["session_notes"] = (ref.get("session_notes") or []) + [{
        "note": note_text,
        "at": datetime.now(timezone.utc).isoformat(),
        "by": author,
    }]
    task.runtime_ref = ref   # rebuilt, never mutated in place (JSONB)


def patch_after_the_move(task: BoardTask, body: Dict[str, Any], was: str, new_status: Optional[str]) -> None:
    """What the PATCH keeps once the ticket has moved."""
    if new_status == "in_progress":
        # F190: a move to in progress clears the last run's result and error; a
        # PATCH that sets its own keeps them.
        for field in ("result", "error_message"):
            if field in body:
                setattr(task, field, body[field])
    if new_status == "blocked" and (body.get("blocked_reason") or was != "blocked"):
        # A person blocking a ticket that a machine had ALREADY parked used to
        # record nothing — the `blocked_at is None` guard kept the park's
        # reason, so the person's intent was invisible to everything after.
        task.blocked_reason = body.get("blocked_reason")
    if "assigned_agent_id" in body and task.assigned_agent_id and task.status == "inbox":
        task.status = "assigned"  # an agent set on an inbox ticket assigns it
