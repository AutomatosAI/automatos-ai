"""
Activity Command Centre API (PRD-72 US-005)
=============================================

Unified activity feed and stats endpoints for the Activity page.
Delegates to ActivityService for data merging from chats, heartbeats,
and recipe executions.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_admin import may_answer_workspace_approvals, may_answer_workspace_questions
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from pydantic import BaseModel, Field

from core.models.core import Agent, BoardTask
from modules.proactive.locale import request_locale
from services.activity_schedule_reader import ScheduleForReader
from services.activity_service import ActivityService, unread_counts
from services.digest_feedback import STATE_HASH_MAX_LENGTH, rater_of, rating_of, record_rating
from services.digest_service import generate_digest
from services.needs_you import Answers, needs_you
from services.proactive.display_state import needs_you_with_status
from services.rooms.access import caller_person_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/activity", tags=["Activity"])


@router.get("/feed")
def get_activity_feed(
    type: Optional[str] = Query(
        None,
        description="Comma-separated activity types to include: chat,routine,recipe",
    ),
    status: Optional[str] = Query(
        None,
        description="Status filter: working, done, attention, upcoming",
    ),
    period: str = Query(
        "7d",
        description="Time window: 1d, 7d, 30d, 90d",
    ),
    limit: int = Query(20, ge=1, le=100, description="Items per page"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    agent_id: Optional[int] = Query(
        None,
        gt=0,
        description=(
            "One agent's items only: its routines, the Playbook runs it ran a step of, the tickets "
            "assigned to it and the chats it answered in. Another workspace's agent gives an empty feed."
        ),
    ),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return a unified activity feed merging chats, routines, and recipes (PRD-291 US-104: or one agent's).

    Its chats are the caller's own and the workspace's visitor conversations; a caller that is no person
    (a server key) gets the visitor conversations alone (``services.activity_chat_reader``).
    """
    try:
        types = [t.strip() for t in type.split(",") if t.strip()] if type else None

        svc = ActivityService(db, ctx.workspace_id)
        result = svc.get_feed(
            types=types,
            status=status,
            period=period,
            limit=limit,
            offset=offset,
            agent_id=agent_id,
            reader_id=caller_person_id(db, ctx),
        )
        return result
    except Exception as e:
        logger.error("Activity feed error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch activity feed")


@router.get("/digest")
def get_workspace_digest(
    period: str = Query("1d", description="Time window: 1d, 7d, 30d, 90d"),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Auto's Read — a cached plain-English summary of the workspace (PRD-221 S9).

    Cached per (workspace, state_hash): the digest LLM fires at most once per
    real state change. Never 500s — a degraded model returns a deterministic
    fallback. Response: {text, generated_at, state_hash, needs_attention_count}.

    A plain ``def``: the snapshot is synchronous SQLAlchemy and the cache is a
    synchronous Redis client, so the coroutine runs on a loop of this threadpool
    thread's own, as ``services.brief.build.read_digest`` runs it.
    """
    try:
        return asyncio.run(generate_digest(db, ctx.workspace_id, period=period))
    except Exception as e:
        # Defence in depth — generate_digest already falls back internally.
        logger.error("Digest error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to build digest")


class DigestFeedbackRequest(BaseModel):
    state_hash: str = Field(min_length=1, max_length=STATE_HASH_MAX_LENGTH)
    rating: int  # -1 (down) or 1 (up)


@router.post(
    "/digest/feedback",
    dependencies=[Depends(require_workspace_permission("agents:execute"))],
)
def submit_digest_feedback(
    body: DigestFeedbackRequest,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Record a thumbs up/down on an Auto's Read digest or a brief (PRD-221 S10, PRD-268 §6.4).

    Keyed by the state_hash the read described. One rating per person per
    state: a second press updates it (services/digest_feedback.py). rating
    must be -1 or 1; anything else is a 422. Gated with agents:execute, the
    same member-level "can use Auto" scope as chat.
    """
    if body.rating not in (-1, 1):
        raise HTTPException(status_code=422, detail="rating must be -1 or 1")
    record_rating(db, ctx.workspace_id, rater_of(db, ctx), body.state_hash, body.rating)
    return {"ok": True}


@router.get(
    "/digest/feedback",
    dependencies=[Depends(require_workspace_permission("agents:execute"))],
)
def get_digest_feedback(
    state_hash: str = Query(..., min_length=1, max_length=STATE_HASH_MAX_LENGTH),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """The caller's own rating of the read or brief keyed by state_hash (PRD-268 §6.4).

    ``{state_hash, rating}``: 1, -1, or null when this person hasn't rated it
    (always null for a caller with no person behind it). Another person's
    rating is never read. The brief card and the SDK's useRateBrief show the
    remembered thumb from it.
    """
    rating = rating_of(db, ctx.workspace_id, rater_of(db, ctx), state_hash)
    return {"state_hash": state_hash, "rating": rating}


@router.get("/schedule")
def get_activity_schedule(
    range: str = Query(
        "7d",
        description="Schedule range: 7d, 14d, 30d",
    ),
    days: Annotated[
        Optional[int],
        Query(ge=1, le=366, description="Look this many days ahead when that is further than the range"),
    ] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return upcoming scheduled routines and recipes for the calendar widget."""
    try:
        days_map = {"7d": 7, "14d": 14, "30d": 30}
        range_days = max(days_map.get(range, 7), days or 0)

        # PRD-289 §5.11: a room's scheduled task is on the calendar of its room's members alone.
        svc = ScheduleForReader(db, ctx.workspace_id, caller_person_id(db, ctx))
        return svc.get_schedule(range_days=range_days)
    except Exception as e:
        logger.error("Activity schedule error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch schedule")


@router.get("/scheduler-health")
def get_scheduler_health(
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Advisory scheduler health for the calendar banner (PRD-162 S2).

    Separate from /schedule and NON-BLOCKING: the calendar renders configured
    schedules regardless (Q49). Returns ``healthy: null`` when it can't tell.
    """
    try:
        svc = ActivityService(db, ctx.workspace_id)
        return svc.get_scheduler_health()
    except Exception as e:
        logger.error("Scheduler health error: %s", e, exc_info=True)
        return {"healthy": None, "last_fired_at": None}


@router.get("/agent-reports")
def get_agent_reports(
    agent_ids: str = Query(
        "",
        description=(
            "Comma-separated agent IDs. Omit to get the most recent reports "
            "across the workspace's agents."
        ),
    ),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Latest execution summary per agent — pinned, or the most recent."""
    try:
        ids = [int(x.strip()) for x in (agent_ids or "").split(",") if x.strip().isdigit()]

        svc = ActivityService(db, ctx.workspace_id)
        # No ids is not "no reports": it means "whoever reported most recently".
        return svc.get_agent_reports(agent_ids=ids or None)
    except Exception as e:
        logger.error("Agent reports error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch agent reports")


# GET /board/stats: the period's days, the board's columns in order, the widget
# category of each task source_type (unknown ones count as recipe), and how many
# agents the workload lists.
BOARD_PERIOD_DAYS = {"1d": 1, "7d": 7, "30d": 30, "90d": 90}
BOARD_DEFAULT_DAYS = 7
BOARD_STATUSES = ("inbox", "assigned", "in_progress", "review", "blocked", "done")
BOARD_TYPE_CATEGORIES = {
    "user": "recipe",
    "recipe": "recipe",
    "mission": "mission",
    "heartbeat": "routine",
    "routine": "routine",
}
BOARD_DEFAULT_CATEGORY = "recipe"
BOARD_WORKLOAD_AGENTS = 10


def _counts_by(base_q, column) -> list:
    """(value, task count) per value of ``column`` among the period's tasks."""
    return base_q.with_entities(column, func.count(BoardTask.id)).group_by(column).all()


def _board_types(base_q, total_tasks: int) -> list:
    """The period's tasks per widget category, with each category's share."""
    type_counts: dict[str, int] = {}
    for source_type, count in _counts_by(base_q, BoardTask.source_type):
        category = BOARD_TYPE_CATEGORIES.get(source_type, BOARD_DEFAULT_CATEGORY)
        type_counts[category] = type_counts.get(category, 0) + count
    return [
        {
            "type": t,
            "count": c,
            "percentage": round((c / total_tasks) * 100, 1) if total_tasks > 0 else 0,
        }
        for t, c in type_counts.items()
    ]


def _board_workload(db: Session, base_q) -> list:
    """The agents with the most of the period's tasks, busiest first, with their names and icons."""
    workload_rows = (
        base_q
        .filter(BoardTask.assigned_agent_id.isnot(None))
        .with_entities(BoardTask.assigned_agent_id, func.count(BoardTask.id))
        .group_by(BoardTask.assigned_agent_id)
        .order_by(func.count(BoardTask.id).desc())
        .limit(BOARD_WORKLOAD_AGENTS)
        .all()
    )
    agent_ids = [r[0] for r in workload_rows]
    agents_by_id = {}
    if agent_ids:
        agents_by_id = {a.id: a for a in db.query(Agent).filter(Agent.id.in_(agent_ids)).all()}
    workload = []
    for agent_id, task_count in workload_rows:
        agent = agents_by_id.get(agent_id)
        workload.append({
            "agent_id": agent_id,
            "agent_name": agent.name if agent else f"Agent {agent_id}",
            "agent_icon": agent.marketplace_icon if agent else None,
            "task_count": task_count,
        })
    return workload


@router.get("/board/stats")
def get_board_stats(
    period: str = Query(
        "1d",
        description="Time window: 1d, 7d, 30d, 90d",
    ),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return board-level stats for dashboard widgets (status, priority, types, workload).

    Every figure counts the same tickets: the period's, in one of the board's columns (``BOARD_STATUSES``), so the
    types and the priorities each add up to ``total_tasks``.
    """
    try:
        days = BOARD_PERIOD_DAYS.get(period, BOARD_DEFAULT_DAYS)
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        base_q = db.query(BoardTask).filter(
            BoardTask.workspace_id == ctx.workspace_id,
            BoardTask.created_at >= cutoff,
            BoardTask.status.in_(BOARD_STATUSES),
        )

        status_map = dict(_counts_by(base_q, BoardTask.status))
        columns = [{"status": s, "count": status_map.get(s, 0)} for s in BOARD_STATUSES]
        total_tasks = sum(c["count"] for c in columns)

        return {
            "columns": columns,
            "total_tasks": total_tasks,
            "priorities": [{"priority": p, "count": c} for p, c in _counts_by(base_q, BoardTask.priority)],
            "types": _board_types(base_q, total_tasks),
            "workload": _board_workload(db, base_q),
        }
    except Exception as e:
        logger.error("Board stats error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch board stats")


@router.get("/stats")
def get_activity_stats(
    period: str = Query(
        "1d",
        description="Time window for stats: 1d, 7d, 30d, 90d",
    ),
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return hero-card stats: working_now, channels_live, completed_today, needs_attention.

    A plain ``def``: every open Command Centre polls this over a synchronous
    session, which on the event loop froze it (F105). ``needs_attention`` is
    the Needs-you number for this viewer (PRD-252 R5). A count that cannot be
    read fails the answer: it is never shown as 0.
    """
    try:
        svc = ActivityService(db, ctx.workspace_id)
        stats = svc.get_stats(period=period, answers=answers_of(db, ctx))
        if unread := unread_counts(stats):
            raise RuntimeError(f"not read: {', '.join(unread)}")
        return stats
    except Exception as e:
        logger.error("Activity stats error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to fetch activity stats") from e


NEEDS_YOU_NOT_LOADED = "What needs you could not be loaded. Try again shortly."


def answers_of(db: Session, ctx: RequestContext) -> Answers:
    """Which asks this caller may answer, so Needs you counts them: the questions (PRD-292) and the
    approval grants (PRD-266 D16), each by its own rule in ``core.auth.workspace_admin``."""
    return Answers(questions=may_answer_workspace_questions(db, ctx),
                   approvals=may_answer_workspace_approvals(db, ctx), person=caller_person_id(db, ctx))


@router.get("/needs-you")
def get_needs_you(
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    accept_language: Optional[str] = Header(None),
):
    """PRD-252 R5: the one Needs-you number and the rows behind it.

    The Board tab badge, ATTENTION and Auto's pill show ``total``; the Needs
    you widget lists ``rows``. Each ask counts only for someone who can answer it
    (``answers_of``): a question for an owner, admin, editor or member (PRD-292), an
    approval grant for an owner, admin or editor (PRD-266 D16). A failure is a 503 with a
    message, never "nothing needs you" (F207). It has no period (F246): what
    waits for the owner waits until it is dealt with. PRD-268 §6.11.1: each row
    also says where it stands, its next step and what Try again does, in the
    language ``Accept-Language`` asks for (English by default).
    """
    try:
        found = needs_you(db, ctx.workspace_id, answers=answers_of(db, ctx),
                          person_id=caller_person_id(db, ctx))  # PRD-289: a room's card in its words, to its asker
        return needs_you_with_status(found, request_locale(accept_language))
    except Exception as e:
        logger.exception("Needs-you read failed for workspace %s", ctx.workspace_id)
        raise HTTPException(status_code=503, detail=NEEDS_YOU_NOT_LOADED) from e
