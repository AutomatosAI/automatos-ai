"""Analytics handlers for PlatformActionExecutor — LLM usage, cost, workspace stats, board summary."""

import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from modules.tools.discovery.analytics_key_reads import documents_a_key_counts
from modules.tools.discovery.board_waiting import FAILED, LISTED, MISSION_STEP, failed_cards, with_whats_waiting
from modules.tools.discovery.llm_usage_key_view import usage_read_by_scope
from modules.tools.discovery.read_bounds import LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX, bounded_whole_number
from modules.tools.discovery.work_cost_view import work_cost_answer
from services.llm_usage.reads import (
    DEFAULT_PERIOD,
    PERIOD_MAP,
    USAGE_GROUP_COLUMNS,
    daily_cost_by_route,
    is_a_call,
    period_start,
    usage_groups,
)
from services.ticket_refs import by_ticket_number

logger = logging.getLogger(__name__)


# PRD-299 wave 4: the action reads what GET /api/analytics/llm/usage reads (services.llm_usage.reads), over the
# periods and groupings it takes. An unknown period or grouping is refused, never defaulted.
USAGE_PERIODS = tuple(PERIOD_MAP)
USAGE_GROUPINGS = tuple(USAGE_GROUP_COLUMNS)
DEFAULT_USAGE_GROUPING = "route"  # model x serving provider: the honest unit of cost


def _not_one_of(name: str, value: Any, allowed: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    """The refusal for ``value`` when it is not one of ``allowed``; None when it is."""
    if value in allowed:
        return None
    return {"success": False, "error": f"{name} must be one of: {', '.join(allowed)}. Nothing was read."}


def _utc_now() -> datetime:
    """Now, in the clock ``llm_usage.created_at`` is stored in: UTC, without a zone."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _usage_window(params: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[datetime]]:
    """How far back the usage is read, as the answer names it, and when that look-back starts.

    ``period`` (one of ``USAGE_PERIODS``, ``DEFAULT_PERIOD`` when none is named) is read first. Only when no
    period is named and ``days`` is, the look-back is ``days`` read as a whole number from 1 to
    ``LOOK_BACK_DAYS_MAX`` (``read_bounds``), named ``period_days``. An unknown period gives its refusal and no
    start.
    """
    days = params.get("days")
    if not params.get("period") and days is not None:
        bounded = bounded_whole_number(days, LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
        return {"period_days": bounded}, _utc_now() - timedelta(days=bounded)
    period = params.get("period") or DEFAULT_PERIOD
    refused = _not_one_of("period", period, USAGE_PERIODS)
    if refused:
        return refused, None
    return {"period": period}, period_start(period)


@usage_read_by_scope  # PRD-299: a server key reads an agent's name and a run's id by their own scopes
async def get_llm_usage(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's model calls over ``period`` (or ``days``, see ``_usage_window``), grouped by ``group_by``:
    each group's calls, tokens, cost, cache tokens, errors and latency, costliest first, never counting the
    activity sync's copies."""
    window, since = _usage_window(params)
    if since is None:
        return window
    group_by = params.get("group_by") or DEFAULT_USAGE_GROUPING
    refused = _not_one_of("group_by", group_by, USAGE_GROUPINGS)
    if refused:
        return refused
    groups = [group.model_dump() for group in usage_groups(db, workspace_id, since, group_by)]
    return {
        "success": True,
        **window,
        "group_by": group_by,
        "total_requests": sum(group["request_count"] for group in groups),
        "total_tokens": sum(group["total_tokens"] for group in groups),
        "groups": groups,
    }


# 9 Oct (Auto's wishlist): a call on a subscription plan (a Claude Code session) is booked at
# $0 because the plan pays for it. Auto read the $0 as "free"; each row now says how it was billed.
BILLING_PLAN = "plan"
BILLING_METERED = "metered"
BILLING_MIXED = "plan and metered"
PLAN_NOTE = ("billing 'plan' means the calls ran on a subscription (such as a Claude Code session): "
             "the plan pays, so there is no dollar figure. Never call them free.")


def _cost_group_column(group_by: str):
    from core.models.core import LLMUsage

    if group_by == "agent":
        return LLMUsage.agent_id
    if group_by == "day":
        return func.date(LLMUsage.created_at)
    return LLMUsage.model_id


def _billing(requests: int, plan_requests: int) -> str:
    if plan_requests <= 0:
        return BILLING_METERED
    return BILLING_PLAN if plan_requests >= requests else BILLING_MIXED


def _breakdown_row(row: Any, group_by: str) -> Dict[str, Any]:
    plan_requests = int(row.plan_requests or 0)
    return {
        group_by: str(row.group_key) if row.group_key is not None else "unknown",
        "total_cost": round(float(row.total_cost or 0), 6),
        "input_cost": round(float(row.input_cost or 0), 6),
        "output_cost": round(float(row.output_cost or 0), 6),
        "requests": row.request_count,
        "plan_requests": plan_requests,
        "billing": _billing(row.request_count, plan_requests),
    }


# PRD-299 wave 4: day_and_route answers GET /api/analytics/llm/costs/daily-by-model's {models, routes, series};
# an unknown grouping is refused, never defaulted. The look-back is ``days``, read as a whole number from 1 to
# LOOK_BACK_DAYS_MAX (read_bounds): one that is absent or not a number reads as LOOK_BACK_DAYS_DEFAULT.
# PRD-307 Wave 3: work answers GET /api/kpi/roi-summary's figures over the look-back.
COST_GROUPINGS = ("model", "agent", "day", "day_and_route", "work")
DAY_AND_ROUTE = "day_and_route"
WORK = "work"


def _cost_rows(db: Session, workspace_id: UUID, since: datetime, group_by: str) -> List[Any]:
    """The workspace's per-call rows since ``since``, their costs and calls summed by ``group_by``."""
    from core.llm.usage_tracker import TIER_SUBSCRIPTION
    from core.models.core import LLMUsage

    group_col = _cost_group_column(group_by)
    return (
        db.query(
            group_col.label("group_key"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
            func.sum(LLMUsage.input_cost).label("input_cost"),
            func.sum(LLMUsage.output_cost).label("output_cost"),
            func.count(LLMUsage.id).label("request_count"),
            func.count(LLMUsage.id).filter(LLMUsage.tier == TIER_SUBSCRIPTION).label("plan_requests"),
        )
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= since,
            is_a_call(),  # PRD-299 wave 4: never the activity sync's copies, as the dashboard reads it
        )
        .group_by(group_col)
        .order_by(func.sum(LLMUsage.total_cost).desc())
        .all()
    )


async def get_cost_breakdown(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's model cost over the last ``days`` (see ``COST_GROUPINGS``), by model, agent id, day, day and
    route, or the work it went on and what came of it."""
    days = bounded_whole_number(params.get("days"), LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
    group_by = params.get("group_by") or "model"
    refused = _not_one_of("group_by", group_by, COST_GROUPINGS)
    if refused:
        return refused
    since = _utc_now() - timedelta(days=days)
    if group_by == DAY_AND_ROUTE:
        return {"success": True, "period_days": days, "group_by": group_by,
                **daily_cost_by_route(db, workspace_id, since)}
    if group_by == WORK:
        return {"success": True, "period_days": days, "group_by": group_by,
                **work_cost_answer(db, workspace_id, since)}

    rows = _cost_rows(db, workspace_id, since, group_by)
    breakdown = [_breakdown_row(row, group_by) for row in rows]
    result = {
        "success": True,
        "period_days": days,
        "group_by": group_by,
        "total_cost": round(sum(float(row.total_cost or 0) for row in rows), 6),
        "plan_requests": sum(r["plan_requests"] for r in breakdown),
        "breakdown": breakdown,
    }
    return {**result, "note": PLAN_NOTE} if result["plan_requests"] else result


# platform_workspace_stats's periods, in days; an unknown period is refused, never defaulted.
STATS_PERIOD_DAYS = {"today": 1, "7d": 7, "30d": 30}
DEFAULT_STATS_PERIOD = "7d"


async def workspace_stats(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get workspace usage stats -- LLM usage, top models, top agents.

    The document count is narrowed in a room's turn (``reachable_by``) and in a server key's turn
    (``documents_a_key_counts``, PRD-299): there it counts the documents no team limits and no person
    keeps. Every other turn counts every document in the workspace.
    """
    from core.models.core import LLMUsage
    from core.models import Agent, Document
    from services.document_key_access import reachable_by

    period = params.get("period") or DEFAULT_STATS_PERIOD
    refused = _not_one_of("period", period, tuple(STATS_PERIOD_DAYS))
    if refused:
        return refused
    days = STATS_PERIOD_DAYS[period]
    since = datetime.now(timezone.utc) - timedelta(days=days)

    # LLM usage summary
    usage = (
        db.query(
            func.count(LLMUsage.id).label("total_requests"),
            func.sum(LLMUsage.total_tokens).label("total_tokens"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
        )
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= since,
            is_a_call(),
        )
        .first()
    )

    # Top models by usage
    top_models = (
        db.query(
            LLMUsage.model_id,
            func.count(LLMUsage.id).label("requests"),
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= since,
            is_a_call(),
        )
        .group_by(LLMUsage.model_id)
        .order_by(func.count(LLMUsage.id).desc())
        .limit(5)
        .all()
    )

    # Top agents by cost
    top_agents = (
        db.query(
            LLMUsage.agent_id,
            func.count(LLMUsage.id).label("requests"),
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= since,
            is_a_call(),
            LLMUsage.agent_id.isnot(None),
        )
        .group_by(LLMUsage.agent_id)
        .order_by(func.sum(LLMUsage.total_cost).desc())
        .limit(5)
        .all()
    )

    # Resource counts. In a room's turn and a server key's turn, the documents a team limits or a person
    # keeps are not counted (see the docstring).
    agent_count = (
        db.query(func.count(Agent.id))
        .filter(Agent.workspace_id == workspace_id, Agent.status == "active")
        .scalar()
    ) or 0
    doc_count = reachable_by(
        db.query(func.count(Document.id))
        .filter(Document.workspace_id == workspace_id, *documents_a_key_counts()),  # PRD-299: a key's are its own
        None,
    ).scalar() or 0

    return {
        "success": True,
        "period": period,
        "usage": {
            "total_requests": usage.total_requests or 0,
            "total_tokens": usage.total_tokens or 0,
            "total_cost": round(float(usage.total_cost or 0), 6),
        },
        "top_models": [
            {
                "model": r.model_id,
                "requests": r.requests,
                "cost": round(float(r.cost or 0), 6),
            }
            for r in top_models
        ],
        "top_agents": [
            {
                "agent_id": r.agent_id,
                "requests": r.requests,
                "cost": round(float(r.cost or 0), 6),
            }
            for r in top_agents
        ],
        "resources": {
            "agents": agent_count,
            "documents": doc_count,
        },
    }


# What one "how are things going?" answer needs, in one call (F028). Night 1
# answered that question by calling platform_list_tasks six times in a second
# plus a summary, an activity read and a schedule read — seven round trips and
# seven tool results in the prompt for one status line.
BOARD_SNAPSHOT_TASK_LIMIT = 200
# A server key's client reads the snapshot as one reply of a bounded length, and pays for every row of
# it (services/mcp_server/answer_fit.py): a key's call that asks for no limit lists this many.
BOARD_SNAPSHOT_KEY_TASK_LIMIT = 50
BOARD_SNAPSHOT_RECENT = 10
# A ticket in one of these is no longer open: the snapshot lists and counts every other one as open.
BOARD_CLOSED_STATUSES = ("done", "cancelled", "closed")


@with_whats_waiting  # F263: what waits for the owner, as the board's Needs you lists it
@by_ticket_number  # PRD-252 R4: each ticket listed with its number
async def board_snapshot(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Everything a status answer needs, in ONE call.

    Counts by status and priority, the open tickets, what changed recently, and
    what is scheduled — assembled here rather than by the model making six
    calls and stitching them together. Each part is read in its own savepoint:
    a part that fails (a workspace with no scheduled-tasks table) leaves the
    session usable for the rest, Needs you included (F263, night 9b CI). Such a
    part answers [] and is named in ``unavailable``, so an empty list that could
    not be read is never told as "nothing there".
    """
    from core.auth.scopes import TASKS_READ
    from core.security.surface import keyed_turn, visitor_view

    # F155: a widget turn (tasks:read) gets where things stand: the counts and
    # each open or finished ticket's id, title and status. Never who is busiest,
    # the owner's scheduled routines, or anyone's errors. PRD-299 US-103: a server
    # key holding tasks:read reads the board as its REST routes give it; the
    # schedule is not the board's, so no key's turn reads it here.
    visitor = visitor_view(TASKS_READ)
    board = _board_counts(db, workspace_id)
    counts = {"by_status": board.by_status, "by_priority": board.by_priority}
    if not visitor:
        counts["busiest_agents"] = _busiest_agents(db, board.by_agent)

    parts = {
        "open_tasks": _snapshot_part(db, _open_tasks, workspace_id, _snapshot_limit(params), visitor),
        "recently_finished": _snapshot_part(db, _recently_finished, workspace_id),
    }
    if not keyed_turn():
        parts["scheduled"] = _snapshot_part(db, _scheduled, workspace_id)
    unavailable = [name for name, rows in parts.items() if rows is None]
    return {
        "success": True,
        "counts": counts,
        **{name: rows or [] for name, rows in parts.items()},
        "open_task_count": len(parts["open_tasks"] or []),  # how many are listed here
        "open_task_total": _open_total(board.by_status),  # how many are open in all
        **({"unavailable": unavailable} if unavailable else {}),
    }


def _snapshot_limit(params: Dict[str, Any]) -> int:
    """How many open tickets to list: the number asked for, at most ``BOARD_SNAPSHOT_TASK_LIMIT``. With
    none asked for, that many, or ``BOARD_SNAPSHOT_KEY_TASK_LIMIT`` on a server key's turn."""
    from core.security.surface import server_key_turn

    try:
        return max(1, min(int(params.get("limit")), BOARD_SNAPSHOT_TASK_LIMIT))
    except (TypeError, ValueError):
        return BOARD_SNAPSHOT_KEY_TASK_LIMIT if server_key_turn() else BOARD_SNAPSHOT_TASK_LIMIT


def _open_total(by_status: Any) -> int:
    """Every open ticket on the board, from its counts by status: ``open_tasks`` lists the most recently
    updated of them only, so a reader of the list alone could not tell how many there are."""
    counts = by_status if isinstance(by_status, dict) else {}
    return sum(count for status, count in counts.items() if status not in BOARD_CLOSED_STATUSES)


def _snapshot_part(db: Session, read: Any, *args: Any) -> Optional[List[Dict[str, Any]]]:
    """One part of the snapshot, read in a savepoint; None when it can't be read
    (a partial snapshot beats no answer), with the session left usable."""
    try:
        with db.begin_nested():
            return read(db, *args)
    except Exception:  # logged; the snapshot names the part as unavailable and still answers the rest
        logger.exception("[board_snapshot] %s could not be read", read.__name__)
        return None


def _open_tasks(db: Session, workspace_id: UUID, limit: int, visitor: bool) -> List[Dict[str, Any]]:
    from sqlalchemy import bindparam
    from sqlalchemy import text as sa_text

    rows = db.execute(sa_text("""
        SELECT bt.id, bt.title, bt.status, bt.priority, bt.updated_at, a.name AS agent_name
        FROM board_tasks bt
        LEFT JOIN agents a ON a.id = bt.assigned_agent_id
        WHERE bt.workspace_id = :ws
          AND bt.status NOT IN :closed
        ORDER BY bt.updated_at DESC
        LIMIT :limit
    """).bindparams(bindparam("closed", expanding=True)),
        {"ws": str(workspace_id), "limit": limit, "closed": list(BOARD_CLOSED_STATUSES)}).fetchall()
    return [{
        "id": r.id, "title": (r.title or "")[:120], "status": r.status,
        **({} if visitor else {"priority": r.priority, "agent": r.agent_name}),
    } for r in rows]


def _recently_finished(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    from sqlalchemy import text as sa_text

    recent = db.execute(sa_text("""
        SELECT id, title, status, completed_at
        FROM board_tasks
        WHERE workspace_id = :ws AND completed_at IS NOT NULL
        ORDER BY completed_at DESC LIMIT :n
    """), {"ws": str(workspace_id), "n": BOARD_SNAPSHOT_RECENT}).fetchall()
    return [{
        "id": r.id, "title": (r.title or "")[:120], "status": r.status,
        "at": r.completed_at.isoformat() if r.completed_at else None,
    } for r in recent]


def _scheduled(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """What is scheduled. PRD-268 K8: a person's follow-up is theirs alone, never listed here; PRD-289 §5.11: nor
    is a room's task, outside that room's own turn."""
    from sqlalchemy import text as sa_text

    from services.scheduled_task_steps import DELIVER_FOLLOW_UP

    from services.rooms.later_work import kept_rows
    from services.rooms.schedules import records_a_room

    sched = db.execute(sa_text("""
        SELECT id, description, schedule, next_run_at, origin_chat_id, payload
        FROM agent_scheduled_tasks
        WHERE workspace_id = :ws AND status = 'active' AND deliver_as <> :follow_up
        ORDER BY next_run_at NULLS LAST LIMIT :n
    """), {"ws": str(workspace_id), "n": BOARD_SNAPSHOT_RECENT, "follow_up": DELIVER_FOLLOW_UP}).fetchall()
    # PRD-289 §5.11: a room's scheduled task is listed in its own room's turn alone (services.rooms.later_work).
    sched = kept_rows(db, workspace_id, sched, reader_id=None, marked_of=records_a_room)
    return [{
        "id": r.id, "what": (r.description or "")[:100], "schedule": r.schedule,
        "next_run_at": r.next_run_at.isoformat() if r.next_run_at else None,
    } for r in sched]


BUSIEST_AGENTS = 5


class BoardCounts(NamedTuple):
    """How many tickets the board holds: in all, by status, by priority and by the agent they are assigned to."""

    total: int
    by_status: Dict[str, int]
    by_priority: Dict[str, int]
    by_agent: Dict[int, int]


def _board_counts(db: Session, workspace_id: UUID) -> BoardCounts:
    """The workspace's board, counted by the database in one read: no ticket's text is loaded."""
    from core.models.core import BoardTask

    groups = (
        db.query(BoardTask.status, BoardTask.priority, BoardTask.assigned_agent_id, func.count(BoardTask.id))
        .filter(BoardTask.workspace_id == workspace_id)
        .group_by(BoardTask.status, BoardTask.priority, BoardTask.assigned_agent_id)
        .all()
    )
    by_status: Counter = Counter()
    by_priority: Counter = Counter()
    by_agent: Counter = Counter()
    for status, priority, agent_id, count in groups:
        by_status[status] += count
        by_priority[priority] += count
        if agent_id:
            by_agent[agent_id] += count
    return BoardCounts(by_status.total(), dict(by_status), dict(by_priority), dict(by_agent))


def _busiest_agents(db: Session, by_agent: Dict[int, int]) -> List[Dict[str, Any]]:
    """The ``BUSIEST_AGENTS`` agents with the most tickets, by name, the most first."""
    from core.models import Agent

    busiest = sorted(by_agent.items(), key=lambda pair: (-pair[1], pair[0]))[:BUSIEST_AGENTS]
    if not busiest:
        return []
    names = dict(db.query(Agent.id, Agent.name).filter(Agent.id.in_([agent_id for agent_id, _ in busiest])).all())
    return [{"agent": names.get(agent_id, f"Agent {agent_id}"), "task_count": count} for agent_id, count in busiest]


def _failed_now(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """The newest cards whose status is failed now, as ``failed_cards`` lists them; only those rows are loaded."""
    from core.models.core import BoardTask

    newest = (
        db.query(BoardTask)
        .filter(
            BoardTask.workspace_id == workspace_id,
            BoardTask.status == FAILED,
            BoardTask.source_type != MISSION_STEP,
        )
        .order_by(BoardTask.id.desc())
        .limit(LISTED)
        .all()
    )
    return failed_cards(db, workspace_id, newest)


@with_whats_waiting  # F263: what waits for the owner, as the board's Needs you lists it
async def board_summary(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get a summary of the task board: counts, busiest agents, the cards failed now
    (F263: by their status, not by an error they once had)."""
    from core.auth.scopes import TASKS_READ
    from core.security.surface import visitor_view

    board = _board_counts(db, workspace_id)
    counts = {
        "success": True,
        "total_tasks": board.total,
        "by_status": board.by_status,
        "by_priority": board.by_priority,
    }
    if visitor_view(TASKS_READ):
        # F155: a widget turn (tasks:read) gets the counts, never who is busiest
        # or what failed and why. PRD-299 US-103: a server key holding tasks:read
        # reads both, as GET /api/v1/tasks gives it each card's agent and error.
        return counts
    return {
        **counts,
        "busiest_agents": _busiest_agents(db, board.by_agent),
        "failed_tasks": _failed_now(db, workspace_id),
    }
