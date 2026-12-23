"""
KPI API — Command Centre Dashboard Widgets
============================================

6 endpoints returning pre-aggregated KPI data for frontend widgets and the Costs
page, and the operator's read of the daily spend limit (``/daily-spend``, system
admin only). All workspace-scoped via hybrid auth and gated by require_workspace_admin.

PRD-307 Wave 3: a read that fails is answered 500 with one fixed sentence and logged,
never as an empty list or $0. A person reading $0 believes nothing was spent.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, extract, cast, Date
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.super_admin import require_system_admin
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import get_db
from core.models import Agent
from core.models.core import LLMUsage, BoardTask
from core.models.orchestration import OrchestrationRun
from core.models.orchestration_enums import StateType
from services import daily_spend_guard
from services.llm_usage.reads import per_call_rows
from services.llm_usage.shapes import RoiSummary
from services.llm_usage.work_cost import work_cost

logger = logging.getLogger(__name__)

# PRD-143 S7 locked this router to super-admin; every endpoint here is a
# read-only GET filtered by ctx.workspace_id (Command Centre dashboard widgets,
# incl. the default-visible Cost Tracker). Relax to require_workspace_admin
# (matching api/analytics_real.py ws_router and api/llm_analytics.py router) so
# workspace owners/admins across Clerk, Enterprise OIDC session, and paired
# device lanes read their own workspace's KPIs while plain members and API-key
# principals remain 403. Super-admins pass unconditionally.
router = APIRouter(
    prefix="/api/kpi",
    tags=["kpi"],
    dependencies=[Depends(require_workspace_admin)],
)

PERIOD_DAYS = {"1d": 1, "7d": 7, "30d": 30, "90d": 90}


def _parse_period(period: str) -> int:
    return PERIOD_DAYS.get(period, 30)


def _utc_days_ago(days: int) -> datetime:
    """``days`` ago in naive UTC, as ``llm_usage.created_at`` is stored."""
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)


# ── Cost Tracker ─────────────────────────────────────────────

COST_TRACKER_NOT_LOADED = "The cost figures could not be loaded. Try again shortly."


def _cost_of(rows) -> float:
    """What these ``llm_usage`` rows cost together."""
    return float(rows.with_entities(func.sum(LLMUsage.total_cost)).scalar() or 0)


def _get_cost_tracker_daily_trend(db, ctx, since):
    """Per-day spend since `since`."""
    # Daily trend
    daily_rows = (
        per_call_rows(db, ctx.workspace_id, since)
        .with_entities(
            cast(LLMUsage.created_at, Date).label("date"),
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .group_by(cast(LLMUsage.created_at, Date))
        .order_by(cast(LLMUsage.created_at, Date))
        .all()
    )

    daily_trend = [
        {"date": r.date.strftime("%Y-%m-%d"), "cost": round(float(r.cost or 0), 4)}
        for r in daily_rows
    ]
    return daily_trend


def _get_cost_tracker_top_agents(db, ctx, since):
    """Top 3 agents by spend since `since` (deleted agents keep their stamped name)."""
    # Top 3 agents by cost
    # F049: a deleted agent's spend still counts, under the name stamped on
    # its rows when it was deleted (an inner join used to drop it entirely).
    spender = func.coalesce(
        Agent.name, LLMUsage.agent_name, func.concat("Agent #", LLMUsage.agent_id)
    ).label("name")
    top_agents_rows = (
        per_call_rows(db, ctx.workspace_id, since)
        .outerjoin(Agent, LLMUsage.agent_id == Agent.id)
        .filter(LLMUsage.agent_id.isnot(None))
        .with_entities(
            spender,
            func.sum(LLMUsage.total_cost).label("cost"),
        )
        .group_by(spender)
        .order_by(func.sum(LLMUsage.total_cost).desc())
        .limit(3)
        .all()
    )

    top_agents = [
        {"name": r.name, "cost": round(float(r.cost or 0), 4)} for r in top_agents_rows
    ]
    return top_agents


@router.get("/cost-tracker")
def get_cost_tracker(
    period: str = Query("30d", regex="^(1d|7d|30d|90d)$"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Period spend, daily trend, top 3 agents by cost.

    Every figure sums the rows the Costs page sums (``per_call_rows``): the OpenRouter
    activity sync's copies are left out, or each of those dollars would count twice.
    """
    try:
        days = _parse_period(period)
        since = _utc_days_ago(days)

        # Total spend
        total_cost = _cost_of(per_call_rows(db, ctx.workspace_id, since))

        daily_trend = _get_cost_tracker_daily_trend(db, ctx, since)

        top_agents = _get_cost_tracker_top_agents(db, ctx, since)

        # Period-over-period change
        prev_since = since - timedelta(days=days)
        prev_cost = _cost_of(
            per_call_rows(db, ctx.workspace_id, prev_since).filter(LLMUsage.created_at < since)
        )

        change_pct = (
            round((total_cost - prev_cost) / prev_cost * 100, 1) if prev_cost > 0 else 0
        )

        return {
            "total_cost": round(total_cost, 4),
            "change_pct": change_pct,
            "daily_trend": daily_trend,
            "top_agents": top_agents,
            "period": period,
        }

    except Exception as exc:
        logger.exception("KPI cost-tracker failed")
        raise HTTPException(status_code=500, detail=COST_TRACKER_NOT_LOADED) from exc


# ── What the work cost (PRD-307 Wave 3) ──────────────────────

ROI_SUMMARY_NOT_LOADED = "What the work cost could not be loaded. Try again shortly."


@router.get("/roi-summary", response_model=RoiSummary)
def get_roi_summary(
    period: str = Query("30d", regex="^(1d|7d|30d|90d)$"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> RoiSummary:
    """What the workspace's work cost over ``period`` and what came of it: the cost of one finished
    task, Mission and Playbook run, each Playbook's cost, and the spend on work that failed
    (``services.llm_usage.work_cost``)."""
    try:
        cost = work_cost(db, ctx.workspace_id, _utc_days_ago(_parse_period(period)))
    except Exception as exc:
        logger.exception("KPI roi-summary failed")
        raise HTTPException(status_code=500, detail=ROI_SUMMARY_NOT_LOADED) from exc
    return RoiSummary(period=period, **cost.model_dump())


# ── Daily spend limit (PRD-293 US-110) ───────────────────────


@router.get("/daily-spend", dependencies=[Depends(require_system_admin)])
def get_daily_spend(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The daily spend limit, for the operator (a system admin, on top of the router's gate).

    ``limit_usd`` is the limit in force, or null when there is none; ``limit_source`` is where it
    comes from (``setting``, ``environment``) or null. ``spent_today_usd`` is this workspace's
    spend so far in the current spend day, which runs from ``spend_day_started_at`` to
    ``spend_day_ends_at`` (UTC).
    """
    today = daily_spend_guard.spend_today(db, ctx.workspace_id)
    has_limit = today.limit.usd > daily_spend_guard.NO_CEILING
    return {
        "limit_usd": round(today.limit.usd, 2) if has_limit else None,
        "limit_source": today.limit.source,
        "spent_today_usd": round(today.spent_usd, 4),
        "spend_day_started_at": today.since.isoformat(),
        "spend_day_ends_at": today.ends.isoformat(),
    }


# ── Agent Performance ────────────────────────────────────────

AGENT_PERFORMANCE_NOT_LOADED = "The agents' results could not be loaded. Try again shortly."


def _get_agent_performance_rows(db, ctx, since):
    """Per-agent task totals, done counts and average completion seconds since `since`."""
    rows = (
        db.query(
            BoardTask.assigned_agent_id,
            Agent.name,
            func.count(BoardTask.id).label("total"),
            func.count(BoardTask.id).filter(BoardTask.status == "done").label("done"),
            func.avg(
                extract("epoch", BoardTask.completed_at)
                - extract("epoch", BoardTask.started_at)
            ).filter(
                BoardTask.status == "done",
                BoardTask.completed_at.isnot(None),
                BoardTask.started_at.isnot(None),
            ).label("avg_sec"),
        )
        .join(Agent, BoardTask.assigned_agent_id == Agent.id)
        .filter(
            BoardTask.workspace_id == ctx.workspace_id,
            BoardTask.assigned_agent_id.isnot(None),
            BoardTask.created_at >= since,
        )
        .group_by(BoardTask.assigned_agent_id, Agent.name)
        .all()
    )
    return rows


@router.get("/agent-performance")
def get_agent_performance(
    period: str = Query("30d", regex="^(1d|7d|30d|90d)$"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Per-agent success rate, avg completion time, tasks done.

    Sources: BoardTask (agent task board) for task counts + completion times.
    """
    try:
        days = _parse_period(period)
        since = datetime.now() - timedelta(days=days)

        rows = _get_agent_performance_rows(db, ctx, since)

        results = []
        for r in rows:
            total = r.total or 0
            if total == 0:
                continue
            done = r.done or 0
            success_rate = round(done / total * 100, 1)
            results.append({
                "agent_id": r.assigned_agent_id,
                "name": r.name,
                "success_rate": success_rate,
                "tasks_completed": done,
                "tasks_total": total,
                "avg_completion_seconds": round(float(r.avg_sec or 0), 1),
            })

        results.sort(key=lambda x: x["success_rate"], reverse=True)

        return {"agents": results, "total_agents": len(results), "period": period}

    except Exception as exc:
        logger.exception("KPI agent-performance failed")
        raise HTTPException(status_code=500, detail=AGENT_PERFORMANCE_NOT_LOADED) from exc


# ── Playbook Metrics ─────────────────────────────────────────

PLAYBOOK_METRICS_NOT_LOADED = "The Playbook runs could not be loaded. Try again shortly."


@router.get("/playbook-metrics")
def get_playbook_metrics(
    period: str = Query("30d", regex="^(1d|7d|30d|90d)$"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Playbook/recipe runs, success %, avg duration.

    Sources: RecipeExecution (recipe_executions table) joined with
    WorkflowTemplate (workflow_recipes table) for names.
    """
    try:
        days = _parse_period(period)
        since = datetime.now() - timedelta(days=days)

        from services.playbook_stats import runs_by_playbook

        playbooks = runs_by_playbook(db, ctx.workspace_id, since)

        return {"playbooks": playbooks, "total": len(playbooks), "period": period}

    except Exception as exc:
        logger.exception("KPI playbook-metrics failed")
        # A failure is never a silent "no runs": the widget and a dashboard feed show it as not loaded.
        raise HTTPException(status_code=500, detail=PLAYBOOK_METRICS_NOT_LOADED) from exc


# ── Approval Gates ───────────────────────────────────────────

APPROVAL_GATES_NOT_LOADED = "The approvals could not be loaded. Try again shortly."


def _get_approval_gates_recent(db, ctx, since):
    """Most recent runs that moved past approval since `since`."""
    # Recently approved/rejected (completed or failed after awaiting)
    completed_runs = (
        db.query(OrchestrationRun)
        .filter(
            OrchestrationRun.workspace_id == ctx.workspace_id,
            OrchestrationRun.state.in_(["running", "completed", "failed", "cancelled"]),
            OrchestrationRun.updated_at >= since,
        )
        .order_by(OrchestrationRun.updated_at.desc())
        .limit(10)
        .all()
    )
    return completed_runs


def _get_approval_gates_avg_seconds(db, ctx, since):
    """Average seconds from creation to start (proxy for approval time)."""
    # Avg time from creation to started (proxy for approval time)
    avg_approval_sec = (
        db.query(
            func.avg(
                extract("epoch", OrchestrationRun.started_at)
                - extract("epoch", OrchestrationRun.created_at)
            )
        )
        .filter(
            OrchestrationRun.workspace_id == ctx.workspace_id,
            OrchestrationRun.started_at.isnot(None),
            OrchestrationRun.created_at >= since,
        )
        .scalar()
        or 0
    )
    return avg_approval_sec


@router.get("/approval-gates")
def get_approval_gates(
    period: str = Query("30d", regex="^(1d|7d|30d|90d)$"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Pending approvals, avg time-to-approve, recent decisions."""
    try:
        days = _parse_period(period)
        since = datetime.now() - timedelta(days=days)

        # Currently awaiting approval
        pending = (
            db.query(OrchestrationRun)
            .filter(
                OrchestrationRun.workspace_id == ctx.workspace_id,
                OrchestrationRun.state == "awaiting_approval",
            )
            .all()
        )

        pending_missions = [
            {
                "id": str(r.id),
                "goal": (r.goal[:100] if r.goal else ""),
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "waiting_since": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in pending
        ]

        completed_runs = _get_approval_gates_recent(db, ctx, since)

        avg_approval_sec = _get_approval_gates_avg_seconds(db, ctx, since)

        return {
            "pending_count": len(pending),
            "pending_missions": pending_missions,
            "avg_approval_seconds": round(float(avg_approval_sec), 1),
            "recent_count": len(completed_runs),
            "period": period,
        }

    except Exception as exc:
        logger.exception("KPI approval-gates failed")
        raise HTTPException(status_code=500, detail=APPROVAL_GATES_NOT_LOADED) from exc


# ── Decisions Needed (Wave 5) ────────────────────────────────


DECISIONS_NOT_LOADED = "The decisions waiting for you could not be loaded. Try again shortly."


def _get_decisions_needed_reports(db, ctx, limit):
    """Unacknowledged reports that require approval, oldest first."""
    from sqlalchemy import text
    
    # 1. Reports requiring approval that haven't been acknowledged.
    report_rows = db.execute(
        text(
            """
            SELECT id::text, title, summary, status,
                   agent_name, created_at, requires_approval
              FROM agent_reports
             WHERE workspace_id = :ws
               AND requires_approval = TRUE
               AND acknowledged_at IS NULL
          ORDER BY created_at ASC
             LIMIT :limit
            """
        ),
        {"ws": str(ctx.workspace_id), "limit": limit},
    ).fetchall()

    reports = [
        {
            "kind": "report",
            "id": r.id,
            "title": r.title,
            "summary": r.summary,
            "status": r.status,
            "escalation_level": None,
            "agent_name": r.agent_name,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in report_rows
    ]
    return reports


def _get_decisions_needed_missions(db, ctx, limit):
    """Orchestration runs in a blocked state, most recently updated first."""
    # 2. Missions blocked / awaiting human review.
    run_rows = (
        db.query(OrchestrationRun)
        .filter(
            OrchestrationRun.workspace_id == ctx.workspace_id,
            # F207: state_type is stored lowercase; "BLOCKED" matched no mission, ever.
            OrchestrationRun.state_type == StateType.BLOCKED.value,
        )
        .order_by(OrchestrationRun.updated_at.desc())
        .limit(limit)
        .all()
    )

    missions = [
        {
            "kind": "mission",
            "id": str(r.id),
            "title": (r.goal[:120] if r.goal else "(no goal)"),
            "summary": r.stop_detail or r.stop_reason or "blocked",
            "status": r.state,
            "escalation_level": None,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in run_rows
    ]
    return missions


@router.get("/decisions-needed")
def get_decisions_needed(
    limit: int = Query(10, ge=1, le=50),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Aggregate things that need Gerard's call but aren't already on the kanban.

    Specifically: reports flagged ``requires_approval=True`` and not yet
    acknowledged, plus orchestration runs in a BLOCKED state, oldest first.
    F207: nothing writes an escalation level, and agent_reports has no such
    column on a DB built from the models (c1 lost it too), so reading it made
    this whole list come back empty. Items still carry ``escalation_level: null``.
    And a blocked mission is ``state_type='blocked'`` (the enum's value, not 'BLOCKED').

    Tasks themselves (priority urgent/high) are intentionally excluded —
    the kanban already surfaces those. Approval gates have their own widget.
    """
    try:
        reports = _get_decisions_needed_reports(db, ctx, limit)

        missions = _get_decisions_needed_missions(db, ctx, limit)

        merged = reports + missions
        merged.sort(key=lambda item: item.get("created_at") or "")
        # Trim before counting — sub-queries each LIMIT independently, so
        # raw counts could double up. The widget's "total" must match the
        # number of rows it actually shows.
        items = merged[:limit]
        reports_in_items = sum(1 for i in items if i["kind"] == "report")
        missions_in_items = sum(1 for i in items if i["kind"] == "mission")

        return {
            "total": len(items),
            "reports_count": reports_in_items,
            "missions_count": missions_in_items,
            "items": items,
        }

    except Exception as e:
        logger.error("KPI decisions-needed failed: %s", e, exc_info=True)
        # F207: a failure is never a silent "nothing needs you".
        return {
            "total": 0,
            "reports_count": 0,
            "missions_count": 0,
            "items": [],
            "error": DECISIONS_NOT_LOADED,
        }
