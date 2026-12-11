"""A workspace's Mission numbers for a period (moved out of api/missions.py, PRD-82B US-004).

``GET /api/missions/stats`` and ``platform_get_mission_stats`` (PRD-299 wave 4) both call ``mission_stats``:
how many Missions the workspace made in the period, the share of finished ones that completed, the average
duration of a completed one, the average tokens and steps per Mission, the five agents with the most verified
steps, and the most common failure-reason codes of its failed steps. Every count is over one workspace.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.core import Agent
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import TERMINAL_RUN_STATES, RunState, TaskState

PERIOD_DAYS: Dict[str, Optional[int]] = {"7d": 7, "30d": 30, "90d": 90, "all": None}
DEFAULT_PERIOD = "30d"
TOP_AGENTS = 5
TOP_FAILURES = 10
SECONDS_PER_MINUTE = 60.0
SHOWN_DECIMALS = 2
RATE_DECIMALS = 4


def period_or_default(period: Any) -> str:
    """``period`` when it is one of ``PERIOD_DAYS``; ``DEFAULT_PERIOD`` for anything else."""
    return period if isinstance(period, str) and period in PERIOD_DAYS else DEFAULT_PERIOD


def _averages(db: Session, base_filter: list) -> Tuple[Optional[float], float]:
    """(average minutes a completed Mission took, average tokens per Mission)."""
    seconds = (
        db.query(func.avg(func.extract("epoch", OrchestrationRun.completed_at)
                          - func.extract("epoch", OrchestrationRun.started_at)))
        .filter(*base_filter, OrchestrationRun.state == RunState.COMPLETED.value,
                OrchestrationRun.started_at.isnot(None), OrchestrationRun.completed_at.isnot(None))
        .scalar()
    )
    minutes = round(float(seconds) / SECONDS_PER_MINUTE, SHOWN_DECIMALS) if seconds else None
    tokens = db.query(func.avg(OrchestrationRun.tokens_used)).filter(*base_filter).scalar()
    return minutes, (round(float(tokens), SHOWN_DECIMALS) if tokens else 0.0)


def _count_runs(db: Session, base_filter: list, *extra: Any) -> int:
    return db.query(func.count(OrchestrationRun.id)).filter(*base_filter, *extra).scalar() or 0


def _summary(db: Session, base_filter: list) -> Dict[str, Any]:
    """The headline numbers: totals, success rate, average duration, tokens and steps."""
    total = _count_runs(db, base_filter)
    completed = _count_runs(db, base_filter, OrchestrationRun.state == RunState.COMPLETED.value)
    finished = _count_runs(db, base_filter,
                           OrchestrationRun.state.in_([state.value for state in TERMINAL_RUN_STATES]))
    minutes, tokens = _averages(db, base_filter)
    steps = (db.query(func.count(OrchestrationTask.id))
             .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
             .filter(*base_filter).scalar()) or 0
    return {
        "total_missions": total,
        "success_rate": round(completed / finished, RATE_DECIMALS) if finished > 0 else 0.0,
        "avg_duration_minutes": minutes,
        "avg_tokens_used": tokens,
        "avg_tasks_per_mission": round(steps / total, SHOWN_DECIMALS) if total > 0 else 0.0,
    }


def _top_agents(db: Session, task_filter: list) -> List[Dict[str, Any]]:
    """The agents with the most verified steps: id, name, steps verified, average tokens per step."""
    rows = (
        db.query(OrchestrationTask.assigned_agent_id, Agent.name,
                 func.count(OrchestrationTask.id).label("tasks_completed"),
                 func.avg(OrchestrationTask.tokens_used).label("avg_tokens"))
        .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
        .join(Agent, OrchestrationTask.assigned_agent_id == Agent.id)
        .filter(*task_filter, OrchestrationTask.state == TaskState.VERIFIED.value,
                OrchestrationTask.assigned_agent_id.isnot(None))
        .group_by(OrchestrationTask.assigned_agent_id, Agent.name)
        .order_by(func.count(OrchestrationTask.id).desc())
        .limit(TOP_AGENTS)
        .all()
    )
    return [{"agent_id": row[0], "agent_name": row[1], "tasks_completed": row[2],
             "avg_tokens_per_task": round(float(row[3] or 0), SHOWN_DECIMALS)} for row in rows]


def _failures(db: Session, task_filter: list) -> Dict[str, int]:
    """The most common failure-reason codes of failed steps, with their counts."""
    rows = (
        db.query(OrchestrationTask.failure_reason_code, func.count(OrchestrationTask.id))
        .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
        .filter(*task_filter, OrchestrationTask.state == TaskState.FAILED.value,
                OrchestrationTask.failure_reason_code.isnot(None))
        .group_by(OrchestrationTask.failure_reason_code)
        .order_by(func.count(OrchestrationTask.id).desc())
        .limit(TOP_FAILURES)
        .all()
    )
    return {row[0]: row[1] for row in rows}


def mission_stats(db: Session, workspace_id: Any, period: str) -> Dict[str, Any]:
    """The workspace's Mission numbers for ``period`` (one of ``PERIOD_DAYS``; anything else reads as
    ``DEFAULT_PERIOD``), as ``MissionStatsResponse`` holds them."""
    period = period_or_default(period)
    days = PERIOD_DAYS[period]
    base_filter = [OrchestrationRun.workspace_id == workspace_id]
    task_filter = [OrchestrationRun.workspace_id == workspace_id]
    if days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        base_filter.append(OrchestrationRun.created_at >= cutoff)
        task_filter.append(OrchestrationTask.created_at >= cutoff)
    return {**_summary(db, base_filter), "top_agents": _top_agents(db, task_filter),
            "common_failure_reasons": _failures(db, task_filter), "period": period}


__all__ = ["DEFAULT_PERIOD", "PERIOD_DAYS", "mission_stats", "period_or_default"]
