"""A workspace's Mission numbers for a period (moved out of api/missions.py, PRD-82B US-004).

``GET /api/missions/stats`` and ``platform_get_mission_stats`` (PRD-299 wave 4) both call ``mission_stats``:
how many Missions the workspace made in the period, the share of finished ones that completed, the average
duration of a completed one, the average tokens and steps per Mission, the five agents with the most verified
steps, and the most common failure-reason codes of its failed steps. Every count is over one workspace.

``mission_counts`` is the one Mission count and success rate (PRD-315 3.2), read by Assignments, Analytics and the
Command Center:

- a Mission is one ``orchestration_runs`` row; a Playbook run and a legacy workflow run are counted apart;
- success is ``completed``, over the finished ones (``TERMINAL_RUN_STATES``: completed, failed, cancelled);
- one that is pending, planning, waiting for a person, running, verifying or paused is in the count and not in
  the rate.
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
TREND_DAYS = 7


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


def _made_since(days: Optional[int]) -> list:
    """The filter for Missions made in the last ``days``; none for all of them."""
    return [] if days is None else [OrchestrationRun.created_at >= datetime.now(timezone.utc) - timedelta(days=days)]


def mission_counts(db: Session, workspace_id: Any, days: Optional[int] = None) -> Dict[str, Any]:
    """How many Missions the workspace made (in the last ``days``, or ever), how many of those finished and
    completed, and the success rate from 0 to 1 (completed over finished; 0 when none has finished)."""
    base_filter = [OrchestrationRun.workspace_id == workspace_id, *_made_since(days)]
    completed = _count_runs(db, base_filter, OrchestrationRun.state == RunState.COMPLETED.value)
    finished = _count_runs(db, base_filter,
                           OrchestrationRun.state.in_([state.value for state in TERMINAL_RUN_STATES]))
    return {
        "total_missions": _count_runs(db, base_filter),
        "completed_missions": completed,
        "finished_missions": finished,
        "success_rate": round(completed / finished, RATE_DECIMALS) if finished > 0 else 0.0,
    }


def success_card(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """The Mission success rate in percent since the start, the counts behind it, and ``trend``: that rate less the
    rate of the last ``TREND_DAYS``. The Command Center's card and ``platform_get_success_rate`` both read it."""
    ever = mission_counts(db, workspace_id)
    recent = mission_counts(db, workspace_id, days=TREND_DAYS)
    value = ever["success_rate"] * 100
    return {
        "value": round(value, 1),
        "trend": round(value - recent["success_rate"] * 100, 1),
        "total_executions": ever["total_missions"],
        "successful_executions": ever["completed_missions"],
        "finished_executions": ever["finished_missions"],
    }


def _summary(db: Session, workspace_id: Any, days: Optional[int]) -> Dict[str, Any]:
    """The headline numbers: the counts and success rate, average duration, tokens and steps."""
    base_filter = [OrchestrationRun.workspace_id == workspace_id, *_made_since(days)]
    counts = mission_counts(db, workspace_id, days)
    total = counts["total_missions"]
    minutes, tokens = _averages(db, base_filter)
    steps = (db.query(func.count(OrchestrationTask.id))
             .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
             .filter(*base_filter).scalar()) or 0
    return {
        **counts,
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
    task_filter = [OrchestrationRun.workspace_id == workspace_id]
    if days is not None:
        task_filter.append(OrchestrationTask.created_at >= datetime.now(timezone.utc) - timedelta(days=days))
    return {**_summary(db, workspace_id, days), "top_agents": _top_agents(db, task_filter),
            "common_failure_reasons": _failures(db, task_filter), "period": period}


__all__ = ["DEFAULT_PERIOD", "PERIOD_DAYS", "mission_counts", "mission_stats", "period_or_default", "success_card"]
