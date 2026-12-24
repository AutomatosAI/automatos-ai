"""Enhanced analytics handlers — dashboard metrics & performance analytics for agents."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import Date, cast, extract, func
from sqlalchemy.orm import Session

from modules.tools.discovery.analytics_key_reads import agents_named_by_scope, agent_types_by_scope
from modules.tools.discovery.read_bounds import LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX, bounded_whole_number
from modules.tools.discovery.workspace_runs import (
    COMPLETED,
    FAILED,
    RUNNING,
    WAITING,
    RunFigures,
    average_seconds,
    run_figures,
    runs_of,
)
from services.llm_usage.reads import is_a_call

logger = logging.getLogger(__name__)

ERROR_RATE_WARNING = 5  # percent of runs failed at which an error rate reads "warning"
ERROR_RATE_CRITICAL = 10  # and "critical"

# What a caller is told when a read fails; the detail goes to the log.
ANALYTICS_READ_FAILED = "These figures could not be read just now. Try again shortly."

# Where no run has finished there is nothing to measure: the figures are None, and the answer says why.
NO_RUNS = "no_runs"
NO_RUNS_NOTE = "There are no finished runs to measure for these figures. This is not a poor result."


def _utc_now() -> datetime:
    """Now, in the clock the time columns are stored in: UTC, without a zone (``DateTime`` columns)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


async def get_success_rate(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's Mission success rate, with a 7-day trend: the figures the Command Center's card shows
    (``services.mission_stats``, PRD-315 3.2), so an agent and the page say the same."""
    from services.mission_stats import success_card

    try:
        return {"success": True, **success_card(db, workspace_id)}
    except Exception as e:
        logger.error("get_success_rate failed: %s", e, exc_info=True)
        return {"success": False, "error": ANALYTICS_READ_FAILED}


def _run_note(measured: int) -> Dict[str, str]:
    """What an answer adds when it had nothing to measure; nothing when it had."""
    return {} if measured else {"note": NO_RUNS_NOTE}


def _minutes(seconds: Optional[float]) -> Optional[float]:
    return None if seconds is None else round(seconds / 60, 1)


async def get_completion_time(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Average task completion time in minutes with 24h comparison; None where no run was completed."""
    try:
        ever = run_figures(db, workspace_id)
        last_day = run_figures(db, workspace_id, _utc_now() - timedelta(hours=24))
        average, daily = _minutes(ever.average_seconds), _minutes(last_day.average_seconds)
        return {
            "success": True,
            "value": average,
            "daily_average": daily,
            "improvement": None if average is None or daily is None else round(daily - average, 1),
            "unit": "minutes",
            **_run_note(ever.finished),
        }
    except Exception:
        logger.exception("get_completion_time failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


def error_rate_entry(total: int, failed: int) -> Dict[str, Any]:
    """One entry of ``get_error_rates``' answer: ``failed`` of ``total`` runs as a rate, with its status."""
    rate = round((failed / total * 100) if total > 0 else 0, 1)
    status = "good" if rate < ERROR_RATE_WARNING else "warning" if rate < ERROR_RATE_CRITICAL else "critical"
    return {"error_rate": rate, "total_executions": total, "failed_executions": failed, "status": status}


@agent_types_by_scope  # PRD-299: a server key reads the rates by agent type only with agents:read
async def get_error_rates(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Error rate breakdown by agent type."""
    from core.models import Agent

    try:
        days = bounded_whole_number(params.get("days"), LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
        runs = runs_of(workspace_id)
        rows = (
            db.query(Agent.agent_type, func.count(), func.count().filter(runs.c.status == FAILED))
            .select_from(runs)
            .join(Agent, runs.c.agent_id == Agent.id)
            .filter(runs.c.started_at >= _utc_now() - timedelta(days=days))
            .group_by(Agent.agent_type)
            .all()
        )
        error_rates = {agent_type or "unknown": error_rate_entry(total, failed) for agent_type, total, failed in rows}
        return {"success": True, "period_days": days, "error_rates": error_rates, **_run_note(len(error_rates))}
    except Exception:
        logger.exception("get_error_rates failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


async def get_queue_depth(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Real-time queue depth — pending + running tasks."""
    try:
        runs = runs_of(workspace_id)
        waiting = runs.c.status.in_(WAITING)
        last_hour = _utc_now() - timedelta(hours=1)
        pending, high_priority = (
            db.query(
                func.count().filter(runs.c.status.in_((*WAITING, RUNNING))),
                func.count().filter(waiting, runs.c.started_at >= last_hour),
            )
            .select_from(runs)
            .one()
        )
        return {
            "success": True,
            "total_pending": pending,
            "high_priority": high_priority,
            "normal_priority": max(pending - high_priority, 0),
            "trend": "stable",
        }
    except Exception:
        logger.exception("get_queue_depth failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


# The lowest score of each grade, best first, with the colour a page shows it in; anything lower is a D.
EFFICIENCY_GRADES = ((90, "A", "green"), (80, "B", "blue"), (70, "C", "yellow"))
LOWEST_GRADE = ("D", "red")


def _graded(agent_efficiency: float, runs: RunFigures) -> Dict[str, Any]:
    """The composite of agent utilization (60%) and run completion (40%), and its grade; None without a finished run."""
    workflow_efficiency = runs.completion_rate
    breakdown = {
        "agent_efficiency": round(agent_efficiency, 1),
        "workflow_efficiency": None if workflow_efficiency is None else round(workflow_efficiency, 1),
    }
    if workflow_efficiency is None:
        return {"score": None, "grade": None, "color": None, "breakdown": breakdown}
    score = int(round(agent_efficiency * 0.6 + workflow_efficiency * 0.4, 0))
    grade, color = next(((name, shown) for least, name, shown in EFFICIENCY_GRADES if score >= least), LOWEST_GRADE)
    return {"score": score, "grade": grade, "color": color, "breakdown": breakdown}


async def get_efficiency_score(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Composite efficiency score (0-100) with grade, over the last 24 hours' runs."""
    from core.models import Agent

    try:
        total_agents, active_agents = (
            db.query(func.count(Agent.id), func.count(Agent.id).filter(Agent.status == "active"))
            .filter(Agent.workspace_id == workspace_id)
            .one()
        )
        agent_efficiency = (active_agents / total_agents * 100) if total_agents > 0 else 0
        runs = run_figures(db, workspace_id, _utc_now() - timedelta(hours=24))
        return {"success": True, **_graded(agent_efficiency, runs), **_run_note(runs.finished)}
    except Exception:
        logger.exception("get_efficiency_score failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


async def get_cost_per_execution(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Average cost per execution with daily breakdown."""
    from core.models.core import LLMUsage

    try:
        days = bounded_whole_number(params.get("days"), LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
        since = _utc_now() - timedelta(days=days)

        rows = (
            db.query(
                cast(LLMUsage.created_at, Date).label("date"),
                func.sum(LLMUsage.total_cost).label("daily_cost"),
                func.count(func.distinct(LLMUsage.execution_id)).label("unique_executions"),
                func.count(LLMUsage.id).label("total_requests"),
            )
            .filter(
                LLMUsage.workspace_id == workspace_id,
                LLMUsage.created_at >= since,
                is_a_call(),
            )
            .group_by(cast(LLMUsage.created_at, Date))
            .order_by(cast(LLMUsage.created_at, Date))
            .all()
        )

        cost_data = []
        for row in rows:
            daily_cost = float(row.daily_cost or 0)
            execs = max(row.unique_executions or row.total_requests, 1)
            cost_data.append({
                "date": row.date.strftime("%Y-%m-%d") if row.date else "",
                "total_executions": execs,
                "total_cost": round(daily_cost, 4),
                "cost_per_execution": round(daily_cost / execs, 6),
            })

        if cost_data:
            avg_cost = round(sum(d["cost_per_execution"] for d in cost_data) / len(cost_data), 6)
            mid = len(cost_data) // 2
            first_half = sum(d["total_cost"] for d in cost_data[:mid]) if mid > 0 else 0
            second_half = sum(d["total_cost"] for d in cost_data[mid:]) if mid > 0 else 0
            trend = "decreasing" if second_half < first_half else "increasing" if second_half > first_half else "stable"
        else:
            avg_cost = 0
            trend = "stable"

        return {
            "success": True,
            "average_cost_per_execution": avg_cost,
            "monthly_data": cost_data,
            "cost_trend": trend,
            "period_days": days,
        }
    except Exception as e:
        logger.error("get_cost_per_execution failed: %s", e, exc_info=True)
        return {"success": False, "error": ANALYTICS_READ_FAILED}


async def get_peak_hours(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Peak usage hours — 24h activity pattern."""
    from core.models.core import LLMUsage

    try:
        days = bounded_whole_number(params.get("days"), LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
        since = _utc_now() - timedelta(days=days)

        rows = (
            db.query(
                extract("hour", LLMUsage.created_at).label("hour"),
                func.count(LLMUsage.id).label("api_calls"),
                func.count(func.distinct(LLMUsage.agent_id)).label("active_agents"),
            )
            .filter(
                LLMUsage.workspace_id == workspace_id,
                LLMUsage.created_at >= since,
                is_a_call(),
            )
            .group_by(extract("hour", LLMUsage.created_at))
            .all()
        )

        hour_map = {int(r.hour): {"api_calls": r.api_calls, "active_agents": r.active_agents} for r in rows}
        max_calls = max((v["api_calls"] for v in hour_map.values()), default=1) or 1

        hourly_data = []
        for hour in range(24):
            data = hour_map.get(hour, {"api_calls": 0, "active_agents": 0})
            usage_pct = round(data["api_calls"] / max_calls * 100, 1) if max_calls else 0
            category = "peak" if usage_pct > 75 else "medium" if usage_pct > 40 else "low"
            hourly_data.append({
                "hour": hour,
                "usage_percent": usage_pct,
                "api_calls": data["api_calls"],
                "active_agents": data["active_agents"],
                "category": category,
            })

        peak_hours = [h["hour"] for h in hourly_data if h["category"] == "peak"]

        return {
            "success": True,
            "hourly_pattern": hourly_data,
            "peak_hours": peak_hours,
            "peak_period": f"{min(peak_hours)}-{max(peak_hours)}h" if peak_hours else "N/A",
            "period_days": days,
        }
    except Exception as e:
        logger.error("get_peak_hours failed: %s", e, exc_info=True)
        return {"success": False, "error": ANALYTICS_READ_FAILED}


def _failing_runs(runs: RunFigures) -> List[Dict[str, Any]]:
    """The bottleneck of too many failed runs, when there is one."""
    failure_rate = runs.failed / runs.total * 100 if runs.total else 0
    if failure_rate <= 15:
        return []
    return [{
        "type": "execution_failures",
        "severity": "high" if failure_rate > 30 else "medium",
        "current_value": round(failure_rate, 1),
        "threshold": 15,
        "description": f"{round(failure_rate, 1)}% failure rate in last 24h",
        "recommendation": "Review failing agents and their error logs",
        "impact": "Tasks not completing, wasted compute spend",
    }]


def _queue_buildup(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """The bottleneck of too many runs waiting to start, when there is one."""
    runs = runs_of(workspace_id)
    queued = db.query(func.count()).select_from(runs).filter(runs.c.status.in_(WAITING)).scalar() or 0
    if queued <= 10:
        return []
    return [{
        "type": "queue_buildup",
        "severity": "high" if queued > 50 else "medium",
        "current_value": queued,
        "threshold": 10,
        "description": f"{queued} tasks queued/pending",
        "recommendation": "Scale worker capacity or prioritize queue",
        "impact": "Delayed task execution",
    }]


def _slow_runs(runs: RunFigures) -> List[Dict[str, Any]]:
    """The bottleneck of completed runs that took over five minutes on average, when there is one."""
    seconds = runs.average_seconds or 0
    if seconds <= 300:
        return []
    return [{
        "type": "slow_execution",
        "severity": "medium",
        "current_value": round(seconds, 1),
        "threshold": 300,
        "description": f"Average execution time {round(seconds / 60, 1)} min (last 24h)",
        "recommendation": "Check agent model configs and tool response times",
        "impact": "Reduced throughput",
    }]


async def get_bottlenecks(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Detect resource bottlenecks with recommendations, from the runs of the last 24 hours and the queue."""
    try:
        recent = run_figures(db, workspace_id, _utc_now() - timedelta(hours=24))
        bottlenecks = [*_failing_runs(recent), *_queue_buildup(db, workspace_id), *_slow_runs(recent)]
        health = "good" if len(bottlenecks) == 0 else "warning" if len(bottlenecks) < 3 else "critical"
        return {
            "success": True,
            "bottlenecks_detected": len(bottlenecks),
            "bottlenecks": bottlenecks,
            "overall_health": health,
            "last_check": _utc_now().isoformat(),
        }
    except Exception:
        logger.exception("get_bottlenecks failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


def _cost_between(db: Session, workspace_id: UUID, start: datetime, end: datetime) -> float:
    """What the workspace's model calls cost from ``start`` up to ``end``, each call once."""
    from core.models.core import LLMUsage

    return float(
        db.query(func.sum(LLMUsage.total_cost)).filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= start,
            LLMUsage.created_at < end,
            is_a_call(),
        ).scalar() or 0
    )


async def get_predictive_alerts(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Predictive capacity alerts based on DB trends."""
    from core.models import Agent
    from core.models.core import LLMUsage

    try:
        threshold = params.get("threshold", 60)
        alerts = []

        # Agent capacity alert
        active_agents = db.query(func.count(Agent.id)).filter(
            Agent.workspace_id == workspace_id, Agent.status == "active",
        ).scalar() or 0
        total_agents = db.query(func.count(Agent.id)).filter(
            Agent.workspace_id == workspace_id,
        ).scalar() or 0
        utilization = (active_agents / total_agents * 100) if total_agents > 0 else 0

        if utilization > 85:
            alerts.append({
                "type": "agent_capacity",
                "severity": "warning",
                "prediction": "Agent capacity nearing maximum",
                "current_usage": round(utilization, 1),
                "recommended_action": "Deploy additional agents or deactivate unused ones",
                "confidence": 78,
            })

        # API rate trend
        last_hour = _utc_now() - timedelta(hours=1)
        hourly_requests = db.query(func.count(LLMUsage.id)).filter(
            LLMUsage.workspace_id == workspace_id,
            LLMUsage.created_at >= last_hour,
            is_a_call(),
        ).scalar() or 0

        if hourly_requests > 1000:
            alerts.append({
                "type": "api_rate_limit",
                "severity": "medium",
                "prediction": "API rate limit may be exceeded during peak hours",
                "current_usage": hourly_requests,
                "recommended_action": "Implement request throttling or stagger agent schedules",
                "confidence": 65,
            })

        # Cost trend alert — compare last 7d vs prior 7d
        now = _utc_now()
        seven_days = now - timedelta(days=7)
        recent_cost = _cost_between(db, workspace_id, seven_days, now)
        prior_cost = _cost_between(db, workspace_id, now - timedelta(days=14), seven_days)

        if prior_cost > 0 and recent_cost > prior_cost * 1.5:
            pct_increase = round((recent_cost - prior_cost) / prior_cost * 100, 0)
            alerts.append({
                "type": "cost_spike",
                "severity": "warning",
                "prediction": f"Costs up {pct_increase}% week-over-week (${round(recent_cost, 2)} vs ${round(prior_cost, 2)})",
                "current_usage": round(recent_cost, 2),
                "recommended_action": "Review top-spending agents and model choices",
                "confidence": 90,
            })

        # Filter by confidence threshold
        alerts = [a for a in alerts if a["confidence"] >= threshold]

        return {
            "success": True,
            "predictive_alerts": alerts,
            "alerts_count": len(alerts),
            "forecast_period": "7 days",
            "confidence_threshold": threshold,
        }
    except Exception as e:
        logger.error("get_predictive_alerts failed: %s", e, exc_info=True)
        return {"success": False, "error": ANALYTICS_READ_FAILED}


# platform_get_agent_ranking: what it ranks by, and how many agents it lists.
BY_RESPONSE_TIME = "avg_response_time"
RANKING_METRICS = ("performance_score", "success_rate", BY_RESPONSE_TIME, "tasks_completed")
RANKING_LIMIT_DEFAULT = 20
RANKING_LIMIT_MAX = 100
UNKNOWN_RANKING_METRIC = f"metric must be one of: {', '.join(RANKING_METRICS)}."


def _ranking_rows(db: Session, workspace_id: UUID) -> list:
    """Each active agent of the workspace with its runs' count, completed and failed counts and average run
    time, in one grouped query (an agent with no runs has a count of 0)."""
    from core.models import Agent

    runs = runs_of(workspace_id)
    return (
        db.query(
            Agent.id, Agent.name, Agent.agent_type,
            func.count(runs.c.agent_id).label("total"),
            func.count(runs.c.agent_id).filter(runs.c.status == COMPLETED).label("completed"),
            func.count(runs.c.agent_id).filter(runs.c.status == FAILED).label("failed"),
            average_seconds(runs).label("avg_sec"),
        )
        .outerjoin(runs, runs.c.agent_id == Agent.id)
        .filter(Agent.workspace_id == workspace_id, Agent.status == "active")
        .group_by(Agent.id, Agent.name, Agent.agent_type)
        .all()
    )


def _ranking_entry(row: Any) -> Dict[str, Any]:
    """One agent's figures and composite score, from its row of ``_ranking_rows``. The success rate is of its
    finished runs, None while none has finished."""
    runs = RunFigures(row.total, row.completed, row.failed, row.avg_sec)
    success_rate = None if runs.completion_rate is None else round(runs.completion_rate, 1)
    avg_response_time = round(float(runs.average_seconds or 0), 2)
    speed_score = max(0, 100 - avg_response_time * 10)
    volume_score = min(100, runs.total / 5)
    score = round((success_rate or 0) * 0.5 + speed_score * 0.3 + volume_score * 0.2, 1)
    return {
        "agent_id": row.id,
        "name": row.name,
        "agent_type": row.agent_type,
        "performance_score": score,
        "success_rate": success_rate,
        "avg_response_time": avg_response_time,
        "tasks_completed": runs.completed,
        "rank": 0,
    }


def _ranked(rows: list, metric: str) -> List[Dict[str, Any]]:
    """The agents' figures, best first by ``metric``, each with its rank.

    The highest value is best, except for the response time: there the quickest agent is. An agent the metric says
    nothing of (no completed run has no response time, no finished run no success rate) comes last.
    """
    def place(pair: tuple) -> tuple:
        row, entry = pair
        if metric == BY_RESPONSE_TIME:
            return row.avg_sec is None, row.avg_sec or 0
        return entry[metric] is None, -(entry[metric] or 0)

    ordered = sorted(((row, _ranking_entry(row)) for row in rows), key=place)
    return [{**entry, "rank": i + 1} for i, (_, entry) in enumerate(ordered)]


@agents_named_by_scope  # PRD-299: a server key reads an agent's name and type only with agents:read
async def get_agent_ranking(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Agent performance ranking — composite score. With no finished run at all, no one is scored or named best."""
    metric = params.get("metric") or "performance_score"
    if metric not in RANKING_METRICS:
        return {"success": False, "error": UNKNOWN_RANKING_METRIC}
    limit = bounded_whole_number(params.get("limit"), RANKING_LIMIT_DEFAULT, RANKING_LIMIT_MAX)

    try:
        rankings = _ranked(_ranking_rows(db, workspace_id), metric)
        finished = sum(entry["success_rate"] is not None for entry in rankings)  # agents with a finished run
        average = round(sum(a["performance_score"] for a in rankings) / len(rankings), 1) if finished else None
        if not finished:
            rankings = [{**entry, "performance_score": None} for entry in rankings]
        return {
            "success": True,
            "agent_rankings": rankings[:limit],
            "total_agents": len(rankings),
            "top_performer": rankings[0] if finished else None,
            "average_score": average,
            "ranked_by": metric,
            **_run_note(finished),
        }
    except Exception:
        logger.exception("get_agent_ranking failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}


# The targets of platform_get_sla_compliance, and the least compliance each status needs, best first.
COMPLETION_TARGET = 95.0  # percent of finished runs that completed
RESPONSE_TARGET = 120.0  # seconds a completed run takes on average
SLA_STATUSES = ((95, "excellent", "green"), (85, "good", "blue"), (75, "warning", "yellow"))
LOWEST_SLA_STATUS = ("critical", "red")


def _completion_sla(runs: RunFigures) -> Dict[str, Any]:
    """How the share of finished runs that completed compares with its target; None where none has finished."""
    measured: Dict[str, Any] = {"current_rate": None, "compliance_rate": None, "status": NO_RUNS}
    if runs.completion_rate is not None:
        rate = round(runs.completion_rate, 1)
        measured = {
            "current_rate": rate,
            "compliance_rate": round(min(rate / COMPLETION_TARGET * 100, 100), 1),
            "status": "excellent" if rate >= 95 else "good" if rate >= 85 else "warning",
        }
    return {"sla_target": COMPLETION_TARGET, **measured, "failed_tasks": runs.failed}


def _response_sla(runs: RunFigures) -> Dict[str, Any]:
    """How the average time of a completed run compares with its target; None where none was completed."""
    measured: Dict[str, Any] = {"current_average": None, "compliance_rate": None, "status": NO_RUNS}
    if runs.average_seconds is not None:
        average = round(runs.average_seconds, 2)
        measured = {
            "current_average": average,
            "compliance_rate": round(min(RESPONSE_TARGET / max(average, 0.01) * 100, 100), 1),
            "status": "good" if average <= RESPONSE_TARGET else "warning",
        }
    return {"sla_target": RESPONSE_TARGET, **measured}


def _overall_sla(metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The average compliance of the metrics that could be measured, and its status; None when none could."""
    rates = [m["compliance_rate"] for m in metrics.values() if m["compliance_rate"] is not None]
    if not rates:
        return {"overall_compliance": None, "overall_status": NO_RUNS, "status_color": None}
    overall = round(sum(rates) / len(rates), 1)
    status, color = next(((name, shown) for least, name, shown in SLA_STATUSES if overall >= least), LOWEST_SLA_STATUS)
    return {"overall_compliance": overall, "overall_status": status, "status_color": color}


async def get_sla_compliance(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """SLA compliance — task completion + response time vs targets."""
    try:
        days = bounded_whole_number(params.get("days"), LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX)
        runs = run_figures(db, workspace_id, _utc_now() - timedelta(days=days))
        metrics = {"task_completion": _completion_sla(runs), "response_time": _response_sla(runs)}
        return {
            "success": True,
            **_overall_sla(metrics),
            "sla_metrics": metrics,
            "reporting_period": f"Last {days} days",
            **_run_note(runs.finished),
        }
    except Exception:
        logger.exception("get_sla_compliance failed")
        return {"success": False, "error": ANALYTICS_READ_FAILED}
