"""How one agent has done on Missions: ``GET /api/agents/{id}/mission-history`` and
``platform_get_agent_mission_history``.

One function, ``mission_history``, read by the route (with the route's 10 latest steps) and by the action, so
both give the same figures: the Mission steps the agent completed (verified), the average tokens of a completed
step, the failure rate over its finished steps, and its latest steps with each Mission's goal (its first 100
characters) and state. Every query is held to the workspace's Missions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from sqlalchemy import func
from sqlalchemy.orm import Session

RECENT_DEFAULT = 10
GOAL_CHARS = 100


def _tasks_of(db: Session, workspace_id: Any, agent_id: int) -> Any:
    """The agent's Mission steps in the workspace, as a query."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    return (
        db.query(OrchestrationTask)
        .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
        .filter(OrchestrationRun.workspace_id == workspace_id, OrchestrationTask.assigned_agent_id == agent_id)
    )


def stats(db: Session, workspace_id: Any, agent_id: int) -> Tuple[int, float, float]:
    """(steps completed, average tokens of a completed step, failure rate over its finished steps)."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask
    from core.models.orchestration_enums import TaskState

    base = _tasks_of(db, workspace_id, agent_id)
    verified, failed = TaskState.VERIFIED.value, TaskState.FAILED.value
    completed = base.filter(OrchestrationTask.state == verified).count()
    avg_tokens = (
        db.query(func.avg(OrchestrationTask.tokens_used))
        .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
        .filter(OrchestrationRun.workspace_id == workspace_id, OrchestrationTask.assigned_agent_id == agent_id,
                OrchestrationTask.state == verified)
        .scalar()
    )
    finished = base.filter(OrchestrationTask.state.in_([verified, failed])).count()
    failed_count = base.filter(OrchestrationTask.state == failed).count()
    failure_rate = round(failed_count / finished, 4) if finished > 0 else 0.0
    return completed, (round(float(avg_tokens), 2) if avg_tokens else 0.0), failure_rate


def recent(db: Session, workspace_id: Any, agent_id: int, limit: int = RECENT_DEFAULT) -> List[Dict[str, Any]]:
    """The agent's ``limit`` latest Mission steps, newest first, each with its Mission's goal and state."""
    from core.models.orchestration import OrchestrationRun, OrchestrationTask

    rows = (
        db.query(OrchestrationRun.id, OrchestrationRun.goal, OrchestrationRun.state, OrchestrationTask.title,
                 OrchestrationTask.state.label("task_state"), OrchestrationTask.tokens_used,
                 OrchestrationTask.completed_at)
        .join(OrchestrationRun, OrchestrationTask.run_id == OrchestrationRun.id)
        .filter(OrchestrationRun.workspace_id == workspace_id, OrchestrationTask.assigned_agent_id == agent_id)
        .order_by(OrchestrationTask.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "mission_id": str(row[0]),
            "goal": (row[1][:GOAL_CHARS] if row[1] else None),
            "mission_state": row[2],
            "task_title": row[3],
            "task_state": row[4],
            "tokens_used": row[5] or 0,
            "completed_at": row[6].isoformat() if row[6] else None,
        }
        for row in rows
    ]


def mission_history(db: Session, workspace_id: Any, agent_id: int, limit: int = RECENT_DEFAULT) -> Dict[str, Any]:
    """The agent's Mission figures and latest steps (see the module). The caller has checked the agent is the
    workspace's."""
    completed, avg_tokens, failure_rate = stats(db, workspace_id, agent_id)
    return {
        "agent_id": agent_id,
        "tasks_completed": completed,
        "avg_tokens_per_task": avg_tokens,
        "failure_rate": failure_rate,
        "recent_missions": recent(db, workspace_id, agent_id, limit),
    }


__all__ = ["GOAL_CHARS", "RECENT_DEFAULT", "mission_history", "recent", "stats"]
