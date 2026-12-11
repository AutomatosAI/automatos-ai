"""How a workspace's Playbooks are doing: the numbers the Playbook dashboard, the KPI widget and the suggestions
route give, read in one place (PRD-299 wave 4).

- ``workspace_overview``: the workspace's Playbook count, run count, average quality score and success rate, the
  run status breakdown and the 10 most used Playbooks (``GET /api/workflow-recipes/stats/dashboard``);
- ``runs_by_playbook``: per Playbook, its runs since a time, success % and average duration
  (``GET /api/kpi/playbook-metrics``);
- ``stored_learning``: one Playbook's quality score and what its run analyses stored
  (``GET /api/workflow-recipes/{id}/suggestions``).

Each is a plain read of the workspace's own rows: it writes nothing. The routes and
``platform_get_playbook_stats`` call them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import extract, func
from sqlalchemy.orm import Session

from core.models.core import RecipeExecution, WorkflowTemplate

WORKSPACE_PLAYBOOK = "workspace"
TOP_PLAYBOOKS = 10
STATUSES = ("completed", "failed", "running", "pending")
UNNAMED = "Playbook {id}"


def _workspace_playbooks(db: Session, workspace_id: Any) -> Any:
    return db.query(WorkflowTemplate).filter(WorkflowTemplate.owner_type == WORKSPACE_PLAYBOOK,
                                             WorkflowTemplate.workspace_id == workspace_id)


def _runs(db: Session, recipe_ids: List[int]) -> Tuple[int, Dict[str, int]]:
    """(total runs, the status breakdown) of these Playbooks."""
    breakdown = {status: 0 for status in STATUSES}
    if not recipe_ids:
        return 0, breakdown
    total = db.query(RecipeExecution).filter(RecipeExecution.recipe_id.in_(recipe_ids)).count()
    rows = (db.query(RecipeExecution.status, func.count(RecipeExecution.id))
            .filter(RecipeExecution.recipe_id.in_(recipe_ids)).group_by(RecipeExecution.status).all())
    for status, count in rows:
        if status in breakdown:
            breakdown[status] = count
    return total, breakdown


def _top(query: Any) -> List[Dict[str, Any]]:
    """The most used Playbooks, by use count."""
    return [{"id": row.id, "template_id": row.template_id, "name": row.name, "use_count": row.use_count or 0,
             "success_rate": row.success_rate or 0.0, "quality_score": row.quality_score,
             "steps_count": len(row.steps) if row.steps else 0,
             "last_used_at": row.last_used_at.isoformat() if row.last_used_at else None}
            for row in query.order_by(WorkflowTemplate.use_count.desc()).limit(TOP_PLAYBOOKS).all()]


def workspace_overview(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """The dashboard's answer: ``overview``, ``status_breakdown`` and ``top_recipes``, as the route gives them."""
    query = _workspace_playbooks(db, workspace_id)
    quality, success = db.query(func.avg(WorkflowTemplate.quality_score), func.avg(WorkflowTemplate.success_rate)) \
        .filter(WorkflowTemplate.owner_type == WORKSPACE_PLAYBOOK, WorkflowTemplate.workspace_id == workspace_id) \
        .first()
    recipe_ids = [row.id for row in query.with_entities(WorkflowTemplate.id).all()]
    total_runs, breakdown = _runs(db, recipe_ids)
    return {
        "overview": {"total_recipes": query.count(), "total_executions": total_runs,
                     "avg_quality_score": round(float(quality or 0), 2),
                     "avg_success_rate": round(float(success or 0), 1)},
        "status_breakdown": breakdown,
        "top_recipes": _top(query),
    }


def _metric_rows(db: Session, workspace_id: Any, since: Any, playbook_id: Optional[int]) -> List[Any]:
    duration = extract("epoch", RecipeExecution.completed_at) - extract("epoch", RecipeExecution.started_at)
    query = (db.query(RecipeExecution.recipe_id, func.count(RecipeExecution.id).label("runs"),
                      func.count(RecipeExecution.id).filter(RecipeExecution.status == "completed").label("successes"),
                      func.avg(duration).filter(RecipeExecution.status == "completed",
                                                RecipeExecution.completed_at.isnot(None)).label("avg_duration"))
             .filter(RecipeExecution.workspace_id == workspace_id, RecipeExecution.started_at >= since))
    if playbook_id is not None:
        query = query.filter(RecipeExecution.recipe_id == playbook_id)
    return query.group_by(RecipeExecution.recipe_id).all()


def _names(db: Session, workspace_id: Any, recipe_ids: List[int]) -> Dict[int, str]:
    if not recipe_ids:
        return {}
    rows = (db.query(WorkflowTemplate.id, WorkflowTemplate.name)
            .filter(WorkflowTemplate.id.in_(recipe_ids), WorkflowTemplate.workspace_id == workspace_id).all())
    return {row.id: row.name for row in rows}


def runs_by_playbook(db: Session, workspace_id: Any, since: Any, limit: Optional[int] = None,
                     playbook_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Per Playbook with a run since ``since``: ``recipe_id``, ``name``, ``runs``, ``success_pct`` and
    ``avg_duration_seconds``, most runs first; at most ``limit`` (all when None); one Playbook's alone when
    ``playbook_id`` is given."""
    rows = _metric_rows(db, workspace_id, since, playbook_id)
    names = _names(db, workspace_id, [row.recipe_id for row in rows if row.recipe_id])
    lines = []
    for row in rows:
        runs, successes = row.runs or 0, row.successes or 0
        lines.append({"recipe_id": row.recipe_id, "name": names.get(row.recipe_id, UNNAMED.format(id=row.recipe_id)),
                      "runs": runs, "success_pct": round(successes / runs * 100, 1) if runs > 0 else 0,
                      "avg_duration_seconds": round(float(row.avg_duration or 0), 1)})
    lines.sort(key=lambda line: line["runs"], reverse=True)
    return lines if limit is None else lines[:limit]


def stored_learning(playbook: Any) -> Dict[str, Any]:
    """What the Playbook's run analyses stored, as the suggestions route gives it (without the route's address)."""
    learning = playbook.learning_data if isinstance(playbook.learning_data, dict) else {}
    analyses = learning.get("analyses")
    return {"quality_score": playbook.quality_score, "suggestions": learning.get("latest_suggestions", []),
            "patterns": learning.get("latest_patterns", []), "performance_metrics": learning.get("latest_performance"),
            "last_analyzed_at": learning.get("last_analyzed_at"),
            "analysis_count": len(analyses) if isinstance(analyses, list) else 0}


__all__ = ["runs_by_playbook", "stored_learning", "workspace_overview"]
