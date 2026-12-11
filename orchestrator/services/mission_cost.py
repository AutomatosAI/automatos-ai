"""A Mission's token use and its estimated cost (moved out of api/missions.py, PRD-82B US-004).

``GET /api/missions/{mission_id}/cost`` and ``platform_get_mission`` with ``include_cost`` (PRD-299 wave 4)
both call ``mission_cost``: each step's tokens, their total, and the total priced through
``modules.policy.pricing`` (PRD-192 S3: a Mission's steps span models, so the read-out uses pricing's
documented flat rate; ``llm_usage`` stays the ledger of record).
"""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy.orm import Session

from core.models.orchestration import OrchestrationTask


def mission_cost(db: Session, run: Any) -> Dict[str, Any]:
    """``{mission_id, total_tokens, estimated_cost, cost_per_1k_tokens, tasks: [{task_id, title, tokens_used}]}``
    for the Mission ``run``, its steps in order."""
    from modules.policy import pricing

    steps = (db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id)
             .order_by(OrchestrationTask.sequence_number).all())
    tasks = [{"task_id": str(step.id), "title": step.title, "tokens_used": step.tokens_used or 0} for step in steps]
    total = sum(task["tokens_used"] for task in tasks)
    return {
        "mission_id": str(run.id),
        "total_tokens": total,
        "estimated_cost": pricing.price_total_tokens_usd(db, None, total),
        "cost_per_1k_tokens": pricing.flat_rate_per_1k(),
        "tasks": tasks,
    }


__all__ = ["mission_cost"]
