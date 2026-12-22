"""A Mission's token use and its estimated cost (moved out of api/missions.py, PRD-82B US-004).

``GET /api/missions/{mission_id}/cost`` and ``platform_get_mission`` with ``include_cost`` (PRD-299 wave 4)
both call ``mission_cost``: each step's tokens, their total, and the total priced through
``modules.policy.pricing`` (PRD-192 S3: a Mission's steps span models, so the read-out uses pricing's
documented flat rate; ``llm_usage`` stays the ledger of record).

``planning_booked_to`` books what planning a Mission costs to that Mission (PRD-307), as its steps and its checks are.

The total is the ledger's (``mission_tokens_from_ledger``) when it holds more than the steps' counters, as the
Mission page (``GET /api/missions/{mission_id}``) reads it, so the two show one number; a step's own row still
gives its counter.
"""
from __future__ import annotations

import logging
from typing import Any, ContextManager, Dict, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

from core.llm.usage_context import LANE_PLANNER, current_usage_scope, usage_scope
from core.models.orchestration import OrchestrationTask
from services.credits.asks import BACKGROUND_LANES, is_background_lane

logger = logging.getLogger(__name__)

# The lanes a Mission's planning is booked in (``planning_booked_to``).
PLANNING_LANES = (LANE_PLANNER, *sorted(BACKGROUND_LANES))


def planning_booked_to(run: Any) -> ContextManager[Any]:
    """A block in which every model call is the Mission ``run``'s spend: its cost, its page and its budget count it. On
    the coordinator's tick nothing else names the Mission, and in a chat turn the calls were booked to the chat.

    The lane is the planner's, except in a run nobody waits for (a heartbeat, a schedule, a check-in): the credit meter
    knows by that lane alone that the trial never pays for it. The ask the calls belong to stays the turn's."""
    in_the_background = is_background_lane(current_usage_scope().get("request_type"))
    return usage_scope(request_type=None if in_the_background else LANE_PLANNER, execution_id=f"mission:{run.id}",
                       workspace_id=run.workspace_id)


def mission_tokens_from_ledger(db: Session, run_id: Any) -> Optional[int]:
    """Total tokens this mission really spent, from ``llm_usage``.

    ``orchestration_runs.tokens_used`` is a counter the run has to remember to
    write, and night 1 showed it reading 0 while the ledger held 28 calls and
    1.26M tokens for the same mission. ``llm_usage`` is the row every model call
    writes — the record the analytics and cost pages already trust — so the
    mission page reads it too. ``None`` means the ledger could not be read, and
    the caller keeps the counter it had.
    """
    try:
        total = db.execute(
            sa_text(
                "SELECT COALESCE(SUM(total_tokens), 0) FROM llm_usage "
                "WHERE execution_id = :execution_id"
            ),
            {"execution_id": f"mission:{run_id}"},
        ).scalar()
    except Exception:  # noqa: BLE001 — a read-out must never fail the page
        logger.warning("[missions] token ledger unreadable for mission %s", run_id, exc_info=True)
        return None
    return int(total or 0)


def mission_cost(db: Session, run: Any) -> Dict[str, Any]:
    """``{mission_id, total_tokens, estimated_cost, cost_per_1k_tokens, tasks: [{task_id, title, tokens_used}]}``
    for the Mission ``run``, its steps in order."""
    from modules.policy import pricing

    steps = (db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id)
             .order_by(OrchestrationTask.sequence_number).all())
    tasks = [{"task_id": str(step.id), "title": step.title, "tokens_used": step.tokens_used or 0} for step in steps]
    counted = sum(task["tokens_used"] for task in tasks)
    ledger = mission_tokens_from_ledger(db, run.id)
    total = ledger if ledger is not None and ledger > counted else counted
    return {
        "mission_id": str(run.id),
        "total_tokens": total,
        "estimated_cost": pricing.price_total_tokens_usd(db, None, total),
        "cost_per_1k_tokens": pricing.flat_rate_per_1k(),
        "tasks": tasks,
    }


__all__ = ["mission_cost", "mission_tokens_from_ledger", "planning_booked_to"]
