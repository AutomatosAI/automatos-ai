"""What a finished Mission cost, written to the cost log and told in its "mission complete" notice.

The figures come from ``llm_usage``, where every model call of a Mission is booked under ``mission:<run id>``: its
planning, its steps and its checks.
"""
from __future__ import annotations

import logging
from typing import Any, List

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.core import LLMUsage

logger = logging.getLogger(__name__)
_cost_logger = logging.getLogger("llm.cost_audit")

ALERT_ABOVE_USD = 2.00


def log_mission_cost_summary(db: Session, run: Any) -> float:
    """Log what the Mission ``run`` cost, by model. Returns the total in USD (0.0 when it cannot be read)."""
    try:
        rows = _spend_by_model(db, run)
        total_cost = sum(float(row.total_cost or 0) for row in rows)
        total_tokens = sum(int(row.input_tokens or 0) + int(row.output_tokens or 0) for row in rows)
        lines = [f"  {row.model_id}: {row.calls} calls, {row.input_tokens}in/{row.output_tokens}out tokens, "
                 f"${float(row.total_cost or 0):.4f}" for row in rows]
        _cost_logger.info("MISSION_COST_SUMMARY run_id=%s total_cost_usd=%.4f total_tokens=%d\n%s",
                          run.id, total_cost, total_tokens, "\n".join(lines) or "  (no usage data recorded)")
        alert_above = _alert_above_usd()
        if total_cost > alert_above:
            _cost_logger.warning("MISSION_BUDGET_EXCEEDED run_id=%s cost=%.4f budget=%.2f — "
                                 "review model selection in Settings > Coordination", run.id, total_cost, alert_above)
        return total_cost
    except Exception:  # noqa: BLE001 -- a summary that cannot be made never undoes a finished Mission
        logger.exception("The cost of mission %s could not be summed up", getattr(run, "id", None))
        return 0.0


def _spend_by_model(db: Session, run: Any) -> List[Any]:
    return (
        db.query(
            LLMUsage.model_id,
            func.count().label("calls"),
            func.sum(LLMUsage.input_tokens).label("input_tokens"),
            func.sum(LLMUsage.output_tokens).label("output_tokens"),
            func.sum(LLMUsage.total_cost).label("total_cost"),
        )
        .filter(LLMUsage.workspace_id == run.workspace_id, LLMUsage.execution_id == f"mission:{run.id}")
        .group_by(LLMUsage.model_id)
        .all()
    )


def _alert_above_usd() -> float:
    from core.llm.manager import get_system_setting

    try:
        return float(get_system_setting("llm_cost_audit", "mission_budget_alert_usd", str(ALERT_ABOVE_USD)))
    except Exception:  # noqa: BLE001 -- an unreadable setting means the default
        logger.exception("The mission cost alert setting could not be read; $%.2f is used", ALERT_ABOVE_USD)
        return ALERT_ABOVE_USD


__all__ = ["log_mission_cost_summary"]
