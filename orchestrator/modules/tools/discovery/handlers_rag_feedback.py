"""PRD-299 wave 4 (analytics): how people rated answers drawn from the knowledge base, as a platform action.

``get_rag_feedback_stats`` calls the function GET /api/rag/feedback/stats calls (``services.rag_feedback_stats``):
the number of ratings, the average rating, the shares of thumbs up and down and the number of corrections, for
the workspace. The answer is counts on every turn: no rating's query, answer, correction text, documents or
person, so a server key holding ``analytics:read`` reads what every other caller reads. A time range outside the
four is refused, and a read that fails answers ``FEEDBACK_UNREAD`` (the detail goes to the log). It only reads.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from services.rag_feedback_stats import DEFAULT_TIME_RANGE, TIME_RANGE_DAYS, feedback_stats

logger = logging.getLogger(__name__)

FEEDBACK_UNREAD = "The knowledge base's ratings could not be read just now. Try again later."
TIME_RANGES = tuple(TIME_RANGE_DAYS)
TIME_RANGE_REFUSAL = f"time_range must be one of: {', '.join(TIME_RANGES)}. Nothing was read."


async def get_rag_feedback_stats(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's ratings of knowledge-base answers over ``time_range`` (7 days when it names none)."""
    time_range = params.get("time_range") or DEFAULT_TIME_RANGE
    if time_range not in TIME_RANGES:
        return {"success": False, "error": TIME_RANGE_REFUSAL}
    try:
        return {"success": True, **feedback_stats(db, workspace_id, time_range)}
    except Exception:
        logger.exception("[rag_feedback] the ratings of workspace %s could not be read", workspace_id)
        return {"success": False, "error": FEEDBACK_UNREAD}


__all__ = ["FEEDBACK_UNREAD", "TIME_RANGES", "TIME_RANGE_REFUSAL", "get_rag_feedback_stats"]
