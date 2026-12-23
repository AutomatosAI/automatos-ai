"""How people rated answers drawn from the knowledge base (``rag_feedback``), as counts.

``GET /api/rag/feedback/stats`` and ``platform_get_rag_feedback_stats`` both call ``feedback_stats``. Its answer is
counts and shares only: no query, no answer, no correction's words, no document and no person.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict

from sqlalchemy import text
from sqlalchemy.orm import Session

# The windows a reader may ask for, in days; "all" reaches back a century.
TIME_RANGE_DAYS = {"7d": 7, "30d": 30, "90d": 90, "all": 36500}
DEFAULT_TIME_RANGE = "7d"

_STATS = text("""
    SELECT
        COUNT(*) as total,
        AVG(rating) as avg_rating,
        COUNT(*) FILTER (WHERE feedback_type = 'thumbs_up') as thumbs_up,
        COUNT(*) FILTER (WHERE feedback_type = 'thumbs_down') as thumbs_down,
        COUNT(*) FILTER (WHERE feedback_type = 'correction') as corrections
    FROM rag_feedback
    WHERE workspace_id = :workspace_id
      AND created_at >= :cutoff
""")


def _share(part: int, total: int) -> float:
    """``part`` of ``total`` as a percentage to one place (0.0 with nothing to share)."""
    return round(part / total * 100, 1) if total > 0 else 0.0


def feedback_stats(db: Session, workspace_id: Any, time_range: str) -> Dict[str, Any]:
    """The workspace's ratings over ``time_range`` (a key of ``TIME_RANGE_DAYS``; 7 days for any other): the
    number of ratings, the average rating, the shares of thumbs up and down, and the corrections given."""
    days = TIME_RANGE_DAYS.get(time_range, TIME_RANGE_DAYS[DEFAULT_TIME_RANGE])
    cutoff = datetime.utcnow() - timedelta(days=days)
    row = db.execute(_STATS, {"workspace_id": str(workspace_id), "cutoff": cutoff}).fetchone()
    total = row.total if row else 0
    return {
        "total_feedback": total,
        "avg_rating": round(float(row.avg_rating), 2) if row and row.avg_rating else None,
        "thumbs_up_pct": _share(row.thumbs_up if row else 0, total),
        "thumbs_down_pct": _share(row.thumbs_down if row else 0, total),
        "correction_count": row.corrections if row else 0,
        "time_range": time_range,
    }


__all__ = ["DEFAULT_TIME_RANGE", "TIME_RANGE_DAYS", "feedback_stats"]
