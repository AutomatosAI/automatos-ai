"""The last weekly review, for the Weekly review card in Settings → Auto (PRD-293 US-212).

HARNESS's weekly run files its review as a report attributed to Auto
(``HarnessService._submit_audit_report``): an ``agent_reports`` row of type ``AUDIT_REPORT_TYPE``
titled ``AUDIT_REPORT_TITLE``. The card shows when the newest one was filed and opens it where every
Deliverable opens, ``/deliverables?deliverable=<id>`` (the outputs view lists a report under its own id).
A review deleted from Deliverables is not counted. No review yet reads ``{"last_at": None, "href": None}``.
Read for the caller's workspace only.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from urllib.parse import urlencode
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# The read's key for these facts.
WEEKLY_REVIEW = "weekly_review"
DELIVERABLES_PATH = "/deliverables"
DELIVERABLE_PARAM = "deliverable"
# The run number closes the title (AUDIT_REPORT_TITLE); every review's title starts with what comes before it.
ITERATION_FIELD = "{iteration}"

_LAST_REVIEW = text(
    "SELECT id, created_at FROM agent_reports "
    "WHERE workspace_id = CAST(:ws AS uuid) AND report_type = :report_type "
    "AND left(title, :prefix_length) = :prefix AND deleted_at IS NULL "
    "ORDER BY created_at DESC LIMIT 1"
)


def review_href(report_id: Any) -> str:
    """The app address that opens a review: its Deliverable."""
    return f"{DELIVERABLES_PATH}?{urlencode({DELIVERABLE_PARAM: str(report_id)})}"


def last_weekly_review(db: Session, workspace_id: UUID) -> Dict[str, Optional[str]]:
    """When the workspace's newest weekly review was filed (ISO 8601) and its address; both None before
    the first."""
    from services.harness_service import AUDIT_REPORT_TITLE, AUDIT_REPORT_TYPE

    prefix = AUDIT_REPORT_TITLE.split(ITERATION_FIELD)[0]
    row = db.execute(_LAST_REVIEW, {"ws": str(workspace_id), "report_type": AUDIT_REPORT_TYPE,
                                    "prefix": prefix, "prefix_length": len(prefix)}).fetchone()
    if row is None:
        return {"last_at": None, "href": None}
    return {"last_at": row.created_at.isoformat(), "href": review_href(row.id)}


def weekly_review_or_none(db: Session, workspace_id: UUID) -> Optional[Dict[str, Optional[str]]]:
    """``last_weekly_review``, or None when it could not be read (logged), so the rest of the read stands."""
    try:
        return last_weekly_review(db, workspace_id)
    except Exception:
        logger.exception("Could not read the last weekly review for workspace %s", workspace_id)
        return None
