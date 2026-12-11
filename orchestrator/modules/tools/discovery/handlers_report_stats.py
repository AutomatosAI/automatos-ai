"""PRD-299 wave 4: ``platform_get_report_stats`` (``GET /api/reports/stats``).

Counts of the reports the workspace's agents filed in a period, through the route's own function
(``services.report_service.ReportService.get_stats``): the total, how many are not yet graded, the average grade,
and the counts by report type and by status. The period is one of ``PERIODS``; anything else reads as
``DEFAULT_PERIOD``. The counts are of the workspace's own reports only, and name no person and no report. A
failure reads as one fixed sentence for every caller (``report_key_view.REPORTS_UNREAD``; the detail is in the log),
so a server key's turn reads the same answer as every other turn.
"""
from __future__ import annotations

import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.report_key_view import REPORTS_UNREAD

logger = logging.getLogger(__name__)

PERIODS = ("1d", "7d", "30d", "90d")
DEFAULT_PERIOD = "7d"
STAT_FIELDS = ("total", "ungraded_count", "avg_grade", "by_type", "by_status", "period")


async def get_report_stats(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The period's report counts (see the module)."""
    from services.report_service import ReportService

    period = params.get("period")
    period = period if period in PERIODS else DEFAULT_PERIOD
    try:
        stats = await ReportService(db, workspace_id).get_stats(period=period)
    except Exception:  # noqa: BLE001 — logged; the caller reads one fixed sentence
        logger.exception("[platform_get_report_stats] could not count the reports of %s", workspace_id)
        return {"success": False, "error": REPORTS_UNREAD}
    return {"success": True, **{field: stats.get(field) for field in STAT_FIELDS}}


__all__ = ["DEFAULT_PERIOD", "PERIODS", "STAT_FIELDS", "get_report_stats"]
