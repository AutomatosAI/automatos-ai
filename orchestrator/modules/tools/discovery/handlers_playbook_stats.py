"""platform_get_playbook_stats: how the workspace's Playbooks are doing (PRD-299 wave 4).

The numbers are the ones the Playbook dashboard, the KPI widget and the suggestions route give
(``services.playbook_stats``), for every caller:

- without ``playbook_id``: the overview (Playbooks, runs, average quality and success), the run status breakdown,
  the 10 most used Playbooks, and per Playbook its runs, success % and average duration in ``period``;
- with ``playbook_id``: that Playbook's line in ``period``, its quality score and what its run analyses stored.

A Playbook is one of the workspace's own (``owner_type`` workspace), named by a whole number or a string of digits;
any other answers ``PLAYBOOK_NOT_FOUND``. On a server key's turn the stored analyses are read as
``playbook_learning_key_view`` gives them (R1, R5). The numbers carry no cost, no tokens and no person. A plain
read: nothing is written.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

PERIOD_DAYS = {"1d": 1, "7d": 7, "30d": 30, "90d": 90}
DEFAULT_PERIOD = "30d"
DEFAULT_LIMIT, MOST_LISTED = 50, 100
LARGEST_ID = 2_147_483_647
PLAYBOOK_NOT_FOUND = "Playbook not found"
PERIOD_UNKNOWN = "period is one of: 1d, 7d, 30d, 90d."
LIMIT_OUT_OF_RANGE = f"limit is a whole number from 1 to {MOST_LISTED}."
STATS_UNREAD = "The Playbooks' numbers could not be read just now. Try again."


def playbook_ref(value: Any) -> Optional[int]:
    """The Playbook id ``value`` names: a whole number from 1 (never a bool) or a string of digits; else None."""
    from core.security.playbook_key_targets import playbook_number

    number = playbook_number(value)
    return number if number is not None and 1 <= number <= LARGEST_ID else None


def read_call(params: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``{playbook_id, period, limit}`` the call asks for, or the sentence refusing it."""
    period = params.get("period") or DEFAULT_PERIOD
    if period not in PERIOD_DAYS:
        return None, PERIOD_UNKNOWN
    limit = params.get("limit")
    if limit is None:
        limit = DEFAULT_LIMIT
    elif type(limit) is not int or not 1 <= limit <= MOST_LISTED:
        return None, LIMIT_OUT_OF_RANGE
    said = params.get("playbook_id")
    playbook_id = playbook_ref(said) if said is not None else None
    if said is not None and playbook_id is None:
        return None, PLAYBOOK_NOT_FOUND
    return {"playbook_id": playbook_id, "period": period, "limit": limit}, None


def _line(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"playbook_id": row["recipe_id"], "name": row["name"], "runs": row["runs"],
            "success_pct": row["success_pct"], "avg_duration_seconds": row["avg_duration_seconds"]}


def _since(period: str) -> datetime:
    return datetime.now() - timedelta(days=PERIOD_DAYS[period])


def workspace_stats(db: Session, workspace_id: Any, asked: Dict[str, Any]) -> Dict[str, Any]:
    from services.playbook_stats import runs_by_playbook, workspace_overview

    overview = workspace_overview(db, workspace_id)
    numbers = overview["overview"]
    lines = [_line(row) for row in runs_by_playbook(db, workspace_id, _since(asked["period"]), asked["limit"])]
    return {"success": True, "period": asked["period"],
            "overview": {"playbooks": numbers["total_recipes"], "runs": numbers["total_executions"],
                         "avg_quality_score": numbers["avg_quality_score"],
                         "avg_success_rate": numbers["avg_success_rate"]},
            "status_breakdown": overview["status_breakdown"], "top_playbooks": overview["top_recipes"],
            "playbooks": lines, "total": len(lines)}


def _stored_for_this_turn(stored: Dict[str, Any]) -> Dict[str, Any]:
    from core.security.surface import server_key_turn
    from modules.tools.discovery.playbook_learning_key_view import stored_as_a_key_reads

    return stored_as_a_key_reads(stored) if server_key_turn() else stored


def one_playbooks_stats(db: Session, workspace_id: Any, asked: Dict[str, Any]) -> Dict[str, Any]:
    from core.models.core import WorkflowTemplate
    from services.playbook_stats import runs_by_playbook, stored_learning

    playbook = db.query(WorkflowTemplate).filter(
        WorkflowTemplate.id == asked["playbook_id"], WorkflowTemplate.workspace_id == workspace_id,
        WorkflowTemplate.owner_type == "workspace").first()
    if playbook is None:
        return {"success": False, "error": PLAYBOOK_NOT_FOUND}
    lines = runs_by_playbook(db, workspace_id, _since(asked["period"]), playbook_id=playbook.id)
    line = _line(lines[0]) if lines else {"playbook_id": playbook.id, "name": playbook.name, "runs": 0,
                                          "success_pct": 0, "avg_duration_seconds": 0.0}
    return {"success": True, "period": asked["period"], "playbook": line,
            **_stored_for_this_turn(stored_learning(playbook))}


async def get_playbook_stats(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_get_playbook_stats (see the module)."""
    asked, said = read_call(params or {})
    if said:
        return {"success": False, "error": said}
    try:
        if asked["playbook_id"] is None:
            return workspace_stats(db, workspace_id, asked)
        return one_playbooks_stats(db, workspace_id, asked)
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        logger.exception("[playbook-stats] the Playbooks' numbers could not be read")
        return {"success": False, "error": STATS_UNREAD}


__all__ = ["PLAYBOOK_NOT_FOUND", "get_playbook_stats", "playbook_ref", "read_call"]
