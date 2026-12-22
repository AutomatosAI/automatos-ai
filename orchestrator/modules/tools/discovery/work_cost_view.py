"""What the work cost, as ``platform_get_cost_breakdown`` grouped by ``work`` answers it (PRD-307 Wave 3).

The figures are GET /api/kpi/roi-summary's: both call ``services.llm_usage.work_cost``. A Playbook's name is the
Playbooks category's (PRD-299 US-301): a server key reads it only where it also holds ``playbooks:read``. Otherwise
each Playbook line is its id and its numbers, as the cost by agent gives an agent.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from sqlalchemy.orm import Session

from core.auth.scopes import PLAYBOOKS_READ
from core.security.surface import visitor_view
from services.llm_usage.work_cost import work_cost

PLAYBOOK_NAMING_FIELD = "name"
PLAN_NOTE = ("plan_tokens, finished_on_plan and plan_runs are work a subscription paid for (such as a Claude Code "
             "session): there is no dollar figure for it, and it is in no average. Never call it free.")


def work_cost_answer(db: Session, workspace_id: Any, since: datetime) -> Dict[str, Any]:
    """The work's cost since ``since`` as a dict, its Playbooks named only where this turn may read their names, with
    a note on the work a subscription paid for when there is any."""
    answer = work_cost(db, workspace_id, since).model_dump()
    if any(line["plan_tokens"] for line in answer["outcomes"]):
        answer = {**answer, "note": PLAN_NOTE}
    if not visitor_view(PLAYBOOKS_READ):
        return answer
    unnamed = [{field: value for field, value in line.items() if field != PLAYBOOK_NAMING_FIELD}
               for line in answer["playbooks"]]
    return {**answer, "playbooks": unnamed}


__all__ = ["work_cost_answer"]
