"""PRD-316 §5 (D4): the work an agent is on when it asks for a change, from the server's own record of the run.

An agent on a ticket, a Mission, a Playbook's run or a schedule has nobody in its conversation, but somebody asked for
that work, and they may not approve its medium or high-risk change alone (``services.changes.behind``). The run's
marks are taken from the server-built context. A ``_work`` that the model sent is always dropped.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from modules.tools.discovery.dashboard_run_asker import SCHEDULED_TASK
from services.changes.behind import MISSION, PLAYBOOK_RUN, SCHEDULE, TICKET

PROPOSE_CHANGE = "platform_propose_change"
WORK_PARAM = "_work"
# The server's marks of a run (``dashboard_standing.RUN_MARKS``), and what each one names.
_MARKS: Tuple[Tuple[str, str], ...] = (
    ("board_task_id", TICKET), ("session_task_id", TICKET), ("playbook_execution_id", PLAYBOOK_RUN),
    (SCHEDULED_TASK, SCHEDULE),
)


def work_of(caller_context: Any) -> Dict[str, str]:
    """What the server's context says the agent is at work on: ``{"ticket": "12"}``, or nothing in a chat."""
    context: Mapping[str, Any] = caller_context if isinstance(caller_context, Mapping) else {}
    field = context.get("field_context")
    mission = field.get("run_id") if isinstance(field, Mapping) else None
    marked = [(kind, context.get(key)) for key, kind in reversed(_MARKS)]
    return {kind: str(row_id) for kind, row_id in [(MISSION, mission), *marked] if row_id}


def with_its_work(action: str, params: Dict[str, Any], caller_context: Any) -> Dict[str, Any]:
    """``params`` with the run's own work for a change that is asked for; any other action's, unchanged."""
    if action != PROPOSE_CHANGE:
        return params
    kept = {key: value for key, value in params.items() if key != WORK_PARAM}
    work = work_of(caller_context)
    return {**kept, WORK_PARAM: work} if work else kept


__all__ = ["PROPOSE_CHANGE", "WORK_PARAM", "with_its_work", "work_of"]
