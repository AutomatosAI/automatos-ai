"""PRD-299 Wave 4: what the approval card says for a Mission made from a plan, a Mission saved as a Playbook,
and a scheduled task resumed.

Each waits for the person's click on a person's chat turn (``owner_only.OWNER_ONLY_ACTIONS``), as the action it
mirrors does:

- ``platform_import_mission_plan`` (beside ``platform_create_mission``): the goal and the plan's steps in order,
  and that the plan waits for approval like any new Mission;
- ``platform_save_mission_as_playbook`` (beside ``platform_create_playbook``): the Mission by its title and card
  number, and the new Playbook's name, description and tags;
- ``platform_update_scheduled_task_status``, a resume only (beside ``platform_schedule_task``): the task's
  schedule, the agent that runs it, and its status from and to. A pause stays open.

A Mission or a task the call does not name in this workspace gives no lines of its own (``subject_targets``
refuses a task that is not there before the card is raised).
"""
from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy import text

from modules.tools.discovery.card_question_text import change_line, said_line, value_line

PLAN_WAITS = "plan: waits for approval like any new Mission"
NO_AGENT = "none"
_TASK = text("SELECT schedule, target_agent_id, status FROM agent_scheduled_tasks "
             "WHERE id = :id AND workspace_id = CAST(:ws AS uuid)")


def import_plan_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The goal, the plan's steps in order, and the plan's wait."""
    from modules.tools.discovery.card_question import mission_create_lines

    plan = params.get("plan") if isinstance(params.get("plan"), dict) else {}
    tasks = plan.get("tasks") if isinstance(plan.get("tasks"), list) else []
    steps = [task.get("title") if isinstance(task, dict) else task for task in tasks]
    return [*mission_create_lines({"goal": params.get("goal"), "steps": steps}), value_line(PLAN_WAITS)]


def save_as_playbook_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The Mission by its title and card number, then the new Playbook's name, description and tags."""
    from modules.tools.discovery.card_question_rows import mission_lines

    said = [said_line("playbook", params.get("name"))]
    if params.get("description"):
        said.append(said_line("description", params["description"]))
    if params.get("tags"):
        said.append(said_line("tags", params["tags"]))
    return [*mission_lines(db, workspace_id, params), *said]


def resume_lines(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> List[str]:
    """The task's schedule, the agent that runs it, and its status from and to."""
    from services.rooms.ids import task_number

    number = task_number(params.get("task_id"))
    row = db.execute(_TASK, {"id": number, "ws": str(workspace_id)}).fetchone() if number is not None else None
    if row is None:
        return []
    agent = row.target_agent_id if row.target_agent_id is not None else NO_AGENT
    return [said_line("schedule", row.schedule), said_line("run by agent", agent),
            change_line("status", row.status, params.get("status"))]


__all__ = ["PLAN_WAITS", "import_plan_lines", "resume_lines", "save_as_playbook_lines"]
