"""PRD-82B US-008 / PRD-299 wave 4: a completed Mission saved as a reusable Playbook.

``POST /api/missions/{mission_id}/save-as-routine`` and the platform action ``platform_save_mission_as_playbook``
both call ``save_mission_as_playbook``. It reads a completed Mission of the workspace, turns its steps and their
order into a Playbook's steps with the Mission's goal written as a ``{{goal}}`` input whose default is that goal,
and adds the Playbook (``WorkflowTemplate``) to the session with ``flush``. The caller commits. A step keeps its
agent while that agent is active in the workspace; steps a new plan replaced are left out.

What the new Playbook carries is set here and nowhere else: its run settings are ``EXECUTION_CONFIG``, it has no
timer and no trigger, it is the workspace's own and not public. Who made it is the caller's to say
(``created_by``, ``created_by_user_id``): the route passes the signed-in person, the action passes the person a
call is made for, or a server key's ``sdk:<key id>`` and no person.

An answer is a dict: ``{"success": True, "template_id", "playbook_id", "name", "task_count",
"steps_without_agent"}`` (the numbers of the steps saved with no agent), or
``{"success": False, "error": <sentence>, "status": <HTTP status the route answers with>}``.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

NOT_FOUND = "Mission not found"
NOT_COMPLETED = "Mission is in '{state}' state, expected 'completed'"
NO_TASKS = "Mission has no tasks to convert into a Playbook"
DEFAULT_DESCRIPTION = "Playbook created from Mission: {goal}"
PROMPT_TOO_LONG = ("Step {sequence} of this Mission is longer than a Playbook step a key may save ({limit:,} "
                   "characters), so nothing was saved.")
HTTP_NOT_FOUND, HTTP_BAD_REQUEST, HTTP_CONFLICT = 404, 400, 409
EXECUTION_CONFIG = {"mode": "sequential", "max_retries": 3}
GOAL_INPUT = {"type": "string", "required": True}
REPORT_OUTPUT = {"report": {"type": "string"}}
GOAL_MARK = "{{goal}}"
DEFAULT_ROLE = "researcher"
SLUG_CHARS = 80
SLUG_PREFIX = "mission-"
GOAL_IN_DESCRIPTION = 200
OWNER_TYPE = "workspace"


def _refused(error: str, status: int) -> Dict[str, Any]:
    return {"success": False, "error": error, "status": status}


def slugify(text: str, max_length: int = SLUG_CHARS) -> str:
    """``text`` as a URL-safe slug: lower case letters, digits and single hyphens."""
    slug = text.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[\s-]+", "-", slug).strip("-")
    return slug[:max_length]


def _dependency_map(dependencies: Sequence[Any]) -> Dict[str, List[str]]:
    """Each step's id -> the ids of the steps it waits for."""
    found: Dict[str, List[str]] = {}
    for dep in dependencies:
        found.setdefault(str(dep.task_id), []).append(str(dep.depends_on_task_id))
    return found


def _goal_pattern(goal: str) -> Optional[re.Pattern]:
    """Matches ``goal`` where it stands alone, not inside another word; None when there is no goal to match."""
    return re.compile(rf"(?<!\w){re.escape(goal)}(?!\w)") if goal.strip() else None


def _marked(text: str, pattern: Optional[re.Pattern]) -> str:
    """``text`` with the goal written as ``GOAL_MARK``."""
    return pattern.sub(lambda _: GOAL_MARK, text) if pattern else text


def extract_routine_template(tasks: Sequence[Any], dependencies: Sequence[Any], goal: str) -> Dict[str, Any]:
    """The Playbook's definition from a completed Mission's steps: each step's title and description with the
    goal written as ``{{goal}}``, numbered in the Mission's order, waiting for the steps it waited for."""
    dep_map = _dependency_map(dependencies)
    goal_said = _goal_pattern(goal)
    ordered = sorted(tasks, key=lambda t: t.sequence_number)
    temp_ids = {str(task.id): f"task_{idx}" for idx, task in enumerate(ordered, 1)}
    templates = [{
        "temp_id": temp_ids[str(task.id)],
        "sequence": idx,
        "agent_role": task.agent_role or DEFAULT_ROLE,
        "title_pattern": _marked(task.title or "", goal_said),
        "description_pattern": _marked(task.description or "", goal_said),
        "required_tools": [],
        "verification_criteria": task.verification_criteria or [],
        "dependencies": [temp_ids[dep] for dep in dep_map.get(str(task.id), []) if dep in temp_ids],
    } for idx, task in enumerate(ordered, 1)]
    return {"id": None, "task_count": len(templates), "output_format": "markdown", "task_templates": templates}


def unique_slug(db: Session, name: str) -> str:
    """A ``template_id`` no Playbook has yet: ``mission-<name>``, with ``-2``, ``-3`` ... on a collision."""
    from core.models.core import WorkflowTemplate

    base = f"{SLUG_PREFIX}{slugify(name)}"
    taken = {row[0] for row in db.query(WorkflowTemplate.template_id)
             .filter(WorkflowTemplate.template_id.like(f"{base}%")).all()}
    if base not in taken:
        return base
    counter = 2
    while f"{base}-{counter}" in taken:
        counter += 1
    return f"{base}-{counter}"


def _agents_of(db: Session, workspace_id: Any, tasks: Sequence[Any]) -> List[Optional[int]]:
    """Each step's agent, in order: None when it has none, or its agent is no longer active in the workspace (the
    rule a Playbook's run applies, F135)."""
    from sqlalchemy import func

    from core.models.core import Agent

    named = {task.assigned_agent_id for task in tasks if task.assigned_agent_id}
    active = {row[0] for row in db.query(Agent.id)
              .filter(Agent.id.in_(named), Agent.workspace_id == workspace_id,
                      func.coalesce(Agent.status, "active") == "active")}
    return [task.assigned_agent_id if task.assigned_agent_id in active else None for task in tasks]


def _steps(template_def: Dict[str, Any], agents: Sequence[Optional[int]]) -> List[Dict[str, Any]]:
    return [{"step_id": tt["temp_id"], "order": tt["sequence"], "agent_id": agent_id, "agent_role": tt["agent_role"],
             "prompt_template": tt["description_pattern"], "dependencies": tt["dependencies"]}
            for tt, agent_id in zip(template_def["task_templates"], agents)]


def build_playbook(workspace_id: Any, run: Any, template_def: Dict[str, Any], made: Dict[str, Any],
                   agents: Sequence[Optional[int]]) -> Any:
    """The Playbook record (not added to the session). ``made`` holds ``name``, ``description``, ``tags``,
    ``created_by`` and ``created_by_user_id``; ``agents`` each step's agent, in order."""
    from core.models.core import WorkflowTemplate

    goal = run.goal or ""
    return WorkflowTemplate(
        template_id=template_def["id"], name=made["name"],
        description=made.get("description") or DEFAULT_DESCRIPTION.format(goal=goal[:GOAL_IN_DESCRIPTION]),
        workspace_id=workspace_id, owner_type=OWNER_TYPE, owner_id=str(workspace_id),
        created_by_user_id=made.get("created_by_user_id"), tags=list(made.get("tags") or []),
        template_definition=template_def, steps=_steps(template_def, agents),
        inputs={"goal": {**GOAL_INPUT, "default": goal}},
        outputs=dict(REPORT_OUTPUT), execution_config=dict(EXECUTION_CONFIG),
        created_by=made.get("created_by") or "unknown", is_public=False, is_system=False,
    )


def _mission(db: Session, workspace_id: Any, run_id: UUID) -> Any:
    from core.models.orchestration import OrchestrationRun

    return db.query(OrchestrationRun).filter(OrchestrationRun.id == run_id,
                                             OrchestrationRun.workspace_id == workspace_id).first()


def _steps_of(db: Session, run: Any) -> Tuple[List[Any], List[Any]]:
    """The steps of the Mission's plan, in order, and what each waits for."""
    from core.models.orchestration import OrchestrationTask, OrchestrationTaskDependency
    from modules.coordination.mission_ends import live_steps

    tasks = live_steps(db.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id)
                       .order_by(OrchestrationTask.sequence_number).all())
    if not tasks:
        return [], []
    dependencies = (db.query(OrchestrationTaskDependency)
                    .filter(OrchestrationTaskDependency.task_id.in_([t.id for t in tasks])).all())
    return tasks, dependencies


def _too_long(template_def: Dict[str, Any], limit: Optional[int]) -> Optional[Dict[str, Any]]:
    """The refusal when a step's prompt is longer than ``limit``; None without one."""
    if limit is None:
        return None
    for step in template_def["task_templates"]:
        if len(step["description_pattern"]) > limit:
            return _refused(PROMPT_TOO_LONG.format(sequence=step["sequence"], limit=limit), HTTP_BAD_REQUEST)
    return None


def save_mission_as_playbook(db: Session, workspace_id: Any, run_id: UUID, made: Dict[str, Any], *,
                             prompt_limit: Optional[int] = None) -> Dict[str, Any]:
    """Save the completed Mission ``run_id`` of the workspace as a Playbook (see the module). ``made`` holds the
    Playbook's ``name``, ``description`` and ``tags`` and who made it (``created_by``, ``created_by_user_id``).
    With ``prompt_limit`` a step whose prompt is longer is refused and nothing is saved."""
    from core.models.orchestration_enums import RunState
    from services.workflow_engine import doors

    run = _mission(db, workspace_id, run_id)
    if run is None:
        return _refused(NOT_FOUND, HTTP_NOT_FOUND)
    if of_a_workflow := doors.refusal(run):  # PRD-320 rule 11
        return _refused(of_a_workflow, HTTP_CONFLICT)
    if RunState(run.state) != RunState.COMPLETED:
        return _refused(NOT_COMPLETED.format(state=run.state), HTTP_BAD_REQUEST)
    tasks, dependencies = _steps_of(db, run)
    if not tasks:
        return _refused(NO_TASKS, HTTP_BAD_REQUEST)
    template_def = extract_routine_template(tasks, dependencies, run.goal or "")
    refusal = _too_long(template_def, prompt_limit)
    if refusal is not None:
        return refusal
    template_def = {**template_def, "id": unique_slug(db, made["name"])}
    agents = _agents_of(db, workspace_id, tasks)
    playbook = build_playbook(workspace_id, run, template_def, made, agents)
    db.add(playbook)
    db.flush()
    logger.info("Mission %s saved as Playbook '%s' (template_id=%s, %d steps)", run_id, made["name"],
                template_def["id"], len(tasks))
    return {"success": True, "template_id": template_def["id"], "playbook_id": playbook.id, "name": made["name"],
            "task_count": len(tasks),
            "steps_without_agent": [order for order, agent_id in enumerate(agents, 1) if agent_id is None]}


__all__ = ["DEFAULT_DESCRIPTION", "EXECUTION_CONFIG", "NOT_COMPLETED", "NOT_FOUND", "NO_TASKS", "PROMPT_TOO_LONG",
           "build_playbook", "extract_routine_template", "save_mission_as_playbook", "slugify", "unique_slug"]
