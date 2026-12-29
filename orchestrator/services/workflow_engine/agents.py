"""An agent's step. It becomes a Mission step when it is ready, so today's dispatcher runs it. The engine reads the answer.

The agent was fixed when the run started. It is given its brief and nothing that says it may decide the run's path."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.cli_runtime import is_cli_agent
from core.models.core import Agent
from core.models.orchestration import OrchestrationTask
from core.models.orchestration_enums import ActorType, TaskState, TaskType
from services.orchestration_board_bridge import create_task_board_task
from services.orchestration_state import transition_task
from services.workflow_engine import approvals, changed, journal, repeat, words
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.kinds import LIST_OF, NUMBER, ONE_OF, TEXT, TIME, YES_NO, fit
from services.workflow_engine.format.spec import Step
from services.workflow_engine.marks import ACTOR, STEP_KEY
from services.workflow_engine.moving import Moving

ACTIVE = "active"
# How often an agent is asked again when its answer does not have the parts the file asks for.
TRIES = 3
TITLE_CHARS = 500
ANSWER = (
    "\n\nEnd your answer with one valid JSON object containing exactly these keys (use commas between "
    "fields, double-quoted keys, and JSON booleans true/false — never \"yes\"/\"no\" — for boolean fields), "
    "and nothing after it: {parts}"
)
AGAIN = (
    "\n\nYour last answer could not be used: {why}. "
    "Return valid JSON with commas between fields and JSON booleans true or false (not strings)."
)
SANDBOX_BRIEF = (
    "\n\nIsolated coding sandbox:\n"
    "- Your sandbox session is provisioned and bound automatically for app '{app_ref}' on branch '{branch}' ({mode}).\n"
    "- Use sandbox_exec and sandbox_read_artifacts directly (session_id is pinned automatically; do not create or destroy sandboxes).\n"
    "- Pass sandbox_exec's command as an argv array of strings (for example [\"python3\", \"-m\", \"pytest\", \"-q\"]).\n"
    "- Stopping is a good answer: if you cannot complete the work safely or clearly, say so plainly instead of guessing."
)


def go(moving: Moving, step: Step) -> None:
    task = _task(moving.db, moving.entry(step["id"]).get("task"))
    if task is None:
        _start(moving, step, moving.entry(step["id"]).get("retry_problem"))
        return
    if task.state == TaskState.VERIFIED.value:
        _read(moving, step, task)
    elif task.state in (TaskState.FAILED.value, TaskState.SKIPPED.value):
        moving.fails(step["id"], task.failure_detail or "The agent did not finish")
    elif task.state == TaskState.QUEUED.value and (why := _why_not(moving, step)):
        moving.waits(step["id"], why, stuck=True)
    elif moving.state(step["id"]) == journal.WAITING:  # its agent is back, and has the step
        moving.write(step["id"], state=journal.WORKING, why=None, stuck=None, since=None)


def cannot_take_a_step(agent: Optional[Agent], name: str) -> Optional[str]:
    """Why this agent may not work in a workflow now. A session has a shell and sign-ins of its own, which nothing here holds
    back, so it could change things that no one approved."""
    if agent is None or agent.status != ACTIVE:
        return f"The agent {name} is not here, or is switched off"
    if is_cli_agent(agent.configuration):
        return f"{name} runs as a Claude Code session, which has a shell of its own, so it cannot take a step of a workflow"
    return None


def _named(step: Step) -> str:
    """The outer step in the file. ``step`` may be a ``for_each`` copy or a ``repeat`` inner step."""
    return repeat.outer_id(step["id"])


def agent_of(moving: Moving, step: Step) -> int:
    return moving.run.agents[repeat.agent_key(step["id"])]


def _why_not(moving: Moving, step: Step) -> Optional[str]:
    agent = moving.db.get(Agent, agent_of(moving, step), populate_existing=True)
    return cannot_take_a_step(agent, step["agent"])


def _task(db: Session, task_id: Optional[str]) -> Optional[OrchestrationTask]:
    return db.get(OrchestrationTask, task_id) if task_id else None


def _sandbox_spec(moving: Moving, step: Step) -> Optional[Dict[str, Any]]:
    raw = step.get("sandbox")
    if not isinstance(raw, Mapping):
        return None
    app_ref = str(moving.filled(raw["app"], step["id"])).strip()
    allow_write = raw.get("write") is True
    if raw.get("branch"):
        branch = str(moving.filled(raw["branch"], step["id"])).strip()
    elif allow_write:
        slug = re.sub(r"[^a-z0-9-]+", "-", _named(step).lower()).strip("-") or "work"
        run_short = str(moving.run.id).replace("-", "")[:12]
        branch = f"automatos/task-{run_short}-{slug}"
    else:
        branch = ""
    return {
        "app_ref": app_ref,
        "branch": branch,
        "allow_write": allow_write,
        "workflow_run_id": str(moving.run.id),
        "workspace_id": str(moving.run.workspace_id),
        "step_id": step["id"],
    }


def _start(moving: Moving, step: Step, problem: Optional[str] = None) -> None:
    if moving.changes(step) and not approvals.cleared(moving, step):
        if problem is not None:
            moving.write(step["id"], retry_problem=problem)
        return
    agent = agent_of(moving, step)
    if why := _why_not(moving, step):
        moving.waits(step["id"], why, stuck=True)
        return
    sbx_spec = _sandbox_spec(moving, step)
    input_context: Dict[str, Any] = {
        "pinned_agent_id": agent,
        STEP_KEY: step["id"],
        "workflow_run_id": str(moving.run.id),
    }
    if sbx_spec is not None:
        input_context["workflow_sandbox"] = sbx_spec
    if moving.changes(step):
        moving.write(step["id"], rests_on=approvals.rests_on(moving, step))
    task = OrchestrationTask(
        run_id=moving.mission.id, title=step["title"][:TITLE_CHARS], description=_brief(moving, step, problem, sbx_spec),
        agent_role=step["agent"], task_type=TaskType.LLM_GENERATION.value,
        sequence_number=moving.graph.order.index(_named(step)) + 1,
        state=TaskState.PENDING.value, state_type="initial",
        input_context=input_context)
    moving.db.add(task)
    moving.db.flush()
    transition_task(moving.db, task, TaskState.QUEUED, ActorType.COORDINATOR, ACTOR, "Its turn has come")
    card = create_task_board_task(moving.db, moving.mission, task)
    if card is not None:
        card.sla_deadline = None
    moving.write(step["id"], state=journal.WORKING, task=str(task.id), agent=agent, why=None, stuck=None, since=None,
                 retry_problem=None, began=moving.entry(step["id"]).get("began") or moving.now.isoformat())


def _json_type(kind: Any) -> str:
    if isinstance(kind, Mapping):
        if ONE_OF in kind:
            return "one of " + ", ".join(json.dumps(v) for v in kind[ONE_OF])
        if LIST_OF in kind:
            return f"JSON array of {_json_type(kind[LIST_OF])}"
        return "JSON object {" + ", ".join(f'"{k}": {_json_type(v)}' for k, v in kind.items()) + "}"
    if kind == YES_NO:
        return "JSON boolean (true or false)"
    if kind == TEXT:
        return "JSON string"
    if kind == NUMBER:
        return "JSON number"
    if kind == TIME:
        return "ISO-8601 timestamp string with timezone"
    return str(kind)


def _json_parts(gives: Mapping[str, Any]) -> str:
    return ", ".join(f'"{name}": {_json_type(kind)}' for name, kind in gives.items())


def _brief(moving: Moving, step: Step, problem: Optional[str], sbx_spec: Optional[Mapping[str, Any]] = None) -> str:
    brief = moving.filled(step["does"], step["id"])
    if sbx_spec is not None:
        mode = "push enabled to this branch only" if sbx_spec.get("allow_write") else "read-only"
        branch_label = sbx_spec["branch"] or "default branch"
        brief += SANDBOX_BRIEF.format(app_ref=sbx_spec["app_ref"], branch=branch_label, mode=mode)
    if "gives" in step:
        brief += ANSWER.format(parts=_json_parts(step["gives"]))
    return brief + AGAIN.format(why=problem) if problem else brief


def _read(moving: Moving, step: Step, task: OrchestrationTask) -> None:
    said = task.output or ""
    try:
        gave = answer_in(said, step["gives"]) if "gives" in step else {"text": said}
    except WrongType as problem:
        tries = moving.entry(step["id"]).get("tries", 0) + 1
        if tries >= TRIES:
            moving.fails(step["id"], f"{step['agent']} was asked {tries} times for {' and '.join(map(words.plain, step['gives']))}, and did not give it in the form that was asked")
            return
        moving.write(step["id"], tries=tries, task=None, retry_problem=str(problem))
        _start(moving, step, str(problem))
        return
    if moving.changes(step):
        changed.made(moving, step, by=None, gave=gave, agent=agent_of(moving, step))
        moving.looks.append(moving.now)
    moving.done(step["id"], gave, said=said if "gives" in step else None, tries=None, retry_problem=None)


def answer_in(said: str, gives: Mapping[str, Any]) -> Dict[str, Any]:
    """The last JSON object in ``said``, with its parts of the right kinds. Raises ``WrongType``."""
    found: Optional[Dict[str, Any]] = None
    decoder, at = json.JSONDecoder(), said.find("{")
    while at != -1:
        try:
            value, end = decoder.raw_decode(said, at)
        except ValueError:
            value, end = None, at + 1
        found = value if isinstance(value, dict) else found
        at = said.find("{", end)
    if found is None:
        raise WrongType("there was no JSON object in it")
    if set(found) != set(gives):
        raise WrongType(f"it needs exactly {', '.join(gives)}, and had {', '.join(map(str, found)) or 'nothing'}")
    return {name: fit(found[name], kind, name) for name, kind in gives.items()}
