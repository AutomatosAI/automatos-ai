"""An agent's step. It becomes a Mission step when it is ready, so today's dispatcher runs it. The engine reads the answer.

The agent was fixed when the run started. It is given its brief and nothing that says it may decide the run's path."""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.core import Agent
from core.models.orchestration import OrchestrationTask
from core.models.orchestration_enums import ActorType, TaskState, TaskType
from services.orchestration_board_bridge import create_task_board_task
from services.orchestration_state import transition_task
from services.workflow_engine import journal
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.kinds import fit, in_words
from services.workflow_engine.format.spec import Step
from services.workflow_engine.marks import ACTOR, STEP_KEY
from services.workflow_engine.moving import Moving
from services.workflow_engine.picture.say import plain

ACTIVE = "active"
# How often an agent is asked again when its answer does not have the parts the file asks for.
TRIES = 3
ANSWER = "\n\nEnd your answer with one JSON object that has exactly these parts, and nothing after it: {parts}"
AGAIN = "\n\nYour last answer could not be used: {why}"


def go(moving: Moving, step: Step) -> None:
    task = _task(moving.db, moving.entry(step["id"]).get("task"))
    if task is None:
        _start(moving, step)
    elif task.state == TaskState.VERIFIED.value:
        _read(moving, step, task)
    elif task.state in (TaskState.FAILED.value, TaskState.SKIPPED.value):
        moving.fails(step["id"], task.failure_detail or "The agent did not finish")
    elif task.state == TaskState.QUEUED.value and not is_here(moving.db, moving.run.agents[step["id"]]):
        moving.waits(step["id"], f"The agent {step['agent']} is not here, or is switched off", stuck=True)


def is_here(db: Session, agent_id: int) -> bool:
    return db.query(Agent.id).filter(Agent.id == agent_id, Agent.status == ACTIVE).first() is not None


def _task(db: Session, task_id: Optional[str]) -> Optional[OrchestrationTask]:
    return db.get(OrchestrationTask, task_id) if task_id else None


def _start(moving: Moving, step: Step, problem: Optional[str] = None) -> None:
    agent = moving.run.agents[step["id"]]
    if not is_here(moving.db, agent):
        moving.waits(step["id"], f"The agent {step['agent']} is not here, or is switched off", stuck=True)
        return
    task = OrchestrationTask(
        run_id=moving.mission.id, title=step["title"], description=_brief(moving, step, problem), agent_role=step["agent"],
        task_type=TaskType.LLM_GENERATION.value, sequence_number=moving.graph.order.index(step["id"]) + 1,
        state=TaskState.PENDING.value, state_type="initial",
        input_context={"pinned_agent_id": agent, STEP_KEY: step["id"]})
    moving.db.add(task)
    moving.db.flush()
    transition_task(moving.db, task, TaskState.QUEUED, ActorType.COORDINATOR, ACTOR, "Its turn has come")
    card = create_task_board_task(moving.db, moving.mission, task)
    if card is not None:
        card.sla_deadline = None
    moving.write(step["id"], state=journal.WORKING, task=str(task.id), agent=agent, why=None, stuck=None, since=None,
                 began=moving.entry(step["id"]).get("began") or moving.now.isoformat())


def _brief(moving: Moving, step: Step, problem: Optional[str]) -> str:
    brief = moving.filled(step["does"])
    if "gives" in step:
        brief += ANSWER.format(parts=in_words(step["gives"]))
    return brief + AGAIN.format(why=problem) if problem else brief


def _read(moving: Moving, step: Step, task: OrchestrationTask) -> None:
    said = task.output or ""
    try:
        gave = answer_in(said, step["gives"]) if "gives" in step else {"text": said}
    except WrongType as problem:
        tries = moving.entry(step["id"]).get("tries", 0) + 1
        if tries >= TRIES:
            moving.fails(step["id"], f"{step['agent']} was asked {tries} times for {' and '.join(map(plain, step['gives']))}, and did not give it in the form that was asked")
            return
        moving.write(step["id"], tries=tries, task=None)
        _start(moving, step, str(problem))
        return
    moving.done(step["id"], gave, said=said if "gives" in step else None, tries=None)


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
