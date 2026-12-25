"""What the Missions tick does differently with a workflow's Mission. It runs the agent steps, and nothing else: the engine
starts them, reads their answers and ends the run."""
from __future__ import annotations

from typing import Any, List, Sequence

from sqlalchemy import exists, false, func, or_

from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import TaskState
from services.workflow_engine.agents import cannot_take_a_step
from services.workflow_engine.marks import KEY, is_workflow_run

_OVER = (TaskState.VERIFIED.value, TaskState.FAILED.value, TaskState.SKIPPED.value)


def has_agent_work() -> Any:
    """A filter: every Mission, but a workflow's only while one of its agent steps is not over. A run that waits for a person
    costs the tick nothing."""
    working = exists().where(OrchestrationTask.run_id == OrchestrationRun.id, OrchestrationTask.state.notin_(_OVER))
    return or_(~func.coalesce(OrchestrationRun.config.has_key(KEY), false()), working)


def with_their_own_agent(run: Any, tasks: List[Any], agents: Sequence[Any]) -> List[Any]:
    """``tasks`` that may be given out. A workflow's step goes to its own agent or to nobody: when that agent was switched
    off, the usual matching would pick another, and one that was made a Claude Code session since has a shell of its own."""
    if not is_workflow_run(run):
        return tasks
    here = {agent.id for agent in agents if cannot_take_a_step(agent, agent.name) is None}
    return [task for task in tasks if (task.input_context or {}).get("pinned_agent_id") in here]
