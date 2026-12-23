"""PRD-290 §5.3 (US-104, D6) and PRD-297 §5.1 (US-101): which agents write a module's records through the record tools.

The reads (``platform_list_module_records``, ``platform_get_module_record``) are any agent's, as the person who
asked. The writes (``platform_create_module_record``, ``platform_change_module_record``) are for agents that work
with the module (``services.module_host.agent_modules.agent_works_with``):

* **the module's own agents**: a workspace copy whose ``cloned_from_id`` is one of the module's source rows
  (``module_paused.module_of``);
* **Auto**: the workspace's own Auto row (``orchestrator_auto_agent.is_workspace_auto``);
* **any agent set to work with the module** (PRD-297 US-101): listed in ``agent.configuration.modules`` by a person
  with ``agents:update``.

The agent is the one the server names for the call (``record_tool_agent``), read in the call's workspace: an agent
of another workspace, or a call that names none, is no writer. A write by any other agent is refused before the
module is read or the write is counted. A writer still acts with the role of the person who asked, and within the
turn's bound (``module_record_turns``).

The tool listing is per workspace (``module_categories``: one answer a turn, by category), so the two writes stay
listed for every agent while a module is on; this check is where an agent that is no writer is told so.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.core import Agent
from modules.tools.discovery.record_tool_agent import AGENT_PARAM
from services.module_host.agent_modules import agent_works_with
from services.module_host.records.access import FORBIDDEN
from services.module_host.records.reach import RecordsProblem

NOT_A_WRITER = (
    "This agent does not work with {module}, so it can't change its records; a workspace manager can add "
    "{module} on the agent's page, under Tools."
)


def calling_agent(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Any]:
    """The server's agent for the call, as a row of this workspace (the columns the check and the writer read),
    or None."""
    agent_id = params.get(AGENT_PARAM)
    if not isinstance(agent_id, int) or isinstance(agent_id, bool):
        return None
    return (db.query(Agent.id, Agent.name, Agent.workspace_id, Agent.is_system_agent, Agent.slug,
                     Agent.cloned_from_id, Agent.configuration)
            .filter(Agent.id == agent_id, Agent.workspace_id == workspace_id)
            .first())


def writes_records_of(db: Session, agent: Optional[Any], module_id: str) -> bool:
    """Whether ``agent`` (a row ``calling_agent`` read, or None) may write the records of ``module_id``."""
    return agent_works_with(db, agent, module_id)


def require_record_writer(db: Session, workspace_id: Any, params: Mapping[str, Any], module_id: str) -> Any:
    """The call's agent row (read once: the writer names it) when it may write the records of ``module_id``;
    ``RecordsProblem`` otherwise."""
    agent = calling_agent(db, workspace_id, params)
    if not writes_records_of(db, agent, module_id):
        raise RecordsProblem(FORBIDDEN, NOT_A_WRITER.format(module=module_id))
    return agent


__all__ = ["NOT_A_WRITER", "calling_agent", "require_record_writer", "writes_records_of"]
