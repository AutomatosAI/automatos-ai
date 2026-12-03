"""PRD-290 §5.3 (US-104, D6): which agents write a module's records through the record tools.

The reads (``platform_list_module_records``, ``platform_get_module_record``) are any agent's, as the person who
asked. The writes (``platform_create_module_record``, ``platform_change_module_record``) are two kinds of agent's:

* **the module's own agents**: an agent of this workspace the module brought when it was switched on, that is a
  workspace copy whose ``cloned_from_id`` is one of the module's source rows (``owner_type`` ``module``,
  ``owner_id`` the module's id). It is read by ``module_paused.module_of``, the link switching a module off and on
  pauses and resumes its copies by;
* **Auto**: the workspace's own Auto row (``orchestrator_auto_agent.is_workspace_auto``).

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
from services.module_host.module_paused import module_of
from services.module_host.records.access import FORBIDDEN
from services.module_host.records.reach import RecordsProblem
from services.orchestrator_auto_agent import is_workspace_auto

NOT_A_WRITER = ("Only {module}'s own agents and Auto can change its records. Ask one of them, or change it on the "
                "module's page.")


def calling_agent(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Any]:
    """The server's agent for the call, as a row of this workspace (the columns the check and the writer read),
    or None."""
    agent_id = params.get(AGENT_PARAM)
    if not isinstance(agent_id, int) or isinstance(agent_id, bool):
        return None
    return (db.query(Agent.id, Agent.name, Agent.workspace_id, Agent.is_system_agent, Agent.slug,
                     Agent.cloned_from_id)
            .filter(Agent.id == agent_id, Agent.workspace_id == workspace_id)
            .first())


def writes_records_of(db: Session, agent: Optional[Any], module_id: str) -> bool:
    """Whether ``agent`` (a row ``calling_agent`` read, or None) may write the records of ``module_id``."""
    if agent is None:
        return False
    return is_workspace_auto(agent) or module_of(db, agent, Agent) == module_id


def require_record_writer(db: Session, workspace_id: Any, params: Mapping[str, Any], module_id: str) -> Any:
    """The call's agent row (read once: the writer names it) when it may write the records of ``module_id``;
    ``RecordsProblem`` otherwise."""
    agent = calling_agent(db, workspace_id, params)
    if not writes_records_of(db, agent, module_id):
        raise RecordsProblem(FORBIDDEN, NOT_A_WRITER.format(module=module_id))
    return agent


__all__ = ["NOT_A_WRITER", "calling_agent", "require_record_writer", "writes_records_of"]
