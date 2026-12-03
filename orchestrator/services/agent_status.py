"""The one place an agent's status is set by a person or by an agent's tool (PRD-290 US-103, D4).

``set_agent_status(db, agent, new_status)`` is what the agent update route (``PUT /api/agents/{id}``) and the
``platform_update_agent`` tool both call. It sets the status, or raises ``StatusRefused`` with one sentence and
changes nothing, when the status belongs to the agent's module:

* **A runnable status** (any status the agent factory runs: not one of ``INACTIVE_AGENT_STATUSES``) is refused
  for a workspace's copy of a module's agent while that module is not on in its workspace, or once the install no
  longer holds the module's package. It is keyed on the module, never on the agent's current status: a copy a
  person set inactive while its module was off cannot be set active either.
* **``paused``** is the module's own status. A person may keep it (a form that echoes it back) only while the
  module is off; on any other agent it is refused.
* **Any other status** (inactive and the like) is always allowed: stopping an agent never needs its module.

It fails closed: when the agent's source row says it is a module's, and the module's state can't be read, a
runnable status and ``paused`` are refused (logged with the cause).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.agent_statuses import INACTIVE_AGENT_STATUSES
from core.models.core import Agent
from services.module_host.module_paused import PAUSED, module_is_on, module_of

logger = logging.getLogger(__name__)

STAYS_PAUSED = ("{name} stays paused while its module is off in this workspace. Switch the module on, and its "
                "agents run again.")
PAUSE_IS_THE_MODULES = ("Only a module pauses an agent, while the module is off. To stop {name}, set it "
                        "inactive.")
MODULE_UNREADABLE = ("Whether the module that brought {name} is on could not be checked, so its status was not "
                     "changed. Try again in a moment.")


class StatusRefused(ValueError):
    """A status a person or a tool may not set now; ``message`` is one sentence. Nothing was changed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _module_off(db: Session, agent: Any) -> Optional[bool]:
    """Whether the agent is a module's copy whose module is not on in its workspace; False for any other agent.
    None when the module's state could not be read (logged): the caller fails closed."""
    try:
        module_id = module_of(db, agent, Agent)
        return module_id is not None and not module_is_on(db, agent.workspace_id, module_id)
    except SQLAlchemyError:
        logger.exception("[agent-status] the module of agent %s could not be read", getattr(agent, "id", None))
        return None


def status_refusal(db: Session, agent: Any, new_status: Optional[str]) -> Optional[str]:
    """Why ``agent`` may not be set to ``new_status`` now (module docstring); None when it may."""
    if new_status is None:
        return None
    if new_status != PAUSED and new_status in INACTIVE_AGENT_STATUSES:
        return None
    off = _module_off(db, agent)
    if off is None:
        return MODULE_UNREADABLE.format(name=agent.name)
    if new_status == PAUSED:
        return None if off else PAUSE_IS_THE_MODULES.format(name=agent.name)
    return STAYS_PAUSED.format(name=agent.name) if off else None


def set_agent_status(db: Session, agent: Any, new_status: str) -> None:
    """Set ``agent``'s status to ``new_status``, or raise ``StatusRefused`` and change nothing (module docstring)."""
    refusal = status_refusal(db, agent, new_status)
    if refusal is not None:
        raise StatusRefused(refusal)
    agent.status = new_status


__all__ = ["MODULE_UNREADABLE", "PAUSE_IS_THE_MODULES", "STAYS_PAUSED", "StatusRefused", "set_agent_status",
           "status_refusal"]
