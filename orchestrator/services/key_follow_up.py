"""What a passing key does next, the same wherever a key is saved (PRD-287 §4.6, R13 to R16, D8, D9).

``POST /api/keys`` and ``POST /api/keys/{id}/test`` (``api.user_api_keys``) call ``after_a_passing_key`` once
the key is saved and committed, and its check passed. Their answers carry what it returns:

- ``auto_move`` (US-402): Auto moved to the provider's suggested model when it could not run, or why not
  (``services.auto_model_move``);
- ``agents_to_move`` (US-403): the workspace's other agents whose model still cannot be called, by name, for
  "Move them too" (``POST /api/models/agents/move`` with ``to: "default"``). Auto is in ``auto_move``, never
  here; a session agent is never listed. At most ``AGENTS_LISTED_MAX``, and the answer says how many more.

Where the install keeps keys to itself (D14) none of this runs: the routes refuse first, and this answers
None. Neither part ever undoes the key: each failure is logged and answered in plain words.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from core.llm import providers as registry
from core.llm.own_server_models import as_uuid
from services.agents_cannot_run import NOT_CALLABLE_REASONS, AgentRunState, judge_agents
from services.auto_model_move import AutoMove, move_auto_after_key, roll_back

logger = logging.getLogger(__name__)

# The most agents a key's answer names; ``AgentsToMove.total`` counts them all.
AGENTS_LISTED_MAX = 50
LIST_FAILED = "The agents that still cannot run could not be listed just now. See Settings → Models."


@dataclass(frozen=True)
class AgentsToMove:
    """The agents whose model cannot be called after the key, the first ``AGENTS_LISTED_MAX`` of them."""

    agents: Tuple[AgentRunState, ...] = ()
    total: int = 0
    error: Optional[str] = None

    @property
    def more(self) -> int:
        """How many were not listed."""
        return max(self.total - len(self.agents), 0)


@dataclass(frozen=True)
class KeyFollowUp:
    """What a passing key did to Auto, and the agents it offers to move."""

    auto_move: AutoMove
    agents_to_move: AgentsToMove


def agents_to_offer(db: Session, workspace_id: Any) -> AgentsToMove:
    """The workspace's agents (never Auto, never a session agent) whose model cannot be called now (R15).
    Never raises: a failure is logged and answered with ``LIST_FAILED``."""
    try:
        _read, states = judge_agents(db, workspace_id)
    except Exception:  # noqa: BLE001 — logged; the key stays saved, the answer says the list failed
        logger.exception("The agents that cannot run could not be listed after a key in workspace %s", workspace_id)
        roll_back(db)
        return AgentsToMove(error=LIST_FAILED)
    stopped = [state for state in states
               if state.reason is not None and state.reason.code in NOT_CALLABLE_REASONS and not state.agent.is_auto]
    return AgentsToMove(agents=tuple(stopped[:AGENTS_LISTED_MAX]), total=len(stopped))


def after_a_passing_key(db: Session, workspace_id: Any, provider: str) -> Optional[KeyFollowUp]:
    """R13 and R15 after a key of ``provider`` passed in ``workspace_id``, saved and committed already. None
    where a workspace may not use a key of its own (D14), or with no workspace."""
    workspace = as_uuid(workspace_id)
    if workspace is None or not registry.workspace_keys_allowed():
        return None
    auto_move = move_auto_after_key(db, workspace, provider)
    return KeyFollowUp(auto_move=auto_move, agents_to_move=agents_to_offer(db, workspace))


__all__ = ["AGENTS_LISTED_MAX", "LIST_FAILED", "AgentsToMove", "KeyFollowUp", "after_a_passing_key",
           "agents_to_offer"]
