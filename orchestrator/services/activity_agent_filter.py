"""PRD-291 Wave 1 (US-104, D13): the run feed narrowed to one agent (``GET /api/activity/feed?agent_id=``).

``ActivityService.get_feed`` (``services/activity_service.py``, over 800 lines, only threads the id through)
reads this. Each item type is tied to an agent by what its writer stores, never by a column's name:

* **routine**: a ``heartbeat_results`` row with ``source_type`` ``'agent'`` and ``source_id`` the agent's id as
  text, as ``services/heartbeat_service.py`` writes every agent's heartbeat. The workspace watch
  (``source_type`` ``'orchestrator'``) is no agent's.
* **recipe** (a Playbook run): a run in which the agent ran a step. ``api/recipe_executor.py`` saves each step's
  result in ``recipe_executions.step_results`` with its step's ``agent_id``.
* **task**: a ticket assigned to the agent (``board_tasks.assigned_agent_id``), the column the board assigns
  and the agent's runs pick up.
* **chat** (PRD-291 Wave 3, US-306, D24): a chat the agent answered in. Each answered turn records its agent
  in ``chats.last_context['answered_by']`` (``services.chat_answered_by``), the list read here; the chat's
  ``agent`` stays the one that answered last. A chat from before that record has none and is no agent's.
  Rooms are not in the feed (the chat query leaves them out).

Scoping: every query stays on the caller's workspace, and an agent that is not the workspace's (another
workspace's, an unknown id) gives an empty feed of the same shape, the answer an agent with no runs gives,
so it never tells whether the agent exists.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import or_

from core.models.core import BoardTask, Chat, RecipeExecution
from core.security.workspace_scope import agent_in_workspace
from services.chat_answered_by import ANSWERED_BY_FIELD

# The feed's item types an agent's own items are found in, in the feed's order (module docstring).
AGENT_LINKED_TYPES: Tuple[str, ...] = ("chat", "routine", "recipe", "task")


def empty_feed(limit: int, offset: int) -> Dict[str, Any]:
    """The feed's answer with nothing in it."""
    return {"items": [], "total": 0, "limit": limit, "offset": offset}


def agent_feed_types(db: Any, workspace_id: Any, agent_id: int,
                     types: Optional[Sequence[str]]) -> List[str]:
    """The item types to read for one agent's feed, in the feed's order: the asked ``types`` (all when none)
    that are tied to an agent. Empty, so the feed is empty, when the agent is not this workspace's or no
    asked type is tied to an agent."""
    if not agent_in_workspace(db, agent_id, workspace_id):
        return []
    asked = set(types) if types else set(AGENT_LINKED_TYPES)
    return [kind for kind in AGENT_LINKED_TYPES if kind in asked]


def chat_agent_filter(agent_id: Optional[int]) -> tuple:
    """The chats the agent answered in (its id in the chat's recorded ``answered_by``); no condition without
    an agent. The containment value is built from the id as an integer, never from request text."""
    if agent_id is None:
        return ()
    return (Chat.last_context.contains({ANSWERED_BY_FIELD: [int(agent_id)]}),)


def recipe_agent_filter(agent_id: Optional[int]) -> tuple:
    """The Playbook runs in which the agent ran a step; no condition without an agent. A step's ``agent_id``
    is matched as a number and as text, the two ways a Playbook's steps can hold it."""
    if agent_id is None:
        return ()
    return (or_(RecipeExecution.step_results.contains([{"agent_id": agent_id}]),
                RecipeExecution.step_results.contains([{"agent_id": str(agent_id)}])),)


def task_agent_filter(agent_id: Optional[int]) -> tuple:
    """The tickets assigned to the agent; no condition without an agent."""
    if agent_id is None:
        return ()
    return (BoardTask.assigned_agent_id == agent_id,)


def routine_agent_param(agent_id: Optional[int]) -> Optional[str]:
    """The routines query's ``:agent_id``: the id as ``heartbeat_results.source_id`` holds it, or NULL (every
    routine) without an agent."""
    return None if agent_id is None else str(agent_id)


__all__ = [
    "AGENT_LINKED_TYPES",
    "agent_feed_types",
    "chat_agent_filter",
    "empty_feed",
    "recipe_agent_filter",
    "routine_agent_param",
    "task_agent_filter",
]
