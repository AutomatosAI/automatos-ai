"""PRD-299 wave 4: how the agents' history reads and the heartbeat actions read their arguments.

- ``agent_id`` is a whole number (an int, never a bool, or a text of digits): ``7.9`` and ``"7.0"`` are refused,
  never read as agent 7. It names an agent of the call's workspace; another workspace's agent answers exactly
  as one that does not exist.
- ``limit`` is a whole number from 1 to the action's most; left out (or sent as null) it is the action's default.

Every caller is held to these, on every turn.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

AGENT_ID = "agent_id"
AGENT_ID_REQUIRED = "agent_id is required: platform_list_agents gives each agent's id."
NOT_AN_ID = "agent_id must be a whole number, got {said!r}."
NOT_FOUND = "No agent with that id in this workspace."
LIMIT_RANGE = "limit must be a whole number from 1 to {most}."


def whole_number(said: Any) -> Optional[int]:
    """The whole number ``said`` is: an int (never a bool) or a text of ASCII digits; None for anything else."""
    if isinstance(said, bool):
        return None
    if isinstance(said, int):
        return said
    if isinstance(said, str) and said.isascii() and said.isdigit():
        return int(said)
    return None


def agent_number(said: Any) -> Tuple[Optional[int], Optional[str]]:
    """(the agent id ``said`` names, None) or (None, the refusal's sentence)."""
    if said is None or said == "":
        return None, AGENT_ID_REQUIRED
    number = whole_number(said)
    if number is None or number < 1:
        return None, NOT_AN_ID.format(said=said)
    return number, None


def bounded_limit(said: Any, default: int, most: int) -> Tuple[Optional[int], Optional[str]]:
    """(the limit asked, or ``default`` when none is, None) or (None, the refusal's sentence)."""
    if said is None:
        return default, None
    number = whole_number(said)
    if number is None or not 1 <= number <= most:
        return None, LIMIT_RANGE.format(most=most)
    return number, None


def agent_of(db: Any, workspace_id: Any, agent_id: int) -> Any:
    """The workspace's agent ``agent_id``, or None (another workspace's, or none)."""
    from core.models import Agent

    return db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).first()


__all__ = ["AGENT_ID", "AGENT_ID_REQUIRED", "LIMIT_RANGE", "NOT_AN_ID", "NOT_FOUND", "agent_number", "agent_of",
           "bounded_limit", "whole_number"]
