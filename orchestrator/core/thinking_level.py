"""An agent's thinking level: its vocabulary, where it is stored, and the check a write passes.

PRD-293 US-204 built the level for Auto alone (D26). The owner's decision of 18 Dec 2026 amends D26:
every agent may have its own level, stored as its configuration's ``thinking_level`` (Auto's row is one
agent among them; Settings → Auto still sets Auto's). Agent activation sends it to the model through
``core.llm.reasoning_request`` exactly as it sends Auto's. Off or unset sends nothing (D23), so no agent
changes until somebody chooses a level for it.

This module imports nothing from the model clients, so the agent API's request models can use it.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, Mapping, Optional

from pydantic import AfterValidator

OFF = "off"
# The dial's levels, in order (Settings → Auto, the agent's Model tab and every save route's vocabulary).
THINKING_LEVELS = (OFF, "low", "medium", "high")
# The configuration key that holds an agent's level.
THINKING_LEVEL = "thinking_level"
LEVEL_REFUSED = "thinking_level must be one of: " + ", ".join(THINKING_LEVELS) + "."


def stored_thinking_level(agent: Any) -> Optional[str]:
    """The level saved on an agent row (its configuration's ``thinking_level``), or None when it has
    none. Activation reads it for every agent."""
    configuration = getattr(agent, "configuration", None)
    return configuration.get(THINKING_LEVEL) if isinstance(configuration, Mapping) else None


def thinking_level_problem(configuration: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Why a configuration's ``thinking_level`` cannot be saved, or None. Absent or null is no level;
    any other value must be one of ``THINKING_LEVELS``."""
    if not configuration or configuration.get(THINKING_LEVEL) is None:
        return None
    return None if configuration[THINKING_LEVEL] in THINKING_LEVELS else LEVEL_REFUSED


def checked_configuration(configuration: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A request's agent configuration, refused (``ValueError``, a 422 from the route) when its
    thinking level is not one of the dial's."""
    problem = thinking_level_problem(configuration)
    if problem:
        raise ValueError(problem)
    return configuration


# The agent create and update requests' ``configuration``: any keys, with the thinking level checked.
AgentConfiguration = Annotated[Optional[Dict[str, Any]], AfterValidator(checked_configuration)]

__all__ = ["AgentConfiguration", "LEVEL_REFUSED", "OFF", "THINKING_LEVEL", "THINKING_LEVELS", "checked_configuration",
           "stored_thinking_level", "thinking_level_problem"]
