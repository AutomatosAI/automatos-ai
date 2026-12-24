"""The active roster as plain values, for the classifier.

AutoBrain reads the roster once per message, then may wait on a model for seconds. The database
connection goes back to the pool for that wait, which expires every row its session loaded: reading a
name off such a row afterwards would load it again, one query for each agent. ``RosterAgent`` holds
what the readers of the roster use (``auto_decisions``, ``handoffs``, ``addressed_agents``, the name match
and the list of agents that share a name, ``agent_refs.candidate``), so nothing is read twice.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable, Optional, Tuple


@dataclasses.dataclass(frozen=True)
class RosterAgent:
    """One active agent of the workspace, as the classifier and the hand-off rules read it."""

    id: Optional[int] = None
    name: Optional[str] = None
    slug: Optional[str] = None
    job_title: Optional[str] = None
    role: Optional[str] = None
    team: Optional[str] = None
    agent_type: Optional[str] = None
    description: Optional[str] = None
    configuration: Any = None
    is_system_agent: bool = False


_FIELDS = tuple(field.name for field in dataclasses.fields(RosterAgent))


def roster_rows(agents: Iterable[Any]) -> Tuple[RosterAgent, ...]:
    """``agents`` (rows) as plain values, in their order. A field a row does not have keeps its default."""
    return tuple(
        RosterAgent(**{name: getattr(agent, name) for name in _FIELDS if hasattr(agent, name)}) for agent in agents
    )


__all__ = ["RosterAgent", "roster_rows"]
