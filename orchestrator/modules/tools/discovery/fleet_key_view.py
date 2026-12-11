"""PRD-299 US-103: the floor as platform_fleet_status gives it to a server key holding agents:read.

``platform_fleet_status`` renders ``services.fleet_state.get_fleet_state``, the read-model GET /api/v1/fleet
gives a key holding tasks:read. Under agents:read a key reads each agent's line as the owner does (what
it is doing, its queue, whether the CLI hosts are online, and the anomalies), less what is not the agents
category's:

- what an agent is working on is a board ticket's title (tasks:read) or a Mission step's (missions:read):
  the line says the agent is working, and names the work only when the key also holds that scope;
- an open question is the owner's to answer (approvals are a person's, D3): the line says the agent waits
  for an answer, and the anomalies count the questions in place of naming them;
- what an agent's work cost is the analytics category's: the line gives it only when the key also holds
  the scope the cost actions open (``COST_ACTION``'s in ``core.security.server_key_actions.SCOPE_OF``);
- a CLI host is a person's computer: it is read by number and whether it is online, never by its name.

Pure: a new state, built from the one it is given. Any other turn reads the state as it is.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

BOARD_WORK, MISSION_WORK = "board_task", "mission_task"
COST_FIELD = "cost_24h"
COST_ACTION = "platform_get_cost_breakdown"  # an agent's cost is read under the scope that opens this action


def _scope_of(kind: Any) -> str:
    from core.auth.scopes import MISSIONS_READ, TASKS_READ

    return MISSIONS_READ if kind == MISSION_WORK else TASKS_READ


def _current_seen(current: Any) -> Any:
    """The agent's current work, its title only where the key also reads the work's own category."""
    from core.security.surface import key_reads

    if not isinstance(current, Mapping) or key_reads(_scope_of(current.get("kind"))):
        return current
    return {key: value for key, value in current.items() if key != "title"}


def _reads_cost() -> bool:
    """Whether the key also holds the scope the cost actions open."""
    from core.security.server_key_actions import SCOPE_OF
    from core.security.surface import key_reads

    return key_reads(SCOPE_OF[COST_ACTION])


def _entry_seen(entry: Mapping[str, Any], with_cost: bool) -> Dict[str, Any]:
    """One agent's floor as a key reads it: its work unnamed outside the key's scopes, its questions counted,
    its cost only ``with_cost``."""
    blocked = entry.get("blocked") if isinstance(entry.get("blocked"), Mapping) else {}
    asks = blocked.get("open_asks") or []
    counted = {**blocked, "open_asks": len(asks) if isinstance(asks, (list, tuple)) else 0}
    seen = {**entry, "current": _current_seen(entry.get("current")), "blocked": counted}
    return seen if with_cost else {key: value for key, value in seen.items() if key != COST_FIELD}


def _hosts_seen(hosts: Any) -> Any:
    """The CLI hosts by number and whether each is online; a state that carries none, as it is."""
    if not isinstance(hosts, list):
        return hosts
    return [{"name": str(number), "online": bool(isinstance(host, Mapping) and host.get("online"))}
            for number, host in enumerate(hosts, start=1)]


def fleet_as_a_key_reads_it(state: Mapping[str, Any]) -> Dict[str, Any]:
    """``state`` as a server key's turn reads it (see the module); any other turn's, as it is."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return dict(state)
    agents = state.get("agents") if isinstance(state.get("agents"), list) else []
    with_cost = _reads_cost()
    seen = {**state, "agents": [_entry_seen(entry, with_cost) if isinstance(entry, Mapping) else entry
                                for entry in agents]}
    return {**seen, "hosts": _hosts_seen(state["hosts"])} if "hosts" in state else seen


__all__ = ["fleet_as_a_key_reads_it"]
