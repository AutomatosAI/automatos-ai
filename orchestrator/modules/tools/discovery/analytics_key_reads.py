"""PRD-299 US-301 (analytics): what a server key's turn reads through the analytics actions.

The analytics actions answer with counts, sums and averages over the workspace's model calls (``llm_usage``)
and its runs (``workflow_executions``). Neither table carries a team or a person, so a key holding
``analytics:read`` reads those numbers as the owner does. Two answers also carry something of another
category, and on a server key's turn each is read by that category's rule:

- ``platform_workspace_stats`` counts the workspace's documents. A key counts only the documents it can read:
  those no team limits and no person keeps (``services.document_key_access.reachable_clause``, the rule
  ``GET /api/documents`` holds a key to), so the count says nothing of a document the key cannot list.
- ``platform_get_agent_ranking`` names each agent and gives its type. An agent's name and type are the agents
  category's: a key reads them only where it also holds ``agents:read``. Otherwise each row is the agent's id
  and its numbers, as ``platform_get_cost_breakdown`` and ``platform_workspace_stats`` give an agent, and a
  ranking asked by name or by type is ranked by the handler's default, so the rows' order says nothing of either.

Any other turn reads both answers exactly as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping, Tuple

Handler = Callable[..., Awaitable[Dict[str, Any]]]

AGENT_NAMING_FIELDS = ("name", "agent_type")  # the agents category's, in a ranking row
RANKED_ROWS = "agent_rankings"
RANKED_BY = "metric"  # the ranking's parameter naming the field its rows are ordered by
TOP_ROW = "top_performer"
NO_FILTERS: Tuple[Any, ...] = ()


def documents_a_key_counts() -> Tuple[Any, ...]:
    """The filters a document count adds on this turn: on a server key's, the rule of the documents a key can
    read; on any other turn, none."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return NO_FILTERS
    from services.document_key_access import reachable_clause

    return (reachable_clause(),)


def _names_agents() -> bool:
    """Whether this turn reads an agent's name and type: any turn but a server key's, and a server key's
    whose key also holds ``agents:read``."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads, server_key_turn

    return not server_key_turn() or key_reads(AGENTS_READ)


def _unnamed(row: Any) -> Any:
    """A ranking row without the agent's name and type; anything else, as it is."""
    if not isinstance(row, Mapping):
        return row
    return {key: value for key, value in row.items() if key not in AGENT_NAMING_FIELDS}


def ranking_as_a_key_reads_it(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` (``platform_get_agent_ranking``'s) as this turn reads it: on a server key's turn without
    ``agents:read``, each row and the top performer with the agent's id and numbers only, in a new dict; on
    any other turn, ``answer`` itself."""
    if _names_agents() or not isinstance(answer, Mapping):
        return answer
    rows = answer.get(RANKED_ROWS)
    seen = {**answer}
    if isinstance(rows, list):
        seen[RANKED_ROWS] = [_unnamed(row) for row in rows]
    if TOP_ROW in answer:
        seen[TOP_ROW] = _unnamed(answer[TOP_ROW])
    return seen


def ranked_by_numbers(params: Dict[str, Any]) -> Dict[str, Any]:
    """``params`` (the ranking's) as this turn may ask them: on a server key's turn without ``agents:read``, a
    ranking asked by an agent's name or type is asked by the handler's default instead, in a new dict, so the
    order of the rows says nothing of either; on any other turn, and for any other field, ``params`` itself."""
    if _names_agents() or not isinstance(params, Mapping) or params.get(RANKED_BY) not in AGENT_NAMING_FIELDS:
        return params
    return {key: value for key, value in params.items() if key != RANKED_BY}


def agents_named_by_scope(handler: Handler) -> Handler:
    """Wrap ``handler`` (the agent ranking) so it is asked by ``ranked_by_numbers`` and its answer is read by
    ``ranking_as_a_key_reads_it``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return ranking_as_a_key_reads_it(await handler(db, workspace_id, ranked_by_numbers(params)))
    return wrapped


__all__ = ["agents_named_by_scope", "documents_a_key_counts", "ranked_by_numbers", "ranking_as_a_key_reads_it"]
