"""PRD-299 US-301 (analytics): what a server key's turn reads through the analytics actions.

The analytics actions answer with counts, sums and averages over the workspace's model calls (``llm_usage``)
and its runs: Playbook runs, tickets and legacy workflow runs (``workspace_runs``). The runs are read as counts
and averages only, never a ticket's or a run's own words, so a key holding ``analytics:read`` reads those numbers
as the owner does. Three answers also carry something of another category, and on a server key's turn each is read
by that category's rule:

- ``platform_workspace_stats`` counts the workspace's documents. A key counts only the documents it can read:
  those no team limits and no person keeps (``services.document_key_access.reachable_clause``, the rule
  ``GET /api/documents`` holds a key to), so the count says nothing of a document the key cannot list.
- ``platform_get_agent_ranking`` names each agent and gives its type. An agent's name and type are the agents
  category's: a key reads them only where it also holds ``agents:read``. Otherwise each row is the agent's id
  and its numbers, as ``platform_get_cost_breakdown`` and ``platform_workspace_stats`` give an agent, and a
  ranking asked by name or by type is ranked by the handler's default, so the rows' order says nothing of either.
- ``platform_get_error_rates`` gives its rates by agent type. Without ``agents:read`` a key reads one overall
  entry instead, under ``ALL_AGENT_TYPES``: the runs and failed runs summed over every type, and the rate and
  status worked out from those sums as the handler works out each type's, so no agent type is named.

Any other turn reads these answers exactly as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping, Tuple

Handler = Callable[..., Awaitable[Dict[str, Any]]]

AGENT_NAMING_FIELDS = ("name", "agent_type")  # the agents category's, in a ranking row
RANKED_ROWS = "agent_rankings"
RANKED_BY = "metric"  # the ranking's parameter naming the field its rows are ordered by
TOP_ROW = "top_performer"
ERROR_RATES = "error_rates"  # the error rates' answer, keyed by agent type
ALL_AGENT_TYPES = "all"  # the one key a key that does not read agents is given the error rates under
TOTAL_RUNS, FAILED_RUNS = "total_executions", "failed_executions"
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


def _run_count(entry: Any, field: str) -> int:
    return int(entry.get(field) or 0) if isinstance(entry, Mapping) else 0


def error_rates_as_a_key_reads_them(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` (``platform_get_error_rates``') as this turn reads it: on a server key's turn without
    ``agents:read``, its rates folded into one entry under ``ALL_AGENT_TYPES`` (the runs and failed runs summed,
    the rate and status worked out from the sums), in a new dict; on any other turn, or with no rates to fold,
    ``answer`` itself."""
    if _names_agents() or not isinstance(answer, Mapping):
        return answer
    rates = answer.get(ERROR_RATES)
    if not isinstance(rates, Mapping) or not rates:
        return answer
    from modules.tools.discovery.handlers_analytics_enhanced import error_rate_entry

    total = sum(_run_count(entry, TOTAL_RUNS) for entry in rates.values())
    failed = sum(_run_count(entry, FAILED_RUNS) for entry in rates.values())
    return {**answer, ERROR_RATES: {ALL_AGENT_TYPES: error_rate_entry(total, failed)}}


def agent_types_by_scope(handler: Handler) -> Handler:
    """Wrap ``handler`` (the error rates) so its answer is read by ``error_rates_as_a_key_reads_them``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return error_rates_as_a_key_reads_them(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["ALL_AGENT_TYPES", "agent_types_by_scope", "agents_named_by_scope", "documents_a_key_counts",
           "error_rates_as_a_key_reads_them", "ranked_by_numbers", "ranking_as_a_key_reads_it"]
