"""PRD-299 wave 4 (analytics): what a server key holding ``analytics:read`` reads of ``platform_get_llm_usage``.

The action groups the workspace's model calls (``services.llm_usage.reads.usage_groups``). ``llm_usage`` carries no
team and no person, so a key reads the counts, tokens, cost, errors and latency of every group, as the owner does.
Two groupings name something of another category, and on a server key's turn each is read by that category's rule:

- ``group_by=agent``: each row's key is the agent's id, and its ``label`` is the agent's name (or the name stamped
  on a deleted agent's rows). A key reads the name only where it also holds ``agents:read``; otherwise the row
  has no ``label``.
- ``group_by=execution``: each row's key is the id of the work that spent (``mission:<id>``, ``board_task:<id>``, a
  Playbook run's ``exec-<id>``, ``chat:<id>``, ``session:<id>`` and others). A run's id is not an analytics read,
  so a key reads a Mission's id only with ``missions:read``, a ticket's only with ``tasks:read`` and a Playbook
  run's only with ``playbooks:read``. Every other row is folded into one row per kind (``EXECUTION_KINDS``): a
  chat and a session are a person's, and every other id is always folded. A folded row sums its rows' counts,
  tokens, cost and errors, and its latency is their average weighted by their calls.

Counts still count every per-call row of the workspace. Pure: a new answer, built from the one the handler gives.
Every other turn reads the answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from core.auth.scopes import AGENTS_READ, MISSIONS_READ, PLAYBOOKS_READ, TASKS_READ

Handler = Callable[..., Awaitable[Dict[str, Any]]]

GROUPS = "groups"
AGENT_GROUPING, EXECUTION_GROUPING = "agent", "execution"
AGENT_NAME = "label"  # an agent row's name
OTHER_KIND = "other"
# (the id's prefix, the scope that reads the id, the kind a row is folded into without it)
KEPT_WITH_A_SCOPE: Tuple[Tuple[str, str, str], ...] = (
    ("mission:", MISSIONS_READ, "mission"),
    ("board_task:", TASKS_READ, "board_task"),
    ("exec-", PLAYBOOKS_READ, "playbook_run"),
)
# (the id's prefix, the kind a row is always folded into): a person's chat or session
ALWAYS_FOLDED: Tuple[Tuple[str, str], ...] = (("chat:", "chat"), ("session:", "session"))
EXECUTION_KINDS = tuple(kind for _, _, kind in KEPT_WITH_A_SCOPE) + tuple(kind for _, kind in ALWAYS_FOLDED) + (
    OTHER_KIND,)
SUMMED = ("request_count", "input_tokens", "output_tokens", "total_tokens", "total_cost", "cache_read_tokens",
          "cache_write_tokens", "error_count")
LATENCY = "avg_latency_ms"
ROUTE_FIELDS = ("model_id", "provider", "provider_label", "billing", "label")


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _key_reads(scope: str) -> bool:
    from core.security.surface import key_reads

    return key_reads(scope)


def execution_kind(key: Any) -> Tuple[str, Optional[str]]:
    """The kind of work an execution id names, and the scope that reads the id itself (None: no scope does)."""
    text = str(key)
    for prefix, scope, kind in KEPT_WITH_A_SCOPE:
        if text.startswith(prefix):
            return kind, scope
    for prefix, kind in ALWAYS_FOLDED:
        if text.startswith(prefix):
            return kind, None
    return OTHER_KIND, None


def shown_execution_key(key: Any, reads: Callable[[str], bool]) -> str:
    """The key a server key reads for an execution row: the id where ``reads`` its scope, else its kind."""
    kind, scope = execution_kind(key)
    return str(key) if scope is not None and reads(scope) else kind


def _latency(rows: List[Mapping[str, Any]]) -> Optional[float]:
    """The rows' average latency weighted by their calls; None when no row has one."""
    timed = [(row[LATENCY], int(row.get("request_count") or 0)) for row in rows if row.get(LATENCY) is not None]
    calls = sum(count for _, count in timed)
    if not timed or calls <= 0:
        return None
    return sum(float(latency) * count for latency, count in timed) / calls


def folded_row(key: str, rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """One row under ``key`` that sums ``rows`` (see the module); it names no route."""
    summed = {field: sum(row.get(field) or 0 for row in rows) for field in SUMMED}
    return {"key": key, **summed, LATENCY: _latency(rows), **{field: None for field in ROUTE_FIELDS}}


def executions_as_a_key_reads_them(rows: List[Mapping[str, Any]], reads: Callable[[str], bool]) -> List[Dict[str, Any]]:
    """Execution rows as a key reads them: a row whose id the key reads as it is, every other folded into its
    kind; costliest first, then by tokens."""
    shown: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        shown.setdefault(shown_execution_key(row.get("key"), reads), []).append(row)
    out = [dict(members[0]) if len(members) == 1 and members[0].get("key") == key else folded_row(key, members)
           for key, members in shown.items()]
    return sorted(out, key=lambda row: (-(row.get("total_cost") or 0), -(row.get("total_tokens") or 0)))


def agents_as_a_key_reads_them(rows: List[Mapping[str, Any]], reads: Callable[[str], bool]) -> List[Dict[str, Any]]:
    """Agent rows as a key reads them: each with the agent's name only where it holds ``agents:read``."""
    if reads(AGENTS_READ):
        return [dict(row) for row in rows]
    return [{field: value for field, value in row.items() if field != AGENT_NAME} for row in rows]


def usage_as_a_key_reads_it(answer: Mapping[str, Any], reads: Callable[[str], bool]) -> Dict[str, Any]:
    """``platform_get_llm_usage``'s answer as a server key reads it (see the module), in a new dict."""
    rows = answer.get(GROUPS)
    if not answer.get("success") or not isinstance(rows, list):
        return dict(answer)
    kept = [row for row in rows if isinstance(row, Mapping)]
    if answer.get("group_by") == AGENT_GROUPING:
        return {**answer, GROUPS: agents_as_a_key_reads_them(kept, reads)}
    if answer.get("group_by") == EXECUTION_GROUPING:
        return {**answer, GROUPS: executions_as_a_key_reads_them(kept, reads)}
    return dict(answer)


def usage_read_by_scope(handler: Handler) -> Handler:
    """Wrap ``get_llm_usage``: on a server key's turn its answer as ``usage_as_a_key_reads_it`` gives it; every
    other turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        return usage_as_a_key_reads_it(answer, _key_reads) if _server_key_turn() else answer
    return wrapped


__all__ = ["EXECUTION_KINDS", "agents_as_a_key_reads_them", "execution_kind", "executions_as_a_key_reads_them",
           "folded_row", "shown_execution_key", "usage_as_a_key_reads_it", "usage_read_by_scope"]
