"""PRD-299 US-103 (memory): what a key's turn reads of the workspace's memory through the memory tools.

A key has no person and no agent. ``GET /api/memory`` and ``GET /api/memory/search`` (api/widget_memory.py,
PRD-274 Wave 1) give a server key holding ``memory:read`` the workspace's own tier (``mem:{ws}``), less every
fact an audience limits and every fact private to a person (``_for_reader``). On a key's turn
``platform_browse_memories`` and ``platform_search_memory`` read exactly that, and no more:

- **the workspace's tier alone**: never an agent's namespace (``mem:{ws}:agent:{id}``, what an agent kept of
  the people it worked with, which no keyed route reads), and never an end user's
  (``mem:{ws}:end_user:{id}``, read only by name through api/end_user_memory.py; no read of the workspace's
  tier reaches it);
- **less what an audience limits** (``core.security.memory_audience``) **and what is private to a person**
  (``visible_to_viewer`` with no viewer);
- **no person's standing rules**: there is no person to read them for.

A key's turn of either kind: a widget's cannot reach these tools (``core.security.widget_scopes`` grants none),
and it is no person either. Nothing here writes memory: the store's reads, and a search's cache, are as on any
turn.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List


def reads_as_a_key() -> bool:
    """The turn is a key's (a widget's or a server key's): no person and no agent reads through it."""
    from core.security.surface import keyed_turn

    return keyed_turn()


def readable_by_a_key(rows: Iterable[Any]) -> List[Dict[str, Any]]:
    """``rows`` (memory dicts) as this turn may read them: on a key's turn only those no audience limits and
    none private to a person, as ``GET /api/memory`` gives a server key; on any other turn every dict, as before."""
    found = [row for row in rows if isinstance(row, dict)]
    if not reads_as_a_key():
        return found
    return [row for row in found if a_key_may_read(row)]


def a_key_may_read(row: Dict[str, Any]) -> bool:
    """A key reads ``row`` (a memory dict or a stored point's payload): no audience limits it and it is
    private to no person, the rule ``GET /api/memory`` holds a server key to."""
    from core.security.memory_audience import audience_of
    from modules.memory.injection_filter import visible_to_viewer

    return not audience_of(row) and visible_to_viewer(row, None)


__all__ = ["a_key_may_read", "readable_by_a_key", "reads_as_a_key"]
