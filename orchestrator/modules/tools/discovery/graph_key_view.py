"""PRD-299 US-301 (the Knowledge Graph): what a server key's turn reads of the graph's statistics.

A key has no person and no team. On its turn every read of the Knowledge Graph goes through the view a room's turn
reads (``core.security.surface.reads_only_the_shared`` -> ``graph_service.team_filtered_view`` ->
``modules.knowledge.room_graph.room_view``): only the nodes and edges drawn from documents no team limits and no
person keeps, and what the platform drew itself (the roster, the blueprints, the database schema, the connected
apps). ``platform_query_graph``, ``platform_graph_neighbors``, ``platform_graph_impact`` and ``platform_graph_path``
already read the graph through that view.

``platform_graph_stats`` reads the totals stored with the graph (``meta.json``) whenever no team scopes the call,
and a key's call has no team. Those totals count every node and edge, its god nodes may name a node drawn from a
document the key cannot read, and its community count counts the communities of the whole graph. So on a server
key's turn the statistics are counted from the view instead, as a team-scoped call's and a room's are: the view's
nodes and edges, only the god nodes inside it, and no community count. Every other caller's answer is unchanged.
"""
from __future__ import annotations

from typing import Optional


def counts_the_view(team: Optional[str]) -> bool:
    """Whether ``platform_graph_stats`` counts the call's view of the graph instead of its stored totals: a call a
    team scopes (``team``: a widget key's team lock, an agent's team, a room's turn), as before, or any server key's
    turn (PRD-299), which reads only the shared view."""
    from core.security.surface import server_key_turn

    return team is not None or server_key_turn()


__all__ = ["counts_the_view"]
