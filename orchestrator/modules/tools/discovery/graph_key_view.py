"""PRD-299 US-301 (the Knowledge Graph): what a server key's turn reads of the graph's statistics.

A key has no person and no team. On its turn every read of the Knowledge Graph goes through the view a room's turn
reads (``core.security.surface.reads_only_the_shared`` -> ``graph_service.team_filtered_view`` ->
``modules.knowledge.room_graph.room_view``), less what the platform drew itself: only the nodes and edges drawn from
documents no team limits and no person keeps. The roster, the blueprints, the database schema and the connected
apps are other categories' records, read through their own actions under their own scopes, so a key's view of the
graph shows none of them. ``platform_query_graph``, ``platform_graph_neighbors``, ``platform_graph_impact`` and
``platform_graph_path`` already read the graph through that view.

``platform_graph_stats`` reads the totals stored with the graph (``meta.json``) whenever no team scopes the call,
and a key's call has no team. Those totals count every node and edge, its god nodes may name a node drawn from a
document the key cannot read, and its community count counts the communities of the whole graph. So on a server
key's turn the statistics are counted from the view instead, as a team-scoped call's and a room's are: the view's
nodes and edges, and no community count. Each god node is given only if it is in the view, and on a server key's
turn with the number of its links counted in the view (``god_nodes_in_view``), since the stored count was taken
over the whole graph. Every other caller's answer is unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def counts_the_view(team: Optional[str]) -> bool:
    """Whether ``platform_graph_stats`` counts the call's view of the graph instead of its stored totals: a call a
    team scopes (``team``: a widget key's team lock, an agent's team, a room's turn), as before, or any server key's
    turn (PRD-299), which reads only the shared view."""
    from core.security.surface import server_key_turn

    return team is not None or server_key_turn()


def _god_id(entry: Any) -> str:
    return str(entry.get("id") if isinstance(entry, dict) else entry)


def _counted_in(view: Any, node_id: str) -> Dict[str, Any]:
    """A god node as the view counts it: its id, its label and its degree there (graphify's god_nodes keys)."""
    return {"id": node_id, "label": view.nodes[node_id].get("label", node_id), "degree": view.degree(node_id)}


def god_nodes_in_view(stored: List[Any], view: Any) -> List[Any]:
    """Of ``stored`` (the god nodes ``meta.json`` keeps), those in ``view``, in the stored order: on a server key's
    turn each as a new entry counted in the view (``_counted_in``); on any other turn each stored entry as it is."""
    from core.security.surface import server_key_turn

    shown = [entry for entry in stored if _god_id(entry) in view]
    if not server_key_turn():
        return shown
    return [_counted_in(view, _god_id(entry)) for entry in shown]


__all__ = ["counts_the_view", "god_nodes_in_view"]
