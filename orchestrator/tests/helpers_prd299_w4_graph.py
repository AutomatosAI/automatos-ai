"""PRD-299 Wave 4: the Knowledge Graph the tests of its search and its writes read and change over the route.

The graph's store (``workspace_graphs``) is stood in for at ``DbWorkspaceClient``'s ``read_file``, ``write_file`` and
``delete_file``, and at the read of when the graph was stored (``current_graphs.graph_stored_at``), the seams the graph
service and ``graph_lifecycle`` reach it through, as
tests/test_prd299_w3_key_reads_graph.py stands in for its reads. The documents, the view's check of them (a real
query) and every handler run as they are.

- ``seed_documents``: a shared, a team-limited and a personal document in one workspace, a shared one in another;
- ``stand_in_for_the_store``: the store as a dict keyed by (workspace id, path), which the tests read back;
- ``stored``: the two workspaces' graphs, meta and communities: Harbour Blend and Kiln Bakehouse drawn from the
  shared document; Recruiter, which the platform drew; Christmas Margin from the team's document, Harbour Renewal
  from the personal one, Finance Desk limited to a team; and the other workspace's Elsewhere Roastery;
- ``forget``: the graph service's cached graphs for the workspaces.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Tuple

Store = Dict[Tuple[str, str], str]

LAST_BUILT = "2026-12-01T09:00:00"
# Community 0 is all in the shared view; 1 holds a node drawn from the team's document; 2 the platform's node.
COMMUNITIES = [
    {"community_id": 0, "member_count": 2, "members": ["harbour-blend", "kiln-bakehouse"], "title": "Coffee trade",
     "summary": "Blends and the cafés that buy them"},
    {"community_id": 1, "member_count": 2, "members": ["harbour-blend", "christmas-margin"], "title": "Margins",
     "summary": "What the Christmas blend earns"},
    {"community_id": 2, "member_count": 2, "members": ["recruiter", "finance-desk"], "title": "Staff",
     "summary": "Who hires"},
]


def _document(ws: str, filename: str, **columns: Any) -> Any:
    from core.models import Document

    return Document(workspace_id=uuid.UUID(ws), filename=filename, original_filename=filename,
                    status="completed", **columns)


def seed_documents(new_session: Any, ws: str, other: str) -> Dict[str, str]:
    """A shared, a team-limited and a personal document in ``ws``, and a shared one in ``other``; their ids."""
    rows = {
        "shared": _document(ws, "pricing.md", team_access=[], is_shared=True),
        "team": _document(ws, "margins.md", team_access=["finance"], is_shared=True),
        "personal": _document(ws, "renewal.md", team_access=[], is_shared=False),
        "theirs": _document(other, "their-pricing.md", team_access=[], is_shared=True),
    }
    s = new_session()
    try:
        s.add_all(rows.values())
        s.commit()
        return {name: str(row.id) for name, row in rows.items()}
    finally:
        s.close()


def _node(node_id: str, label: str, **attrs: Any) -> Dict[str, Any]:
    return {"id": node_id, "label": label, **attrs}


def _edge(source: str, target: str, relation: str, document_id: str) -> Dict[str, Any]:
    return {"source": source, "target": target, "relation": relation, "source_doc_id": document_id}


def _graph(nodes: Any, links: Any) -> str:
    return json.dumps({"directed": False, "multigraph": False, "graph": {}, "nodes": nodes, "links": links})


def our_graph(ids: Dict[str, str]) -> str:
    """The workspace's graph (see the module)."""
    shared, team, personal = ids["shared"], ids["team"], ids["personal"]
    nodes = [_node("harbour-blend", "Harbour Blend", source_doc_id=shared, source_file="pricing.md", community=0),
             _node("kiln-bakehouse", "Kiln Bakehouse", source_doc_id=shared, source_file="pricing.md", community=0),
             _node("recruiter", "Recruiter", source_file="platform://agent_roster", community=2),
             _node("christmas-margin", "Christmas Margin", source_doc_id=team, source_file="margins.md",
                   community=1),
             _node("harbour-renewal", "Harbour Renewal", source_doc_id=personal, source_file="renewal.md",
                   community=0),
             _node("finance-desk", "Finance Desk", source_doc_id=shared, source_file="pricing.md",
                   team_access=["finance"], community=2)]
    links = [_edge("kiln-bakehouse", "harbour-blend", "buys", shared),
             _edge("kiln-bakehouse", "recruiter", "uses", shared),
             _edge("harbour-blend", "christmas-margin", "part_of", team),
             _edge("kiln-bakehouse", "harbour-renewal", "depends_on", personal)]
    return _graph(nodes, links)


def their_graph(ids: Dict[str, str]) -> str:
    """The other workspace's graph: a Harbour Blend of its own, bought by Elsewhere Roastery."""
    theirs = ids["theirs"]
    nodes = [_node("harbour-blend", "Harbour Blend", source_doc_id=theirs, source_file="their-pricing.md"),
             _node("elsewhere-roastery", "Elsewhere Roastery", source_doc_id=theirs, source_file="their-pricing.md")]
    return _graph(nodes, [_edge("elsewhere-roastery", "harbour-blend", "buys", theirs)])


def stored(ws: str, other: str, ids: Dict[str, str]) -> Store:
    """The two workspaces' graph artefacts, as the store keeps them."""
    from modules.knowledge.graph_service import (
        _COMMUNITIES_JSON_PATH,
        _GRAPH_HTML_PATH,
        _GRAPH_JSON_PATH,
        _META_JSON_PATH,
    )

    meta = json.dumps({"node_count": 6, "edge_count": 4, "community_count": 3, "god_nodes": [],
                       "last_built": LAST_BUILT})
    return {(ws, _GRAPH_JSON_PATH): our_graph(ids), (ws, _META_JSON_PATH): meta,
            (ws, _COMMUNITIES_JSON_PATH): json.dumps(COMMUNITIES), (ws, _GRAPH_HTML_PATH): "<html></html>",
            (other, _GRAPH_JSON_PATH): their_graph(ids), (other, _META_JSON_PATH): meta}


def stand_in_for_the_store(monkeypatch: Any, files: Store, refuse_deletes: bool = False) -> Store:
    """``DbWorkspaceClient`` reads, writes and deletes ``files`` (changed in place, so a test reads it back). With
    ``refuse_deletes``, every delete answers as a store that failed. A graph's own text stands for the time it was
    stored at: a graph that changed has another."""
    import core.graph_storage as graph_storage
    from modules.knowledge import current_graphs

    async def read_file(self, path):
        content = files.get((str(self.workspace_id), path))
        if content is None:
            return {"success": False, "error": "not_found", "status_code": 404}
        return {"success": True, "path": path, "content": content}

    async def write_file(self, path, content):
        files[(str(self.workspace_id), path)] = content
        return {"success": True}

    async def delete_file(self, path):
        if refuse_deletes:
            return {"success": False, "error": "the store is read-only"}
        files.pop((str(self.workspace_id), path), None)
        return {"success": True}

    async def graph_stored_at(workspace_id, path):
        return files.get((str(workspace_id), path))

    monkeypatch.setattr(current_graphs, "graph_stored_at", graph_stored_at)
    monkeypatch.setattr(graph_storage.DbWorkspaceClient, "read_file", read_file)
    monkeypatch.setattr(graph_storage.DbWorkspaceClient, "write_file", write_file)
    monkeypatch.setattr(graph_storage.DbWorkspaceClient, "delete_file", delete_file)
    return files


def forget(*workspaces: str) -> None:
    """Drop the graph service's cached graphs for ``workspaces``."""
    from modules.knowledge.graph_service import get_graph_service

    for ws in workspaces:
        get_graph_service().invalidate_cache(ws)


__all__ = ["COMMUNITIES", "LAST_BUILT", "forget", "our_graph", "seed_documents", "stand_in_for_the_store",
           "stored", "their_graph"]
