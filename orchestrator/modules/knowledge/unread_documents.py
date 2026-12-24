"""What a build does with a document the model could not read (a call that timed out or failed, or an answer no line of
which could be parsed).

Such a document has no new facts, which is not the same as having none (the model says so when it found nothing, and
the earlier facts then go), so it keeps the facts the stored graph already holds from it:

- an incremental build leaves them in place;
- a full build, which starts from nothing, takes them over from the stored graph (``earlier_facts``);
- a full build in which the model read none of the documents is refused (``NoDocumentRead``): it would replace the
  graph with little more than the list of agents.

Kept facts follow the document's teams as they are now, never as they were when the facts were drawn.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import networkx as nx

from modules.knowledge.graph_direction import edge_ends
from modules.knowledge.graph_provenance import SOURCE_DOC_ATTR, drawn_from

DOCUMENT = "document"


class NoDocumentRead(RuntimeError):
    """The model read none of the workspace's documents, so there is nothing to build a graph from."""

    def __init__(self) -> None:
        super().__init__("None of the documents could be read by the model, so the Knowledge Graph was left as it was.")


def unread_documents(sources: List[Dict[str, Any]], extractions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The document sources none of ``extractions`` came from."""
    read = {extraction.get(SOURCE_DOC_ATTR) for extraction in extractions}
    return [source for source in sources if source.get("type") == DOCUMENT and source.get("id") not in read]


def refuse_if_none_was_read(sources: List[Dict[str, Any]], unread: List[Dict[str, Any]]) -> None:
    """Raise ``NoDocumentRead`` when there were documents and every one of them is in ``unread``."""
    if unread and len(unread) == sum(1 for source in sources if source.get("type") == DOCUMENT):
        raise NoDocumentRead()


def _teams(source: Dict[str, Any]) -> List[str]:
    return list(source.get("team_access") or [])


def _legacy_name(source: Dict[str, Any]) -> Optional[str]:
    """The file name a replaced document's facts are known by when they carry no document id."""
    return source.get("path") if source.get("replaced") else None


def earlier_facts(graph: nx.Graph, source: Dict[str, Any]) -> Dict[str, Any]:
    """The facts ``graph`` holds from the document ``source``, as an extraction a full build merges."""
    doc_id, name = source["id"], _legacy_name(source)
    nodes = [{**attrs, "id": node, "team_access": _teams(source)}
             for node, attrs in graph.nodes(data=True) if drawn_from(attrs, doc_id, name)]
    edges = []
    for u, v, attrs in graph.edges(data=True):
        if drawn_from(attrs, doc_id, name):
            start, end = edge_ends(u, v, attrs)
            edges.append({**attrs, "source": start, "target": end})
    return {"nodes": nodes, "edges": edges, "hyperedges": [], SOURCE_DOC_ATTR: doc_id}


def follow_current_teams(graph: nx.Graph, source: Dict[str, Any]) -> int:
    """Give the nodes ``graph`` holds from the document ``source`` its teams as they are now, in place (the build's
    own copy). Returns how many changed."""
    teams, changed = _teams(source), 0
    for _node, attrs in graph.nodes(data=True):
        if drawn_from(attrs, source["id"], _legacy_name(source)) and list(attrs.get("team_access") or []) != teams:
            attrs["team_access"] = list(teams)
            changed += 1
    return changed


__all__ = ["NoDocumentRead", "earlier_facts", "follow_current_teams", "refuse_if_none_was_read", "unread_documents"]
