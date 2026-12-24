"""What a build does about documents that were deleted before it stores its graph.

A model reads the documents for minutes, and a document can be deleted meanwhile, through any worker. So once a build
has its turn (``graph_turns``) it asks which of the documents it read are gone, and leaves out what they said
(``without_documents``). A document deleted later has its own update, which waits for that turn to end.

A deleted document's node stays while another document's edge reaches it. When that edge goes as well, however much
later, the node has nothing left to stand on and goes too (``drop_abandoned_nodes``).

Only a number that names no document of the workspace counts as deleted: a graph can hold nodes that name no document,
or one in another way.
"""
from __future__ import annotations

import asyncio
from typing import Any, Collection, Dict, Iterable, List, Set, Tuple
from uuid import UUID

import networkx as nx

from modules.knowledge.graph_provenance import SOURCE_DOC_ATTR


def documents_kept(workspace_id: Any, numbers: Collection[int]) -> Set[int]:
    """Those of ``numbers`` that are the ids of the workspace's documents."""
    from core.database.database import get_db_session
    from core.models.core import Document

    with get_db_session() as db:
        rows = db.query(Document.id).filter(
            Document.workspace_id == UUID(str(workspace_id)), Document.id.in_(numbers)).all()
        return {row.id for row in rows}


async def documents_gone(workspace_id: Any, doc_ids: Iterable[Any]) -> Set[str]:
    """Those of ``doc_ids`` whose document the workspace no longer has, as text."""
    numbers = {int(text) for text in map(str, doc_ids) if text.isdecimal()}
    if not numbers:
        return set()
    kept = await asyncio.to_thread(documents_kept, workspace_id, numbers)
    return {str(number) for number in numbers - kept}


def without_documents(
    gone: Set[str], sources: List[Dict[str, Any]], extractions: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``sources`` and ``extractions`` without the documents ``gone``."""
    return ([s for s in sources if not (s.get("type") == "document" and str(s.get("id")) in gone)],
            [e for e in extractions if str(e.get(SOURCE_DOC_ATTR)) not in gone])


async def drop_abandoned_nodes(workspace_id: Any, graph: nx.Graph, alone_before: Collection[Any]) -> None:
    """Remove from ``graph``, in place (the build's own copy), the nodes this build left with no edge and whose
    document is gone. Those in ``alone_before`` had none already and are not looked at."""
    left = {node: graph.nodes[node].get(SOURCE_DOC_ATTR) for node in nx.isolates(graph) if node not in alone_before}
    gone = await documents_gone(workspace_id, left.values())
    graph.remove_nodes_from([node for node, doc_id in left.items() if str(doc_id) in gone])


__all__ = ["documents_gone", "documents_kept", "drop_abandoned_nodes", "without_documents"]
