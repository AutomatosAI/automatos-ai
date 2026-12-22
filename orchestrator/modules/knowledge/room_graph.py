"""PRD-289 Wave 1 (§5.6, US-106): the Knowledge Graph as a room's turn may read it.

A room's turn (``core.security.room_turn``) reads the documents no team limits and no person keeps
(``services.document_key_access``). The graph is read the same way (``room_view``, through
``graph_service.team_filtered_view``, which the graph context section and the graph tools read the graph
through): a node a team limits (``team_access``) is hidden, and so is a node or an edge drawn from a
document the room may not read (``graph_provenance.SOURCE_DOC_ATTR``), with every edge touching a hidden
node. A node or edge that names no document is shown only when the platform drew it (its ``source_file``
starts with ``PLATFORM_SOURCE``: the roster, the blueprints, the database schema, the connected apps); any
other (an older build, an upload named by file only) is hidden. A check that fails hides everything a
document drew.

PRD-299 US-301: a server key's turn reads the graph through the same view, with one rule more: it reads only what
the documents it may read drew. Nothing the platform drew itself (a node or an edge whose ``source_file`` starts
with ``PLATFORM_SOURCE``) is shown on its turn: the agents, the blueprints, the database schema and the connected
apps are other categories' records, each read through its own actions under its own scope. Every other turn (a
room's, a person's) reads exactly what it read before.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Set

logger = logging.getLogger(__name__)

PLATFORM_SOURCE = "platform://"  # modules.knowledge.graph_extraction's own sources (_ROSTER_SOURCE and the rest)


def readable_documents(document_ids: Iterable[Any]) -> Set[str]:
    """Of ``document_ids``, those a room's turn may read (by the documents' own rule); empty on failure."""
    from sqlalchemy import text

    from core.database.database import SessionLocal
    from services.document_key_access import REACHABLE_WHERE

    ids = sorted({int(d) for d in document_ids if str(d).strip().lstrip("-").isdigit()})
    if not ids:
        return set()
    db = SessionLocal()
    try:
        rows = db.execute(text(f"SELECT id::text FROM documents WHERE id = ANY(CAST(:ids AS int[])) "  # noqa: S608 — constant rule, bound ids
                               f"AND {REACHABLE_WHERE}"), {"ids": ids}).fetchall()
        return {str(row[0]) for row in rows}
    except Exception:  # noqa: BLE001 — fail closed: nothing a document drew is shown
        logger.exception("[rooms] the graph's documents could not be checked; their facts stay hidden")
        return set()
    finally:
        db.close()


def _platform_drawn(attrs: Dict[str, Any]) -> bool:
    return str(attrs.get("source_file") or "").startswith(PLATFORM_SOURCE)


def _shown(attrs: Dict[str, Any], readable: Set[str], platform_shown: bool = True) -> bool:
    from modules.knowledge.graph_provenance import SOURCE_DOC_ATTR

    if not platform_shown and _platform_drawn(attrs):
        return False
    source = attrs.get(SOURCE_DOC_ATTR)
    if source is None:
        return _platform_drawn(attrs)
    return str(source) in readable


def room_view(graph: Any) -> Any:
    """A copy of ``graph`` with only what a room's turn may read; on a server key's turn (PRD-299), also without
    anything the platform drew itself."""
    from core.security.surface import server_key_turn
    from modules.knowledge.graph_provenance import SOURCE_DOC_ATTR

    platform_shown = not server_key_turn()
    named = [attrs.get(SOURCE_DOC_ATTR) for _, attrs in graph.nodes(data=True)]
    named += [edge[-1].get(SOURCE_DOC_ATTR) for edge in graph.edges(data=True)]
    readable = readable_documents(d for d in named if d is not None)
    visible = [node for node, attrs in graph.nodes(data=True)
               if not attrs.get("team_access") and _shown(attrs, readable, platform_shown)]
    view = graph.subgraph(visible).copy()
    edges = list(view.edges(keys=True, data=True) if view.is_multigraph() else view.edges(data=True))
    view.remove_edges_from([edge[:-1] for edge in edges if not _shown(edge[-1], readable, platform_shown)])
    return view


__all__ = ["PLATFORM_SOURCE", "readable_documents", "room_view"]
