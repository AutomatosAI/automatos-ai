"""PRD-289 Wave 1 (§5.6, US-106): a room's turn reads only the documents no team limits and no person keeps.

An agent answers in front of everyone in the room, so its turn reads by the rule a server key's reads follow
(``services.document_key_access``): a document a team limits (``team_access``) or a person keeps
(``is_shared`` false) is kept from every read path of the turn, whatever team the agent has:

* the retrieval scope (``scope_where_clause``, which the grep tool's document list is, and
  ``allowed_document_ids``, which ``read_document`` and the search post-filters check);
* every search's candidates, where they all meet (``RAGService._expand_to_parent_context``);
* the document list tool, the documents inventory the prompt names, the chat's pinned documents;
* the Knowledge Graph (its nodes and edges drawn from those documents, and those a team limits);
* the multimodal items (tables, images) a team limits or a person keeps.

Any other turn reads as before. Real Postgres (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import networkx as nx
import pytest
from sqlalchemy import text

from core.security.room_turn import RoomTurn, room_turn
from modules.rag.retrieval_filters import allowed_document_ids, build_retrieval_filters, scope_where_clause
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import Kept

FIXTURES = (db_session, rooms_on, world)
READABLE = ("shared", "unset")


def _document(db, ws, name, team_access, is_shared) -> int:
    return db.execute(text(
        "INSERT INTO documents (workspace_id, filename, original_filename, status, team_access, is_shared, upload_date) "
        "VALUES (CAST(:ws AS uuid), :n, :n, 'completed', CAST(:t AS varchar[]), :s, NOW()) RETURNING id"),
        {"ws": str(ws), "n": name, "t": team_access, "s": is_shared}).scalar_one()


@pytest.fixture
def library(world, monkeypatch):
    """A shared document, one stored before the visibility columns had values, one the finance team limits,
    one a person keeps; their ids by kind, the room's mark, and the readers' own sessions on the test's."""
    db = world.db
    ids = {"shared": _document(db, world.home, "pricing.md", [], True),
           "unset": _document(db, world.home, "faq.md", None, None),
           "team": _document(db, world.home, "margins.md", ["finance"], True),
           "private": _document(db, world.home, "notes.md", [], False)}
    settle(db)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: Kept(db))
    mark = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.ed.pk,
                    agent_id=world.scout)
    return NS(ids=ids, mark=mark, names={v: k for k, v in ids.items()})


def _kinds(library, ids):
    return sorted(library.names[int(i)] for i in ids)


def _in_room(library, read):
    with room_turn(library.mark):
        return read()


# ── the retrieval scope ───────────────────────────────────────────────────────

def test_the_scope_lets_a_room_read_only_what_no_team_limits_and_no_person_keeps(world, library):
    def visible():
        filters = build_retrieval_filters(workspace_id=str(world.home))
        listed = world.db.execute(text(f"SELECT id FROM documents WHERE {scope_where_clause(filters)}"),  # noqa: S608
                                  filters.sql_params()).scalars().all()
        allowed = allowed_document_ids(world.db, library.ids.values(), filters)
        return _kinds(library, [i for i in listed if i in library.names]), _kinds(library, allowed)

    assert _in_room(library, visible) == (sorted(READABLE), sorted(READABLE))
    assert visible() == (sorted(library.ids), sorted(library.ids))


def test_a_rooms_turn_reads_by_the_rule_whatever_team_the_agent_has(world, library):
    def allowed():
        filters = build_retrieval_filters(workspace_id=str(world.home), team="finance")
        return _kinds(library, allowed_document_ids(world.db, library.ids.values(), filters))

    assert _in_room(library, allowed) == sorted(READABLE)


def test_every_search_candidate_is_narrowed_where_they_meet(world, library):
    from modules.rag.room_documents import keeps_a_rooms_documents
    from modules.rag.service import RAGService

    async def expand(self, candidates, expand_window=1, workspace_id=None):
        return candidates

    narrowed = keeps_a_rooms_documents(expand)
    service = NS(_candidate_doc_id=RAGService._candidate_doc_id, _workspace_id=str(world.home))
    candidates = [{"document_id": i, "content": kind} for kind, i in library.ids.items()]
    candidates.append({"content": "a passage that names no document"})

    def kept():
        return asyncio.run(narrowed(service, candidates, 1, workspace_id=str(world.home)))

    assert sorted(c["content"] for c in _in_room(library, kept)) == sorted(READABLE)
    assert len(kept()) == len(candidates)
    assert getattr(RAGService._expand_to_parent_context, "__wrapped__", None) is not None


# ── the tools and the prompt ──────────────────────────────────────────────────

def test_the_document_list_tool_lists_only_what_a_room_may_read(world, library):
    from modules.tools.discovery.handlers_documents import list_documents

    def listed():
        found = asyncio.run(list_documents(world.db, world.home, {}))
        return _kinds(library, [d["id"] for d in found["documents"] if d["id"] in library.names])

    assert _in_room(library, listed) == sorted(READABLE)
    assert listed() == sorted(library.ids)


def test_the_documents_the_prompt_names_are_only_those_a_room_may_read(world, library):
    from modules.context.sections.documents_inventory import _documents_held

    held = _in_room(library, lambda: _documents_held(world.db, world.home))

    assert "pricing.md" in held and "faq.md" in held
    assert "margins.md" not in held and "notes.md" not in held
    assert "notes.md" in _documents_held(world.db, world.home)


def test_a_pinned_document_a_room_may_not_read_is_left_out(world, library):
    from modules.rag.pinned_context import build_pinned_context

    for kind in ("shared", "team", "private"):
        world.db.execute(text("INSERT INTO pinned_documents (chat_id, document_id, workspace_id) "
                              "VALUES (CAST(:c AS uuid), :d, CAST(:w AS uuid))"),
                         {"c": str(world.room.id), "d": library.ids[kind], "w": str(world.home)})
        world.db.execute(text("INSERT INTO document_chunks (document_id, chunk_index, content) VALUES (:d, 0, :t)"),
                         {"d": library.ids[kind], "t": f"the {kind} text"})
    settle(world.db)

    def pinned():
        shown, _sources = build_pinned_context(world.db, chat_id=world.room.id, workspace_id=world.home)
        return shown

    shown = _in_room(library, pinned)
    assert "the shared text" in shown and "the team text" not in shown and "the private text" not in shown
    assert "the private text" in pinned()


def test_the_multimodal_items_a_room_reads_are_neither_a_teams_nor_a_persons(world):
    from modules.rag.services.multimodal_knowledge_tools import ROOM_ITEMS_CLAUSE, MultimodalKnowledgeTools

    tools = MultimodalKnowledgeTools(world.db)
    mark = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.ed.pk)
    with room_turn(mark):
        in_room, _ = tools._scope(str(world.home))
    outside, _ = tools._scope(str(world.home))

    assert in_room.endswith(ROOM_ITEMS_CLAUSE) and ROOM_ITEMS_CLAUSE not in outside


# ── the Knowledge Graph ───────────────────────────────────────────────────────

def _graph(ids):
    graph = nx.MultiDiGraph()
    graph.add_node("pricing", source_doc_id=str(ids["shared"]))
    graph.add_node("margins", source_doc_id=str(ids["team"]))
    graph.add_node("finance-desk", team_access=["finance"])
    graph.add_node("roster", source_file="platform://agent_roster")   # the platform drew it, from no document
    graph.add_edge("pricing", "roster", source_doc_id=str(ids["shared"]))
    graph.add_edge("roster", "pricing", source_doc_id=str(ids["private"]))  # drawn from a kept document
    graph.add_edge("pricing", "margins")
    graph.add_edge("roster", "finance-desk")
    return graph


def test_the_graph_a_room_reads_holds_nothing_drawn_from_a_document_it_may_not_read(world, library):
    from modules.knowledge.graph_service import team_filtered_view

    graph = _graph(library.ids)
    view = _in_room(library, lambda: team_filtered_view(graph, None))

    assert sorted(view.nodes) == ["pricing", "roster"]
    assert [(u, v) for u, v, _ in view.edges(keys=True)] == [("pricing", "roster")]
    assert team_filtered_view(graph, None) is graph


def test_a_rooms_graph_shows_what_names_no_document_only_when_the_platform_drew_it(world, library):
    """A node or an edge that names no document is shown in a room only when its ``source_file`` is the
    platform's own (``platform://``); one from an older build or an upload named by file alone is hidden."""
    from modules.knowledge.graph_service import team_filtered_view

    graph = nx.MultiDiGraph()
    graph.add_node("roster", source_file="platform://agent_roster")
    graph.add_node("schema", source_file="platform://db_schemas")
    graph.add_node("old-build")                                       # no document, no source
    graph.add_node("upload", source_file="uploads/board-pay.pdf")     # a file, by name only
    graph.add_edge("roster", "schema", source_file="platform://blueprints")
    graph.add_edge("schema", "roster", source_file="notes/pay.md")
    graph.add_edge("roster", "schema")
    view = _in_room(library, lambda: team_filtered_view(graph, None))

    assert sorted(view.nodes) == ["roster", "schema"]
    assert [(u, v, d.get("source_file")) for u, v, d in view.edges(data=True)] == [
        ("roster", "schema", "platform://blueprints")]
    assert team_filtered_view(graph, None) is graph


def test_the_graph_tools_read_the_rooms_view_in_a_room(world, library):
    from modules.tools.discovery.handlers_graph import ROOM_SCOPE, _resolve_agent_team

    assert _in_room(library, lambda: _resolve_agent_team(world.db, world.scout)) == ROOM_SCOPE


ROOM_COMMUNITIES = [
    {"community_id": 1, "members": ["pricing", "margins"], "title": "Pricing", "summary": "What we charge"},
    {"community_id": 2, "members": ["margins", "finance-desk"], "title": "Margins", "summary": "What finance keeps"},
]


@pytest.fixture
def communities_store(library, monkeypatch):
    """The communities file and the graph the communities tool reads, without the graph store."""
    import json

    import core.graph_storage as graph_storage
    from modules.tools.discovery import handlers_graph

    class _Store:
        def __init__(self, workspace_id):
            pass

        async def read_file(self, path):
            return {"success": True, "content": json.dumps(ROOM_COMMUNITIES)}

    async def _load(workspace_id):
        return _graph(library.ids)

    monkeypatch.setattr(graph_storage, "DbWorkspaceClient", _Store)
    monkeypatch.setattr(handlers_graph, "_get_service", lambda: NS(load_graph=_load))
    return handlers_graph


def test_the_graph_communities_tool_names_in_a_room_only_what_the_rooms_view_holds(world, library, communities_store):
    def read(params):
        return asyncio.run(communities_store.handle_graph_communities(world.db, world.home, params))

    listed = _in_room(library, lambda: read({"_agent_id": world.scout}))
    assert [(c["community_id"], c["member_count"], c["title"]) for c in listed["communities"]] == [(1, 1, "Pricing")]
    assert _in_room(library, lambda: read({"community_id": 1}))["community"]["members"] == ["pricing"]
    assert _in_room(library, lambda: read({"community_id": 2})) == {"success": False, "error": "Community 2 not found."}
    assert read({"community_id": 2})["community"]["members"] == ["margins", "finance-desk"]
