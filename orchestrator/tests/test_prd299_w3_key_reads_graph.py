"""PRD-299 US-301 (the Knowledge Graph): a server key holding graph:read reads its workspace's graph over MCP.

The rule: a key reads the Knowledge Graph through the view a room's turn reads (core.security.surface.
reads_only_the_shared, modules/knowledge/room_graph.room_view), less what the platform drew itself: only what
documents no team limits and no person keeps drew. The roster, the blueprints, the database schema and the connected
apps are other categories' records, read under their own scopes. Through POST /api/v1/mcp:

- platform_query_graph, platform_graph_neighbors, platform_graph_impact and platform_graph_path never name a node
  drawn from a team's document or a person's, a node a team limits, or a node the platform drew: not as an answer, a
  neighbour, an impact or a step of a path, and an edge drawn from a person's document, or one that reaches a node
  the platform drew, is never followed;
- platform_graph_stats counts that view (modules/tools/discovery/graph_key_view.py): its nodes and edges, only the
  god nodes inside it, each with its links counted in the view, and no community count; the owner's call answers
  the stored totals, as before;
- a turn that is not a key's (a room's, or a direct read of the room's view) still reads what the platform drew, and
  a room's statistics give the stored god nodes, as before;
- another workspace's graph is never read, by a node's name or its id;
- a key without graph:read is listed none of these and is refused each.

The graph's store (workspace_graphs: the test database does not build it, it has no model) is stood in for at
DbWorkspaceClient.read_file, the one seam the graph service reads graph.json and meta.json through. The documents,
the view's check of them (a real query) and every handler run as they are. The pattern is
tests/test_prd299_w1_key_reads_documents.py.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

GRAPH = ("mcp:connect", "graph:read")
DOCUMENTS_ONLY = ("mcp:connect", "documents:read")
TABLES = ("tool_execution_logs", "documents", "sdk_api_keys")
OFFERED_HERE = ("platform_graph_impact", "platform_graph_neighbors", "platform_graph_path", "platform_graph_stats",
                "platform_query_graph")
ARGUMENTS = {"platform_graph_impact": {"concept": "Harbour Blend"},
             "platform_graph_neighbors": {"concept": "Harbour Blend"},
             "platform_graph_path": {"source": "Harbour Blend", "target": "Recruiter"},
             "platform_graph_stats": {},
             "platform_query_graph": {"question": "Harbour Blend"}}
# What the key never reads: a node a team's document drew, one a person's document drew, one a team limits, one
# the platform drew, and the other workspace's; by label, by id and by the source that drew it.
HIDDEN = ("Christmas Margin", "christmas-margin", "margins.md", "Harbour Renewal", "harbour-renewal", "renewal.md",
          "Finance Desk", "finance-desk", "Elsewhere Roastery", "elsewhere-roastery", "their-pricing.md",
          "Recruiter", "recruiter", "platform://")
LAST_BUILT = "2026-12-01T09:00:00"
KILN_GOD = {"id": "kiln-bakehouse", "label": "Kiln Bakehouse", "degree": 4}  # counted over the whole graph
KILN_IN_THE_KEYS_VIEW = {"id": "kiln-bakehouse", "label": "Kiln Bakehouse", "degree": 1}  # only Harbour Blend
MARGIN_GOD = {"id": "christmas-margin", "label": "Christmas Margin", "degree": 1}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _document(ws, filename, **columns):
    from core.models import Document

    return Document(workspace_id=uuid.UUID(ws), filename=filename, original_filename=filename,
                    status="completed", **columns)


def _seed_documents(new_session, ws, other):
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


def _node(node_id, label, **attrs):
    return {"id": node_id, "label": label, **attrs}


def _edge(source, target, relation, document_id):
    return {"source": source, "target": target, "_src": source, "_tgt": target, "relation": relation,
            "source_doc_id": document_id}


def _graph(nodes, links):
    return json.dumps({"directed": False, "multigraph": False, "graph": {}, "nodes": nodes, "links": links})


def _our_graph(ids):
    """Harbour Blend and Kiln Bakehouse from the shared document, and four nodes a key never reads: the roster's
    Recruiter (the platform drew it), and three drawn from documents it cannot read or limited to a team."""
    shared, team, personal = ids["shared"], ids["team"], ids["personal"]
    nodes = [_node("harbour-blend", "Harbour Blend", source_doc_id=shared, source_file="pricing.md"),
             _node("kiln-bakehouse", "Kiln Bakehouse", source_doc_id=shared, source_file="pricing.md"),
             _node("recruiter", "Recruiter", source_file="platform://agent_roster"),
             _node("christmas-margin", "Christmas Margin", source_doc_id=team, source_file="margins.md"),
             _node("harbour-renewal", "Harbour Renewal", source_doc_id=personal, source_file="renewal.md"),
             _node("finance-desk", "Finance Desk", source_doc_id=shared, source_file="pricing.md",
                   team_access=["finance"])]
    links = [_edge("kiln-bakehouse", "harbour-blend", "buys", shared),
             _edge("kiln-bakehouse", "recruiter", "uses", shared),
             _edge("harbour-blend", "recruiter", "depends_on", personal),
             _edge("harbour-blend", "christmas-margin", "part_of", team),
             _edge("kiln-bakehouse", "harbour-renewal", "depends_on", personal),
             _edge("finance-desk", "recruiter", "uses", shared)]
    return _graph(nodes, links)


def _their_graph(ids):
    """The other workspace's graph: a Harbour Blend of its own, bought by Elsewhere Roastery."""
    theirs = ids["theirs"]
    nodes = [_node("harbour-blend", "Harbour Blend", source_doc_id=theirs, source_file="their-pricing.md"),
             _node("elsewhere-roastery", "Elsewhere Roastery", source_doc_id=theirs, source_file="their-pricing.md")]
    return _graph(nodes, [_edge("elsewhere-roastery", "harbour-blend", "buys", theirs)])


def _meta(node_count, edge_count, god_nodes):
    return json.dumps({"node_count": node_count, "edge_count": edge_count, "community_count": 2,
                       "god_nodes": god_nodes, "last_built": LAST_BUILT})


def _stand_in_for_the_store(monkeypatch, files):
    """The graph service reads graph.json and meta.json through DbWorkspaceClient.read_file, once it knows when the
    graph was stored: here, ``files``."""
    import core.graph_storage as graph_storage
    from modules.knowledge import current_graphs

    async def read_file(self, path):
        content = files.get((str(self.workspace_id), path))
        if content is None:
            return {"success": False, "error": "not_found", "status_code": 404}
        return {"success": True, "path": path, "content": content}

    async def graph_stored_at(workspace_id, path):
        return files.get((str(workspace_id), path))

    monkeypatch.setattr(current_graphs, "graph_stored_at", graph_stored_at)
    monkeypatch.setattr(graph_storage.DbWorkspaceClient, "read_file", read_file)


def _stored(ws, other, ids):
    from modules.knowledge.graph_service import _GRAPH_JSON_PATH, _META_JSON_PATH

    return {(ws, _GRAPH_JSON_PATH): _our_graph(ids), (ws, _META_JSON_PATH): _meta(6, 6, [MARGIN_GOD, KILN_GOD]),
            (other, _GRAPH_JSON_PATH): _their_graph(ids), (other, _META_JSON_PATH): _meta(2, 1, [])}


def _forget(*workspaces):
    from modules.knowledge.graph_service import get_graph_service

    for ws in workspaces:
        get_graph_service().invalidate_cache(ws)


@pytest.fixture
def graph(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-graph"), make_workspace(new_session, "prd299-graph-other")
    ids = _seed_documents(new_session, ws, other)
    _stand_in_for_the_store(monkeypatch, _stored(ws, other, ids))
    key = mint_server_key(new_session, ws, GRAPH)
    yield NS(ws=ws, other=other, ids=ids, key=key["key"], client=route_client(monkeypatch))
    _forget(ws, other)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(graph, name, arguments=None, key=None):
    reply = call_tool(graph.client, key or graph.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(graph, name, params=None):
    return _call(graph, "run_action", {"action": name, "params": params or {}})


def _reads_nothing_hidden(answer):
    text = json.dumps(answer)
    for hidden in HIDDEN:
        assert hidden not in text, hidden


def _not_found(graph, name, arguments, label, kind="Node"):
    reply = call_tool(graph.client, graph.key, name, arguments)
    assert reply["isError"] is True
    assert tool_text(reply) == f"{kind} '{label}' not found in the graph."


def test_a_keys_query_traverses_only_the_shared_view(graph):
    answer = _call(graph, "platform_query_graph", {"question": "Harbour Blend"})
    assert answer["start_node"] == "harbour-blend"
    assert "Kiln Bakehouse" in answer["answer"]
    deeper = _run(graph, "platform_query_graph", {"question": "Christmas Margin Harbour Renewal", "depth": 3})
    for found in (answer, deeper):
        _reads_nothing_hidden(found)


def test_a_keys_neighbours_are_only_the_shared_views(graph):
    blend = _call(graph, "platform_graph_neighbors", {"concept": "Harbour Blend"})
    assert blend["node"] == "harbour-blend" and [row["neighbor"] for row in blend["neighbors"]] == ["kiln-bakehouse"]
    kiln = _run(graph, "platform_graph_neighbors", {"concept": "Kiln Bakehouse"})
    assert [row["neighbor"] for row in kiln["neighbors"]] == ["harbour-blend"]
    for found in (blend, kiln):
        _reads_nothing_hidden(found)
    for label in ("Christmas Margin", "Harbour Renewal", "Finance Desk", "Elsewhere Roastery", "elsewhere-roastery",
                  "Recruiter", "recruiter"):
        _not_found(graph, "platform_graph_neighbors", {"concept": label}, label)


def test_a_keys_impact_reaches_only_through_the_shared_view(graph):
    answer = _call(graph, "platform_graph_impact", {"concept": "Harbour Blend", "max_depth": 3})
    layers = {layer["depth"]: sorted(row["node"] for row in layer["nodes"]) for layer in answer["impact_layers"]}
    assert layers == {1: ["kiln-bakehouse"]} and answer["total_affected"] == 1
    _reads_nothing_hidden(answer)
    _not_found(graph, "platform_graph_impact", {"concept": "Christmas Margin"}, "Christmas Margin", kind="Concept")
    _not_found(graph, "platform_graph_impact", {"concept": "Recruiter"}, "Recruiter", kind="Concept")


def test_a_keys_path_never_steps_through_what_it_cannot_read(graph):
    answer = _call(graph, "platform_graph_path", {"source": "Harbour Blend", "target": "Kiln Bakehouse"})
    assert answer["path"] == ["Harbour Blend", "Kiln Bakehouse"] and answer["hops"] == 1
    _reads_nothing_hidden(answer)
    _not_found(graph, "platform_graph_path", {"source": "Harbour Blend", "target": "Recruiter"}, "Recruiter")
    _not_found(graph, "platform_graph_path", {"source": "Harbour Blend", "target": "Harbour Renewal"},
               "Harbour Renewal")
    _not_found(graph, "platform_graph_path", {"source": "Elsewhere Roastery", "target": "Kiln Bakehouse"},
               "Elsewhere Roastery")


def test_a_keys_stats_count_the_shared_view_and_the_owners_the_stored_totals(graph):
    from modules.tools.discovery.handlers_graph import handle_graph_stats

    stats = _call(graph, "platform_graph_stats")
    assert stats == {"node_count": 2, "edge_count": 1, "god_nodes": [KILN_IN_THE_KEYS_VIEW],
                     "last_built": LAST_BUILT}
    assert _run(graph, "platform_graph_stats") == stats
    owner = asyncio.run(handle_graph_stats(None, uuid.UUID(graph.ws), {}))
    assert owner == {"success": True, "node_count": 6, "edge_count": 6, "community_count": 2,
                     "god_nodes": [MARGIN_GOD, KILN_GOD], "last_built": LAST_BUILT}


def _loaded(graph):
    from modules.knowledge.graph_service import get_graph_service

    return asyncio.run(get_graph_service().load_graph(graph.ws))


def test_only_a_keys_turn_leaves_out_what_the_platform_drew(graph):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.knowledge.room_graph import room_view

    stored = _loaded(graph)
    rooms = room_view(stored)  # outside any key's turn: the room's view, as before
    assert sorted(rooms.nodes) == ["harbour-blend", "kiln-bakehouse", "recruiter"]
    assert rooms.has_edge("kiln-bakehouse", "recruiter")
    with turn_surface(SERVER_KEY, GRAPH):
        keys = room_view(stored)
    assert sorted(keys.nodes) == ["harbour-blend", "kiln-bakehouse"]
    assert keys.number_of_edges() == 1 and keys.has_edge("kiln-bakehouse", "harbour-blend")


def test_a_rooms_turn_still_reads_what_the_platform_drew_and_the_stored_god_nodes(graph):
    from core.security.room_turn import RoomTurn, room_turn
    from modules.tools.discovery.handlers_graph import handle_graph_neighbors, handle_graph_stats

    in_a_room = RoomTurn(room_id=str(uuid.uuid4()), workspace_id=graph.ws, asker_id=1)
    with room_turn(in_a_room):
        kiln = asyncio.run(handle_graph_neighbors(None, uuid.UUID(graph.ws), {"concept": "Kiln Bakehouse"}))
        stats = asyncio.run(handle_graph_stats(None, uuid.UUID(graph.ws), {}))
    assert sorted(row["neighbor"] for row in kiln["neighbors"]) == ["harbour-blend", "recruiter"]
    assert stats == {"success": True, "node_count": 3, "edge_count": 2, "god_nodes": [KILN_GOD],
                     "last_built": LAST_BUILT}


def test_a_key_is_listed_the_graph_reads_and_a_key_without_graph_read_none(new_session, graph):
    listed = {tool["name"] for tool in list_tools(graph.client, graph.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed
    documents = mint_server_key(new_session, graph.ws, DOCUMENTS_ONLY)["key"]
    assert {tool["name"] for tool in list_tools(graph.client, documents, list_all=True)}.isdisjoint(OFFERED_HERE)
    for name in OFFERED_HERE:
        by_name = call_tool(graph.client, documents, name, ARGUMENTS[name])
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(graph.client, documents, "run_action", {"action": name, "params": ARGUMENTS[name]})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
