"""PRD-299 Wave 4 (the Knowledge Graph): ``platform_graph_search_nodes``, the action for GET
/api/knowledge/graph/search, under graph:read.

Through POST /api/v1/mcp with a real key, over the graph of tests/helpers_prd299_w4_graph.py:

- a key's search finds only what the shared view holds (the view of every graph read, graph_key_view): never a node
  drawn from a team's or a person's document, one a team limits, one the platform drew, or another workspace's; its
  match_count counts that view;
- the owner's search (Auto, no team) finds across the whole graph, ranked as the route ranks it; a room's turn still
  finds what the platform drew;
- a workspace with no graph answers the graph reads' sentence; a query that is empty or over 200 characters is
  refused; limit is held to 1..100;
- a key without graph:read is refused.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_graph_search import NO_GRAPH, QUERY_REFUSED, handle_graph_search_nodes
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json
from tests.helpers_prd299 import tool_text
from tests.helpers_prd299_w4_graph import forget, seed_documents, stand_in_for_the_store, stored

SEARCH = "platform_graph_search_nodes"
GRAPH_READ = ("mcp:connect", "graph:read")
DOCUMENTS_ONLY = ("mcp:connect", "documents:read")
TABLES = ("tool_execution_logs", "documents", "sdk_api_keys")
HIDDEN = ("Christmas Margin", "Harbour Renewal", "Finance Desk", "Recruiter", "Elsewhere Roastery")
BLEND = {"id": "harbour-blend", "label": "Harbour Blend", "file_type": None, "community": 0}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def graph(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-search"), make_workspace(new_session, "prd299-w4-search-o")
    empty = make_workspace(new_session, "prd299-w4-search-empty")
    ids = seed_documents(new_session, ws, other)
    stand_in_for_the_store(monkeypatch, stored(ws, other, ids))
    key = mint_server_key(new_session, ws, GRAPH_READ)
    yield NS(ws=ws, other=other, empty=empty, key=key["key"], client=route_client(monkeypatch),
             new_session=new_session)
    forget(ws, other, empty)
    for workspace in (ws, other, empty):
        drop_workspace(new_session, workspace, TABLES)


def _search(graph, params, key=None):
    reply = call_tool(graph.client, key or graph.key, "run_action", {"action": SEARCH, "params": params})
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _owner_search(ws, params):
    return asyncio.run(handle_graph_search_nodes(None, uuid.UUID(ws), params))


def test_a_keys_search_finds_only_the_shared_view(graph):
    answer = _search(graph, {"query": "Harbour"})
    assert answer == {"query": "Harbour", "match_count": 1, "matches": [BLEND]}
    for label in HIDDEN:
        found = _search(graph, {"query": label})
        assert found["match_count"] == 0 and found["matches"] == [], label
    assert not any(hidden in json.dumps(answer) for hidden in HIDDEN)


def test_the_owners_search_reads_the_whole_graph_ranked_as_the_route_ranks_it(graph):
    answer = _owner_search(graph.ws, {"query": "harbour"})
    assert [match["id"] for match in answer["matches"]] == ["harbour-blend", "harbour-renewal"]  # more links first
    exact = _owner_search(graph.ws, {"query": "Kiln Bakehouse"})
    assert [match["id"] for match in exact["matches"]] == ["kiln-bakehouse"]
    assert _owner_search(graph.ws, {"query": "Elsewhere"})["matches"] == []  # never another workspace's


def test_a_rooms_turn_still_finds_what_the_platform_drew(graph):
    from core.security.room_turn import RoomTurn, room_turn

    with room_turn(RoomTurn(room_id=str(uuid.uuid4()), workspace_id=graph.ws, asker_id=1)):
        recruiter = _owner_search(graph.ws, {"query": "Recruiter"})
        margin = _owner_search(graph.ws, {"query": "Christmas"})
    assert [match["id"] for match in recruiter["matches"]] == ["recruiter"]
    assert margin["matches"] == []


def test_no_graph_a_bad_query_and_the_limit(graph):
    assert _owner_search(graph.empty, {"query": "Harbour"}) == {"success": False, "error": NO_GRAPH}
    for query in ("", "   ", "x" * 201, None):
        assert _owner_search(graph.ws, {"query": query}) == {"success": False, "error": QUERY_REFUSED}
    assert _owner_search(graph.ws, {"query": "harbour", "limit": 1})["match_count"] == 1
    assert _owner_search(graph.ws, {"query": "harbour", "limit": 0})["match_count"] == 1
    assert _owner_search(graph.ws, {"query": "harbour", "limit": "many"})["match_count"] == 2


def test_a_key_without_graph_read_is_refused(graph):
    reader = mint_server_key(graph.new_session, graph.ws, DOCUMENTS_ONLY)["key"]
    reply = call_tool(graph.client, reader, "run_action", {"action": SEARCH, "params": {"query": "Harbour"}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
