"""PRD-299 Wave 4 (the Knowledge Graph): the graph's writes under graph:write, over MCP and on every other turn.

Through POST /api/v1/mcp with real keys, over the graph and store of tests/helpers_prd299_w4_graph.py:

- ``platform_label_graph_community`` runs on the call: a key labels a community all of whose members it reads, and a
  community with a member outside its view (or none at all) answers as not found and is left as it was; a title over
  80 characters or a summary over 240 is refused, never cut; the owner (no team) labels any community; a room's turn
  is held to the room's view;
- ``platform_build_knowledge_graph`` waits for a person on a key's turn (one approval, a card that names the graph
  and the model calls, nothing started); a build or an import that runs refuses a second on every turn; granted, the
  build is started once, as the workspace's own work;
- ``platform_delete_knowledge_graph`` waits; a key's call when there is no graph, or while a build runs, asks nobody;
  granted, the four artefacts go; a room's turn may not delete; a store that does not delete reads one sentence, and
  on a key's turn R1's; the REST route deletes through the same function and answers as before;
- ``platform_import_knowledge_graph`` waits, its card saying replace or merge and what was sent; a graph that is not
  node_link_data or a ``merge`` that is not true or false asks nobody; granted, the import runs once without any
  node's team_access, and a key reads only the counts of its own view, never the import's meta;
- a key without graph:write is refused each.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.knowledge import graph_lifecycle
from modules.tools.discovery import graph_key_writes as rules
from modules.tools.discovery import handlers_graph_writes as handlers
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client, tool_json
from tests.helpers_prd299_w3_outside import grant, grant_it, grants, on_a_keys_turn, quiet, refused, run, waits
from tests.helpers_prd299_w4_graph import forget, seed_documents, stand_in_for_the_store, stored

WRITE = ("mcp:connect", "graph:write")
READ_ONLY = ("mcp:connect", "graph:read")
TABLES = ("approval_grants", "tool_execution_logs", "documents", "sdk_api_keys")
COMMUNITIES = "graph/communities.json"
SENT = {"nodes": [{"id": "oat-latte", "label": "Oat Latte", "team_access": ["finance"]}, {"id": "kiln-bakehouse"}],
        "links": [{"source": "kiln-bakehouse", "target": "oat-latte", "relation": "buys"}]}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _stand_in_for_the_build_and_the_import(monkeypatch):
    """No build is launched and no import clusters: each is recorded, with whether it ran on a key's turn."""
    from core.security.surface import server_key_turn
    from modules.knowledge.graph_service import GraphifyService

    seen = NS(launched=[], imported=[])
    monkeypatch.setattr(graph_lifecycle, "_STARTED", set())
    monkeypatch.setattr(graph_lifecycle, "_launch", lambda ws: seen.launched.append((ws, server_key_turn())))

    async def import_graph(self, workspace_id, graph_data, *, merge=False):
        seen.imported.append((workspace_id, graph_data, merge))
        return {"node_count": 9, "edge_count": 8, "community_count": 7, "god_nodes": ["Oat Latte"]}

    monkeypatch.setattr(GraphifyService, "import_graph", import_graph)
    return seen


@pytest.fixture
def house(new_session, monkeypatch):
    quiet(monkeypatch)
    seen = _stand_in_for_the_build_and_the_import(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-graph-w"), make_workspace(new_session, "prd299-w4-graph-o")
    empty = make_workspace(new_session, "prd299-w4-graph-empty")
    ids = seed_documents(new_session, ws, other)
    files = stand_in_for_the_store(monkeypatch, stored(ws, other, ids))
    key = mint_server_key(new_session, ws, WRITE)
    empty_key = mint_server_key(new_session, empty, WRITE)
    yield NS(ws=ws, other=other, empty=empty, key=key["key"], key_id=key["id"], empty_key=empty_key["key"],
             files=files, seen=seen, client=route_client(monkeypatch), new_session=new_session, monkeypatch=monkeypatch)
    forget(ws, other, empty)
    for workspace in (ws, other, empty):
        drop_workspace(new_session, workspace, TABLES)


def _titles(house, ws=None):
    return {c["community_id"]: c["title"] for c in json.loads(house.files[(ws or house.ws, COMMUNITIES)])}


def _call(handler, ws, params, *, key=None):
    if key is None:
        return asyncio.run(handler(None, uuid.UUID(ws), params))
    with on_a_keys_turn(WRITE, key=key):
        return asyncio.run(handler(None, uuid.UUID(ws), params))


# ── the label ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_key_labels_a_community_it_reads_whole_on_the_call(house):
    reply = run(house.client, house.key, rules.LABEL, {"community_id": 0, "title": " Wholesale ", "summary": "Cafés"})
    assert reply["isError"] is False and tool_json(reply) == {"community_id": 0, "title": "Wholesale"}
    assert _titles(house)[0] == "Wholesale" and grants(house.new_session, house.ws) == 0


@pytest.mark.parametrize("params, says", [
    ({"community_id": 1, "title": "Margins"}, rules.COMMUNITY_NOT_FOUND.format(community_id=1)),
    ({"community_id": 2, "title": "Staff"}, rules.COMMUNITY_NOT_FOUND.format(community_id=2)),
    ({"community_id": 9, "title": "None"}, rules.COMMUNITY_NOT_FOUND.format(community_id=9)),
    ({"community_id": 0, "title": "x" * 81}, rules.TITLE_TOO_LONG),
    ({"community_id": 0, "title": "Trade", "summary": "y" * 241}, rules.SUMMARY_REFUSED),
    ({"community_id": 0, "title": "   "}, rules.TITLE_REQUIRED),
    ({"community_id": "0", "title": "Trade"}, rules.COMMUNITY_ID_REFUSED),
])
def test_a_label_the_key_may_not_set_is_refused_and_nothing_changes(house, params, says):
    before = dict(house.files)
    assert refused(run(house.client, house.key, rules.LABEL, params)) == says
    assert house.files == before


def test_the_owner_labels_any_community_and_a_room_is_held_to_its_view(house):
    from core.security.room_turn import RoomTurn, room_turn

    with room_turn(RoomTurn(room_id=str(uuid.uuid4()), workspace_id=house.ws, asker_id=1)):
        in_the_room = _call(handlers.handle_label_graph_community, house.ws, {"community_id": 1, "title": "Room"})
    assert in_the_room == {"success": False, "error": rules.COMMUNITY_NOT_FOUND.format(community_id=1)}
    owner = _call(handlers.handle_label_graph_community, house.ws, {"community_id": 1, "title": "Christmas"})
    assert owner == {"success": True, "community_id": 1, "title": "Christmas"}
    assert _titles(house)[1] == "Christmas"


# ── the build ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_keys_build_waits_for_a_person_and_nothing_starts(house):
    approval_id = waits(run(house.client, house.key, rules.BUILD), rules.BUILD)
    assert grants(house.new_session, house.ws) == 1
    card = grant(house.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{house.key_id}" and rules.BUILD_CALLED in card.reason
    assert house.seen.launched == []


def test_a_build_while_one_runs_asks_nobody_and_is_refused_on_every_turn(house):
    house.monkeypatch.setattr(graph_lifecycle, "_STARTED", {house.ws})
    assert refused(run(house.client, house.key, rules.BUILD)) == rules.WORK_RUNS
    assert grants(house.new_session, house.ws) == 0
    assert _call(handlers.handle_build_knowledge_graph, house.ws, {}) == {"success": False, "error": rules.WORK_RUNS}
    assert house.seen.launched == []


def test_granted_the_build_starts_once_as_the_workspaces_own(house):
    approval_id = waits(run(house.client, house.key, rules.BUILD), rules.BUILD)
    grant_it(house.new_session, house.ws, approval_id)
    assert house.seen.launched == [(house.ws, False)]  # no key's mark on the build it starts
    assert grant(house.new_session, approval_id).details["executed_result"]["success"] is True
    again = _call(handlers.handle_build_knowledge_graph, house.ws, {}, key=f"sdk:{house.key_id}")
    assert again == {"success": False, "error": rules.WORK_RUNS}  # the first is still running here


def test_the_owners_build_starts_at_once_and_answers_started(house):
    answer = _call(handlers.handle_build_knowledge_graph, house.ws, {})
    assert answer == {"success": True, "started": True, "message": handlers.BUILD_STARTED}
    assert house.seen.launched == [(house.ws, False)] and graph_lifecycle.graph_work_runs(house.ws)


# ── the delete ────────────────────────────────────────────────────────────────────────────────────────────────────


def _artefacts(house, ws=None):
    return sorted(path for (owner, path) in house.files if owner == (ws or house.ws))


def test_a_keys_delete_waits_for_a_person_and_nothing_goes(house):
    before = _artefacts(house)
    approval_id = waits(run(house.client, house.key, rules.DELETE), rules.DELETE)
    assert grants(house.new_session, house.ws) == 1
    assert rules.DELETE_CALLED in grant(house.new_session, approval_id).reason
    assert _artefacts(house) == before and len(before) == 4


def test_a_delete_with_no_graph_or_while_a_build_runs_asks_nobody(house):
    assert refused(run(house.client, house.empty_key, rules.DELETE)) == rules.NO_GRAPH
    house.monkeypatch.setattr(graph_lifecycle, "_STARTED", {house.ws})
    assert refused(run(house.client, house.key, rules.DELETE)) == rules.WORK_RUNS
    assert grants(house.new_session, house.ws) == 0 and grants(house.new_session, house.empty) == 0
    assert len(_artefacts(house)) == 4


def test_granted_the_delete_removes_the_four_artefacts_of_the_keys_workspace_only(house):
    approval_id = waits(run(house.client, house.key, rules.DELETE), rules.DELETE)
    grant_it(house.new_session, house.ws, approval_id)
    assert _artefacts(house) == [] and len(_artefacts(house, house.other)) == 2
    assert grant(house.new_session, approval_id).details["executed_result"]["success"] is True


def test_a_room_may_not_delete_and_a_store_that_keeps_a_part_reads_one_sentence(house):
    from core.security.room_turn import RoomTurn, room_turn

    with room_turn(RoomTurn(room_id=str(uuid.uuid4()), workspace_id=house.ws, asker_id=1)):
        in_the_room = _call(handlers.handle_delete_knowledge_graph, house.ws, {})
    assert in_the_room == {"success": False, "error": rules.NOT_FROM_HERE} and len(_artefacts(house)) == 4
    stand_in_for_the_store(house.monkeypatch, house.files, refuse_deletes=True)
    owner = _call(handlers.handle_delete_knowledge_graph, house.ws, {})
    assert owner == {"success": False, "error": handlers.DELETE_INCOMPLETE}
    keys = _call(handlers.handle_delete_knowledge_graph, house.ws, {}, key=f"sdk:{house.key_id}")
    assert keys == {"success": False, "error": rules.RUN_FAILED[rules.DELETE]}


def test_the_rest_route_deletes_through_the_same_function_and_answers_as_before(house):
    from api.knowledge_graph import delete_graph

    answer = asyncio.run(delete_graph(ctx=NS(workspace_id=uuid.UUID(house.ws))))
    assert answer == {"success": True, "message": "Graph deleted"} and _artefacts(house) == []


# ── the import ────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_keys_import_waits_and_its_card_says_what_was_sent(house):
    approval_id = waits(run(house.client, house.key, rules.IMPORT, {"graph": SENT, "merge": True}), rules.IMPORT)
    assert rules.MERGE_CALLED.format(nodes=2, links=1) in grant(house.new_session, approval_id).reason
    assert house.seen.imported == []


@pytest.mark.parametrize("params, says", [
    ({"graph": {"links": []}}, graph_lifecycle.NOT_A_GRAPH),
    ({"graph": {"nodes": [{"label": "no id"}], "links": []}}, rules.NOT_A_KEYS_GRAPH),
    ({"graph": {"nodes": [{"id": "a"}], "links": [{"source": "a"}]}}, rules.NOT_A_KEYS_GRAPH),
    ({"graph": {"nodes": [], "links": []}}, rules.NOT_A_KEYS_GRAPH),
    ({"graph": SENT, "merge": "yes"}, rules.MERGE_REFUSED),
])
def test_an_import_the_keys_rule_refuses_asks_nobody(house, params, says):
    assert refused(run(house.client, house.key, rules.IMPORT, params)) == says
    assert grants(house.new_session, house.ws) == 0 and house.seen.imported == []


def test_granted_a_keys_import_runs_once_without_team_access_and_reads_its_own_view(house):
    approval_id = waits(run(house.client, house.key, rules.IMPORT, {"graph": SENT}), rules.IMPORT)
    assert rules.REPLACE_CALLED.format(nodes=2, links=1) in grant(house.new_session, approval_id).reason
    grant_it(house.new_session, house.ws, approval_id)
    [(ws, sent, merge)] = house.seen.imported
    assert (ws, merge) == (house.ws, False)
    assert all("team_access" not in node for node in sent["nodes"])
    assert SENT["nodes"][0]["team_access"] == ["finance"]  # what the key sent is not changed in place
    answer = _call(handlers.handle_import_knowledge_graph, house.ws, {"graph": SENT}, key=f"sdk:{house.key_id}")
    assert answer == {"success": True, "merged": False, "node_count": 2, "edge_count": 1}  # its view, not the meta


def test_a_keys_import_whose_counts_cannot_be_read_answers_as_imported_without_them(house):
    from modules.knowledge.graph_service import GraphifyService

    async def unreadable(self, workspace_id):
        raise ValueError("the stored meta could not be read")

    house.monkeypatch.setattr(GraphifyService, "load_graph", unreadable)
    answer = _call(handlers.handle_import_knowledge_graph, house.ws, {"graph": SENT, "merge": True},
                   key=f"sdk:{house.key_id}")
    assert answer == {"success": True, "merged": True}
    assert len(house.seen.imported) == 1


def test_the_owners_import_answers_as_the_route_does(house):
    answer = _call(handlers.handle_import_knowledge_graph, house.ws, {"graph": SENT, "merge": True})
    assert answer["success"] is True and answer["meta"]["community_count"] == 7
    assert answer["message"] == "Graph imported — 9 nodes, 8 edges, 7 communities"
    assert house.seen.imported[-1][1]["nodes"][0]["team_access"] == ["finance"]


def test_a_key_without_graph_write_is_refused_each(house):
    reader = mint_server_key(house.new_session, house.ws, READ_ONLY)["key"]
    for action, params in ((rules.LABEL, {"community_id": 0, "title": "x"}), (rules.BUILD, {}), (rules.DELETE, {}),
                           (rules.IMPORT, {"graph": SENT})):
        assert refused(run(house.client, reader, action, params)) == SERVER_KEY_REFUSAL, action
    assert grants(house.new_session, house.ws) == 0 and _titles(house)[0] == "Coffee trade"
