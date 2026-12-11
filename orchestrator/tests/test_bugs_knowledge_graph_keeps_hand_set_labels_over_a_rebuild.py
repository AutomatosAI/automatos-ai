"""A community title and summary a person set stay over a rebuild, an incremental build and an import.

Each of them clustered the graph again and wrote ``communities.json`` afresh (``GraphifyService._export_graph``), so
a label set through ``set_community_label`` (marked ``edited``) was lost, and nothing read the mark. The label now goes
to the new community holding most of its old members (``community_labels``). Stood in for: the graph's store, as a
dict; the graph is a real networkx graph with no edges, so no page is drawn.
"""
from __future__ import annotations

import asyncio
import copy
import json

import networkx as nx
import pytest

from modules.knowledge import community_labels as labels
from modules.knowledge.graph_service import _COMMUNITIES_JSON_PATH, GraphifyService

ROASTERS = {"community_id": 5, "member_count": 2, "members": ["harbour-blend", "kiln-bakehouse"],
            "title": "Roasters", "summary": "Who roasts the house blend", "edited": True}
MODELS_OWN = {"community_id": 6, "member_count": 1, "members": ["recruiter"], "title": "Staff"}


class _Store:
    def __init__(self, answer=None, files=None):
        self.answer, self.files = answer, dict(files or {})

    async def read_file(self, path):
        if self.answer is not None:
            return self.answer
        if path not in self.files:
            return {"success": False, "error": "not_found", "status_code": 404}
        return {"success": True, "content": self.files[path]}

    async def write_file(self, path, content):
        self.files[path] = content
        return {"success": True}


def test_a_hand_set_label_goes_to_the_renumbered_community_and_wins_over_the_models_title():
    new = [{"community_id": 0, "member_count": 1, "members": ["recruiter"]},
           {"community_id": 1, "member_count": 3, "members": ["harbour-blend", "kiln-bakehouse", "oat-latte"],
            "title": "Coffee", "summary": "Drinks"}]
    before = copy.deepcopy(new)
    carried = labels.carry_hand_set_labels([ROASTERS, MODELS_OWN], new)
    assert carried == [new[0], {**new[1], "title": "Roasters", "summary": "Who roasts the house blend",
                                "edited": True}]
    assert new == before


def test_a_label_whose_members_are_spread_thin_is_not_carried():
    old = {**ROASTERS, "members": ["a", "b", "c", "d"]}
    new = [{"community_id": i, "members": [member, f"{member}-new"]} for i, member in enumerate("abcd")]
    assert labels.carry_hand_set_labels([old], new) == new


def test_two_labelled_communities_joined_into_one_keep_the_label_of_the_one_with_more_members_there():
    big = {**ROASTERS, "members": ["a", "b", "c"], "title": "Big"}
    small = {**ROASTERS, "community_id": 9, "members": ["d"], "title": "Small"}
    new = [{"community_id": 0, "members": ["a", "b", "c", "d"]}]
    assert labels.carry_hand_set_labels([small, big], new)[0]["title"] == "Big"


def test_with_no_communities_file_or_one_that_is_not_json_the_new_communities_are_written_as_they_are():
    new = [{"community_id": 0, "members": ["a"]}]
    assert asyncio.run(labels.with_hand_set_labels(_Store(), _COMMUNITIES_JSON_PATH, new)) is new
    unread = _Store(files={_COMMUNITIES_JSON_PATH: "{not json"})
    assert asyncio.run(labels.with_hand_set_labels(unread, _COMMUNITIES_JSON_PATH, new)) is new


def test_a_store_that_cannot_be_read_stops_the_rebuild_rather_than_drop_the_labels():
    down = _Store(answer={"success": False, "error": "connection refused"})
    with pytest.raises(RuntimeError):
        asyncio.run(labels.with_hand_set_labels(down, _COMMUNITIES_JSON_PATH, []))


def test_the_export_every_rebuild_and_import_runs_keeps_the_hand_set_label():
    store = _Store(files={_COMMUNITIES_JSON_PATH: json.dumps([ROASTERS, MODELS_OWN])})
    graph = nx.Graph()
    graph.add_nodes_from(["harbour-blend", "kiln-bakehouse", "oat-latte"])
    communities = {0: ["harbour-blend", "kiln-bakehouse", "oat-latte"]}
    asyncio.run(GraphifyService()._export_graph(store, graph, communities, [], None))
    written = json.loads(store.files[_COMMUNITIES_JSON_PATH])
    assert written == [{"community_id": 0, "member_count": 3, "members": communities[0], "title": "Roasters",
                        "summary": "Who roasts the house blend", "edited": True}]
