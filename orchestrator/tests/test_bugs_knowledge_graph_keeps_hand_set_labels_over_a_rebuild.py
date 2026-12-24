"""A community's title and summary stay over a rebuild, an incremental build and an import.

Each of them clustered the graph again and wrote ``communities.json`` afresh (``GraphifyService._export_graph``), so
a label set through ``set_community_label`` (marked ``edited``) was lost, and so was every title the model wrote in the
last full build. A label now goes to the new community holding most of its old members (``community_labels``); one the
model wrote only where the new community has no title and is largely the old one. Stood in for: the graph's store, as a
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
    carried = labels.carry_labels([ROASTERS, MODELS_OWN], new)
    assert carried == [{**new[0], "title": "Staff"}, {**new[1], "title": "Roasters", "summary": "Who roasts the house blend",
                                "edited": True}]
    assert new == before


def test_a_title_the_model_wrote_is_kept_where_there_is_none_and_never_over_a_fresh_one():
    old = {"community_id": 3, "members": ["a", "b"], "title": "Suppliers", "summary": "Who sells to us", "rank": 0}
    untitled = {"community_id": 0, "members": ["a", "b", "c"]}
    fresh = {**untitled, "title": "Importers", "rank": 0}
    assert labels.carry_labels([old], [untitled]) == [
        {**untitled, "title": "Suppliers", "summary": "Who sells to us"}]  # not marked as a person's
    assert labels.carry_labels([old], [fresh]) == [fresh]


SUPPLIERS = {"community_id": 3, "members": ["a", "b", "c", "d"], "title": "Suppliers", "summary": "Who sells to us"}


def test_a_summary_the_model_wrote_goes_when_something_it_was_written_from_has_left_the_graph():
    new = {"community_id": 0, "members": ["a", "b", "c", "e"]}
    assert labels.carry_labels([SUPPLIERS], [new]) == [{**new, "title": "Suppliers"}]
    moved = [new, {"community_id": 1, "members": ["d"]}]  # still in the graph, in another community
    assert labels.carry_labels([SUPPLIERS], moved)[0]["summary"] == "Who sells to us"


@pytest.mark.parametrize("members", [
    ["a", "b"],  # half of the old one is gone: enough for a person's label only
    ["a", "b", "c", "d", "e", "f", "g", "h", "i"],  # most of it is new
])
def test_a_label_the_model_wrote_is_not_carried_to_a_community_that_changed_much(members):
    new = [{"community_id": 0, "members": members}]
    assert labels.carry_labels([SUPPLIERS], new) == new
    by_hand = {**SUPPLIERS, "edited": True}
    assert labels.carry_labels([by_hand], new) == [{**new[0], "title": "Suppliers", "summary": "Who sells to us",
                                                    "edited": True}]


def test_a_label_whose_members_are_spread_thin_is_not_carried():
    old = {**ROASTERS, "members": ["a", "b", "c", "d"]}
    new = [{"community_id": i, "members": [member, f"{member}-new"]} for i, member in enumerate("abcd")]
    assert labels.carry_labels([old], new) == new


def test_two_labelled_communities_joined_into_one_keep_the_label_of_the_one_with_more_members_there():
    big = {**ROASTERS, "members": ["a", "b", "c"], "title": "Big"}
    small = {**ROASTERS, "community_id": 9, "members": ["d"], "title": "Small"}
    new = [{"community_id": 0, "members": ["a", "b", "c", "d"]}]
    assert labels.carry_labels([small, big], new)[0]["title"] == "Big"


def test_with_no_communities_file_or_one_that_is_not_json_the_new_communities_are_written_as_they_are():
    new = [{"community_id": 0, "members": ["a"]}]
    assert asyncio.run(labels.with_carried_labels(_Store(), _COMMUNITIES_JSON_PATH, new)) is new
    unread = _Store(files={_COMMUNITIES_JSON_PATH: "{not json"})
    assert asyncio.run(labels.with_carried_labels(unread, _COMMUNITIES_JSON_PATH, new)) is new


def test_a_store_that_cannot_be_read_stops_the_rebuild_rather_than_drop_the_labels():
    down = _Store(answer={"success": False, "error": "connection refused"})
    with pytest.raises(RuntimeError):
        asyncio.run(labels.with_carried_labels(down, _COMMUNITIES_JSON_PATH, []))


def test_the_export_every_rebuild_and_import_runs_keeps_the_hand_set_label():
    store = _Store(files={_COMMUNITIES_JSON_PATH: json.dumps([ROASTERS, MODELS_OWN])})
    graph = nx.Graph()
    graph.add_nodes_from(["harbour-blend", "kiln-bakehouse", "oat-latte"])
    communities = {0: ["harbour-blend", "kiln-bakehouse", "oat-latte"]}
    asyncio.run(GraphifyService()._export_graph(store, graph, communities, [], None))
    written = json.loads(store.files[_COMMUNITIES_JSON_PATH])
    assert written == [{"community_id": 0, "member_count": 3, "members": communities[0], "title": "Roasters",
                        "summary": "Who roasts the house blend", "edited": True}]
