"""PRD-299 wave 4 (playbooks): platform_list_playbooks takes the filters the Playbook list routes take.

Through POST /api/v1/mcp, with a real key holding playbooks:read:

- featured, public_only, sort_by and limit give the rows the featured list routes give, and ``total``;
- search reads its words as text (a ``%`` matches only itself);
- with_tag_counts counts the tags of the public Playbooks, most used first, as the categories route does;
- with none of the new filters sent, the answer is the list as it was: every Playbook by id, and no total;
- a filter out of bounds is refused in a sentence naming it;
- another workspace's Playbook is never listed, and a key without playbooks:read is refused.

On a widget turn search applies to the visitor's rows; featured, public_only and sort_by are ignored (the rows come
by id, so their order shows no use count, popularity or rating) and no tag counts are given.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import playbook_list
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_playbooks import done, drop_desk, refused, seed_desk

LIST = "platform_list_playbooks"
READ = ("mcp:connect", "playbooks:read")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    no_redis(monkeypatch)
    desk = seed_desk(new_session)
    desk["key"] = mint_server_key(new_session, desk["ws"], READ)["key"]
    desk["client"] = route_client(monkeypatch)
    desk["new_session"] = new_session
    yield desk
    drop_desk(new_session, [desk["ws"], desk["other"]])


def _list(desk, **params):
    return done(desk["client"], desk["key"], LIST, params)


def _names(answer):
    return [row["name"] for row in answer["playbooks"]]


def test_the_featured_list_is_the_featured_routes_rows(desk):
    answer = _list(desk, featured=True, public_only=True, sort_by="popularity", limit=10)
    assert _names(answer) == ["Weekly menu"] and answer["total"] == 1 and answer["count"] == 1
    assert answer["playbooks"][0]["tags"] == ["menu", "weekly"] and "timer" in answer["playbooks"][0]


def test_public_only_sorted_by_popularity_and_paged(desk):
    first = _list(desk, public_only=True, sort_by="popularity", limit=1)
    second = _list(desk, public_only=True, sort_by="popularity", limit=1, offset=1)
    assert _names(first) == ["Weekly menu"] and _names(second) == ["Stock 100% count"]
    assert first["total"] == second["total"] == 2


def test_search_reads_its_words_as_text(desk):
    assert _names(_list(desk, search="100%")) == ["Stock 100% count"]
    assert _list(desk, search="_")["total"] == 0
    assert _names(_list(desk, search="weekly")) == ["Weekly menu"]


def test_tag_counts_count_the_public_playbooks_most_used_first(desk):
    answer = _list(desk, public_only=True, with_tag_counts=True)
    assert answer["tag_counts"] == [{"name": "weekly", "count": 2}, {"name": "menu", "count": 1},
                                    {"name": "stock", "count": 1}]


def test_with_no_filter_the_list_is_as_it_was(desk):
    answer = _list(desk)
    assert "total" not in answer and "tag_counts" not in answer
    ids = [row["id"] for row in answer["playbooks"]]
    assert ids == sorted(ids) and set(_names(answer)) == {"Weekly menu", "Stock 100% count", "Kitchen notes",
                                                          "House menu"}
    assert "Elsewhere menu" not in str(answer)


@pytest.mark.parametrize(("params", "said"), [
    ({"limit": 0}, playbook_list.LIMIT_OUT_OF_RANGE),
    ({"limit": 101}, playbook_list.LIMIT_OUT_OF_RANGE),
    ({"offset": -1}, playbook_list.OFFSET_OUT_OF_RANGE),
    ({"search": "x" * 201}, playbook_list.SEARCH_TOO_LONG),
    ({"sort_by": "cost"}, playbook_list.SORT_UNKNOWN),
    ({"featured": "yes"}, playbook_list.NOT_TRUE_OR_FALSE.format(field="featured")),
])
def test_a_filter_out_of_bounds_is_refused_in_its_sentence(desk, params, said):
    assert refused(desk["client"], desk["key"], LIST, params) == said


def test_a_key_without_playbooks_read_is_refused(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], ("mcp:connect", "tasks:read"))["key"]
    assert refused(desk["client"], key, LIST, {"featured": True}) == SERVER_KEY_REFUSAL


def _on_a_widget_turn(desk, params):
    from core.security.surface import WIDGET, turn_surface

    s = desk["new_session"]()
    try:
        with turn_surface(WIDGET, ("chat", "playbooks:read")):
            return asyncio.run(playbook_list.list_playbooks(s, UUID(desk["ws"]), params))
    finally:
        s.close()


def test_a_widget_turn_gets_the_visitors_rows_under_search_alone_and_no_tag_counts(desk):
    answer = _on_a_widget_turn(desk, {"search": "menu", "public_only": True, "featured": True,
                                      "with_tag_counts": True})
    assert [row["name"] for row in answer["playbooks"]] == ["Weekly menu", "House menu"]
    assert "tag_counts" not in answer and answer["total"] == 2
    assert all(set(row) == {"id", "name", "description", "step_count", "created_at"} for row in answer["playbooks"])


@pytest.mark.parametrize("sort_by", ["use_count", "popularity", "average_rating", "name"])
def test_on_a_widget_turn_sort_by_does_not_change_the_order(desk, sort_by):
    from sqlalchemy import text

    s = desk["new_session"]()
    s.execute(text("UPDATE workflow_recipes SET use_count = 50, popularity = 99, average_rating = 5.0 "
                   "WHERE id = :id"), {"id": desk["notes"]})
    s.commit()
    s.close()
    ids = [row["id"] for row in _on_a_widget_turn(desk, {"sort_by": sort_by})["playbooks"]]
    assert ids == sorted(ids) == sorted([desk["weekly"], desk["stock"], desk["notes"], desk["house"]])
