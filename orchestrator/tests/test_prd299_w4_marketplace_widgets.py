"""PRD-299 wave 4 (part marketplace-b): a server key reads the widget Marketplace and its workspace's widgets.

Through POST /api/v1/mcp with real keys, the real handlers and the real database, and the handlers called directly
for every other turn:

- marketplace:read: platform_browse_widget_marketplace gives the published widgets only, searched and sorted as
  asked, with the total over what matches, and never who made a widget (its developer's account id and name); the
  descriptions the developer wrote come in one block inside the outside-text mark, by widget id;
  platform_get_marketplace_widget gives one published widget whole and, asked, a page of its published reviews:
  each review's row without its writer's account id, and the reviews' titles and texts inside the outside-text
  mark, as is each text the widget's developer wrote; an unpublished widget answers as not found; a widget id that is no UUID, and a page past its bound, are
  refused in their own sentences before anything is read;
- workspace:read: platform_list_workspace_widgets lists the key's own workspace's live installations, never
  another workspace's or an uninstalled one, without who installed each or the workspace's id;
- off a key's turn the developer and the installer are given as REST gives them: the developer by display name,
  and the developer's account id only to the developer, so to no one on an action's call, which names no reader;
  the reviewer's account id is never in an action's answer, on any turn; an unpublished widget answers as not
  found on every turn;
- the REST routes answer through the same service as before: the developer is named, the featured widgets are
  the first page of the most installed, the installed widgets name who installed them, and a review's writer
  reads their own account id on it;
- a key without the scope is refused each action.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_widget_marketplace import NOT_A_WIDGET_ID, WIDGET_NOT_FOUND
from modules.tools.discovery.read_bounds import NOT_WHOLE
from modules.tools.discovery.widget_marketplace_key_view import REVIEW_WORDS, WIDGET_WORDS
from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_catalogue import sweep
from tests.helpers_prd299_w4_marketplace import widget_tables

MARKET = ("mcp:connect", "marketplace:read")
WORKSPACE = ("mcp:connect", "workspace:read")
OTHER = ("mcp:connect", "analytics:read")
BROWSE, GET, INSTALLED = ("platform_browse_widget_marketplace", "platform_get_marketplace_widget",
                          "platform_list_workspace_widgets")
TABLES = ("tool_execution_logs", "widget_installations", "sdk_api_keys")
DEVELOPER = "Dana Developer"
DESCRIPTION = "A checkout widget."
REVIEW_TEXT = "Works well on the checkout page."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # create_all does not build them; an install's migrations do
    yield eng
    eng.dispose()


def _person(s, tag, name):
    return s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) "
        "RETURNING id"), {"u": f"prd299w-{tag}-{name}", "e": f"prd299w-{tag}-{name}@example.invalid", "n": name,
                          "c": f"user_prd299w_{tag}_{name}"}).scalar()


def _widget(s, tag, suffix, status, installs, developer):
    return s.execute(text(
        "INSERT INTO marketplace_widgets (id, name, display_name, description, developer_id, developer_name, "
        "version, readme, status, install_count, categories, published_at) VALUES (gen_random_uuid(), :n, :d, "
        ":about, :dev, :devname, '1.0.0', 'Read me.', :st, :i, ARRAY['commerce'], now()) "
        "RETURNING id"), {"n": f"prd299w-{tag}-{suffix}", "d": f"Widget {tag} {suffix}", "dev": developer,
                          "devname": DEVELOPER, "st": status, "i": installs, "about": DESCRIPTION}).scalar()


def _install(s, ws, widget, person, uninstalled=False):
    s.execute(text(
        "INSERT INTO widget_installations (id, widget_id, workspace_id, user_id, use_count, uninstalled_at) "
        "VALUES (gen_random_uuid(), :w, CAST(:ws AS uuid), :u, 3, CASE WHEN :gone THEN now() END)"),
        {"w": widget, "ws": ws, "u": person, "gone": uninstalled})


def _review(s, widget, person):
    s.execute(text(
        "INSERT INTO widget_reviews (id, widget_id, user_id, rating, title, body, is_verified_purchase, status) "
        "VALUES (gen_random_uuid(), :w, :u, 5, 'Great', :b, true, 'published')"),
        {"w": widget, "u": person, "b": REVIEW_TEXT})


def _seed(new_session, ws, other, tag):
    s = new_session()
    people = {name: _person(s, tag, name) for name in ("dev", "installer", "reviewer")}
    widgets = {"less": _widget(s, tag, "less", "published", 5, people["dev"]),
               "more": _widget(s, tag, "more", "published", 9, people["dev"]),
               "draft": _widget(s, tag, "draft", "draft", 50, people["dev"])}
    _install(s, ws, widgets["less"], people["installer"])
    _install(s, ws, widgets["more"], people["installer"], uninstalled=True)
    _install(s, other, widgets["more"], people["installer"])
    _review(s, widgets["less"], people["reviewer"])
    s.commit()
    s.close()
    return {name: str(widget) for name, widget in widgets.items()}, people


@pytest.fixture
def market(new_session, monkeypatch):
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-widgets"), make_workspace(new_session, "prd299-widgets-other")
    widgets, people = _seed(new_session, ws, other, tag)
    yield NS(ws=ws, other=other, tag=tag, widgets=widgets, people=people, new_session=new_session,
             client=route_client(monkeypatch))
    pattern = {"n": f"prd299w-{tag}-%"}
    sweep(new_session, (ws, other), TABLES, (
        ("DELETE FROM widget_reviews WHERE widget_id IN (SELECT id FROM marketplace_widgets WHERE name LIKE :n)",
         pattern),
        ("DELETE FROM widget_installations WHERE widget_id IN (SELECT id FROM marketplace_widgets WHERE name LIKE "
         ":n)", pattern),
        ("DELETE FROM marketplace_widgets WHERE name LIKE :n", pattern),
        ("DELETE FROM users WHERE id = ANY(:ids)", {"ids": list(people.values())}),
    ))


def _run(market, key, action, params):
    return call_tool(market.client, key, "run_action", {"action": action, "params": params})


def _answer(reply):
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _direct(market, handler, params):
    s = market.new_session()
    try:
        return asyncio.run(handler(s, UUID(market.ws), params))
    finally:
        s.close()


# ── platform_browse_widget_marketplace ───────────────────────────────────────


def test_a_key_browses_the_published_widgets_most_installed_first_and_never_who_made_them(market):
    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    answer = _answer(call_tool(market.client, key, BROWSE, {"search": f"prd299w-{market.tag}"}))
    assert [widget["id"] for widget in answer["widgets"]] == [market.widgets["more"], market.widgets["less"]]
    assert (answer["total"], answer["page"], answer["page_size"]) == (2, 1, 20)
    for widget in answer["widgets"]:
        assert "developer_id" not in widget and "developer_name" not in widget and "description" not in widget
        assert widget["status"] == "published" and widget["categories"] == ["commerce"]
    words = answer[WIDGET_WORDS]
    assert words.startswith(BEGIN_MARKER) and words.endswith(END_MARKER) and DESCRIPTION in words
    assert market.widgets["more"] in words and market.widgets["less"] in words
    assert DEVELOPER not in tool_text(call_tool(market.client, key, BROWSE, {"search": f"prd299w-{market.tag}"}))


def test_a_key_pages_and_filters_the_widgets(market):
    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    answer = _answer(_run(market, key, BROWSE, {"search": f"prd299w-{market.tag}", "page_size": 1, "page": 2,
                                                "pricing": "free", "category": "commerce"}))
    assert [widget["id"] for widget in answer["widgets"]] == [market.widgets["less"]]
    assert answer["total"] == 2


def test_a_browse_past_its_bounds_is_refused_in_its_own_sentence(market):
    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    reply = _run(market, key, BROWSE, {"page_size": 51})
    assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="page_size", low=1, high=50,
                                                                         said=51))
    reply = _run(market, key, BROWSE, {"page": "2"})
    assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="page", low=1, high=500, said="2"))
    reply = _run(market, key, BROWSE, {"sort": "cheapest"})
    assert reply["isError"] is True and "sort must be one of: popular, newest, rating" in tool_text(reply)


def test_off_a_keys_turn_the_browse_names_the_developer_as_rest_does(market):
    from modules.tools.discovery.handlers_widget_marketplace import browse_widget_marketplace

    answer = _direct(market, browse_widget_marketplace, {"search": f"prd299w-{market.tag}"})
    assert {widget["developer_name"] for widget in answer["widgets"]} == {DEVELOPER}
    assert {widget["description"] for widget in answer["widgets"]} == {DESCRIPTION} and WIDGET_WORDS not in answer
    assert {widget["developer_id"] for widget in answer["widgets"]} == {None}  # the developer's id: the developer's


# ── platform_get_marketplace_widget ──────────────────────────────────────────


def test_a_key_reads_a_published_widget_with_its_reviews_marked_as_outside_text(market):
    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    reply = call_tool(market.client, key, GET, {"widget_id": market.widgets["less"], "include_reviews": True})
    answer = _answer(reply)
    assert answer["widget"]["id"] == market.widgets["less"]
    for name, written in (("readme", "Read me."), ("description", DESCRIPTION)):
        shown = answer["widget"][name]
        assert shown.startswith(BEGIN_MARKER) and written in shown and shown.endswith(END_MARKER), name
    assert "developer_id" not in answer["widget"] and "developer_name" not in answer["widget"]
    assert answer["reviews_total"] == 1 and answer["reviews"][0]["rating"] == 5
    assert answer["reviews"][0]["is_verified_purchase"] is True
    assert "user_id" not in answer["reviews"][0] and "body" not in answer["reviews"][0]
    words = answer[REVIEW_WORDS]
    assert words.startswith(BEGIN_MARKER) and words.endswith(END_MARKER) and REVIEW_TEXT in words
    assert "user_id" not in tool_text(reply)


def test_an_unpublished_widget_answers_as_not_found_on_every_turn(market):
    from modules.tools.discovery.handlers_widget_marketplace import get_marketplace_widget

    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    reply = _run(market, key, GET, {"widget_id": market.widgets["draft"]})
    assert (reply["isError"], tool_text(reply)) == (True, WIDGET_NOT_FOUND)
    assert _direct(market, get_marketplace_widget, {"widget_id": market.widgets["draft"]}) == {
        "success": False, "error": WIDGET_NOT_FOUND}


def test_a_widget_id_that_is_no_uuid_and_a_reviews_page_past_its_bound_are_refused(market):
    key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    reply = _run(market, key, GET, {"widget_id": "1 OR 1=1"})
    assert (reply["isError"], tool_text(reply)) == (True, NOT_A_WIDGET_ID.format(said="1 OR 1=1"))
    reply = _run(market, key, GET, {"widget_id": market.widgets["less"], "include_reviews": True,
                                    "reviews_page_size": 60})
    assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="reviews_page_size", low=1, high=50,
                                                                         said=60))


def test_off_a_keys_turn_the_widget_names_its_developer_and_never_the_reviewer(market):
    from modules.tools.discovery.handlers_widget_marketplace import get_marketplace_widget

    answer = _direct(market, get_marketplace_widget, {"widget_id": market.widgets["less"], "include_reviews": True})
    assert answer["widget"]["developer_name"] == DEVELOPER and answer["widget"]["readme"] == "Read me."
    assert answer["reviews"][0]["body"] == REVIEW_TEXT and "user_id" not in answer["reviews"][0]
    assert REVIEW_WORDS not in answer


# ── platform_list_workspace_widgets ──────────────────────────────────────────


def test_a_key_lists_its_own_workspaces_live_widgets_without_who_installed_them(market):
    key = mint_server_key(market.new_session, market.ws, WORKSPACE)["key"]
    reply = call_tool(market.client, key, INSTALLED, {})
    answer = _answer(reply)
    assert [row["widget_id"] for row in answer["widgets"]] == [market.widgets["less"]] and answer["count"] == 1
    row = answer["widgets"][0]
    assert set(row) == {"id", "widget_id", "installed_at", "last_used_at", "use_count", "widget"}
    assert row["use_count"] == 3 and row["widget"]["name"] == f"prd299w-{market.tag}-less"
    assert "developer_name" not in row["widget"] and market.ws not in tool_text(reply)
    assert "description" not in row["widget"] and DESCRIPTION in answer[WIDGET_WORDS]
    assert answer[WIDGET_WORDS].startswith(BEGIN_MARKER) and answer[WIDGET_WORDS].endswith(END_MARKER)


def test_off_a_keys_turn_the_installed_widgets_name_who_installed_them(market):
    from modules.tools.discovery.handlers_widget_marketplace import list_workspace_widgets

    answer = _direct(market, list_workspace_widgets, {})
    assert [row["user_id"] for row in answer["widgets"]] == [str(market.people["installer"])]
    assert answer["widgets"][0]["workspace_id"] == market.ws


def test_a_limit_past_its_bound_is_refused(market):
    key = mint_server_key(market.new_session, market.ws, WORKSPACE)["key"]
    reply = _run(market, key, INSTALLED, {"limit": 201})
    assert (reply["isError"], tool_text(reply)) == (True, NOT_WHOLE.format(name="limit", low=1, high=200, said=201))


# ── the REST routes answer through the same service ──────────────────────────


def test_the_rest_routes_answer_as_before(market):
    from api import widget_marketplace as routes

    reviewer = NS(workspace_id=UUID(market.ws), user=NS(id=f"user_prd299w_{market.tag}_reviewer"))  # signed in
    s = market.new_session()
    try:
        listed = routes.browse_widgets(q=f"prd299w-{market.tag}", category=None, pricing=None, sort="popular",
                                       page=1, page_size=20, ctx=reviewer, db=s)
        featured = routes.featured_widgets(ctx=reviewer, db=s)
        browsed = routes.browse_widgets(q=None, category=None, pricing=None, sort="popular", page=1, page_size=8,
                                        ctx=reviewer, db=s)
        installed = routes.list_installed_widgets(ctx=reviewer, db=s)
        reviews = routes.list_reviews(market.widgets["less"], page=1, page_size=20, ctx=reviewer, db=s)
    finally:
        s.close()
    assert [w.id for w in listed.widgets] == [market.widgets["more"], market.widgets["less"]]
    assert listed.widgets[0].developer_name == DEVELOPER and listed.total == 2
    assert listed.widgets[0].developer_id is None  # the reviewer is not the developer
    assert [w.id for w in featured] == [w.id for w in browsed.widgets]
    assert [i.user_id for i in installed] == [str(market.people["installer"])]
    assert reviews.reviews[0].user_id == str(market.people["reviewer"])


# ── scopes ───────────────────────────────────────────────────────────────────


def test_a_key_without_the_scope_is_refused_each_action(market):
    other = mint_server_key(market.new_session, market.ws, OTHER)["key"]
    for action, params in ((BROWSE, {}), (GET, {"widget_id": market.widgets["less"]}), (INSTALLED, {})):
        reply = _run(market, other, action, params)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    market_key = mint_server_key(market.new_session, market.ws, MARKET)["key"]
    reply = _run(market, market_key, INSTALLED, {})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    workspace_key = mint_server_key(market.new_session, market.ws, WORKSPACE)["key"]
    reply = _run(market, workspace_key, BROWSE, {})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
