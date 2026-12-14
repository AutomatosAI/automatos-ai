"""PRD-300 Wave 1 (US-108, US-109): the checks a dashboard's version passes, in their order, and the limit.

A save runs, in this order, and the first problem answers 422 with its sentence:

1. the page check (``a2ui_pages.document.checked_page``), refusing here a binding to a feed the page does not
   declare, while its feeds are also wrong in both later ways;
2. each feed's structure (``feeds.definition.checked_feeds``), for EVERY feed before any is checked against the
   workspace: a later feed of an unknown kind is refused before an earlier one that names no read of core's;
3. whether the workspace may have each feed (``feeds.allowed.check_allowed``): an app it has not connected, while
   the version is also over the limit;
4. the workspace's limit of tool feeds: this version's and those of every OTHER dashboard's shown version. A
   dashboard's own shown version does not count against its next one.

Each refusal is the package's own sentence, got by calling that package. A dashboard made through the service
with ``made_by_auto`` says so.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Nothing calls Composio: the
connections and the action cache are rows, and the deny list is read through its one seam.
"""
from __future__ import annotations

import pytest

from config import config
from core.models.dashboards import Dashboard
from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.document import PageRefused, checked_page, dashboard_surface_id
from services.dashboards import checks
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.feeds import read_rule, tool_allowed
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.records import NewDashboard, make_dashboard
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

UNKNOWN_KIND = {"source": {"kind": "rss", "address": "https://example.test/feed"},
                "shape": {"kind": "count", "rows": "/items"}}
UNKNOWN_READ = {"source": {"kind": "automatos", "read": "board.nothing"},
                "shape": {"kind": "value", "field": "/total"}}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return h.member(db, ws, "owner")


@pytest.fixture
def manager(db, owner):
    return d.client_factory(db)(owner[0])


@pytest.fixture
def app(db, ws):
    """A connected app with one read action in the action cache: ``(app, action)``."""
    name = f.app_name()
    f.cache_app(db, name)
    f.connect(db, ws, name)
    action = f"{name}_LIST_ORDERS"
    f.cache_action(db, name, action, parameters=f.ORDERS_SCHEMA)
    return name, action


def _refused(manager, document):
    answer = manager.post(d.DASHBOARDS, json={"title": d.TITLE, "document": document})
    assert answer.status_code == 422, answer.text
    return answer.json()["detail"]


def _count(db, ws):
    return db.query(Dashboard).filter(Dashboard.workspace_id == ws).count()


def _tools(app, keys):
    return {key: d.tool_feed(*app) for key in keys}


def test_the_page_check_comes_first(db, ws, manager, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TOOL_FEEDS_PER_WORKSPACE", 0)
    document = d.document({"orders": d.tool_feed("NOTCONNECTED", "NOTCONNECTED_LIST_ORDERS"), "rss": UNKNOWN_KIND})
    create = document["createSurface"]
    create["components"].append({"id": "tile_missing", "component": "Stat", "label": "Missing",
                                 "value": {"@path": "/feeds/missing/data/value"}})
    create["components"][0]["children"].append("tile_missing")
    with pytest.raises(PageRefused) as page:
        checked_page(document, kind=DASHBOARD, surface_id=dashboard_surface_id(d.NO_SUCH_ID),
                     where=checks.DOCUMENT_WHERE)

    assert _refused(manager, document) == page.value.message
    assert "missing" in page.value.message and _count(db, ws) == 0


def test_every_feeds_structure_is_checked_before_any_is_checked_against_the_workspace(db, ws, manager):
    document = d.document({"aaa": UNKNOWN_READ, "bbb": UNKNOWN_KIND})
    with pytest.raises(FeedRefused) as structure:
        checked_feed("bbb", UNKNOWN_KIND)

    assert _refused(manager, document) == structure.value.message
    assert _count(db, ws) == 0


def test_a_feed_the_workspace_may_not_have_is_refused_before_the_limit(db, ws, manager, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TOOL_FEEDS_PER_WORKSPACE", 0)
    other = f.app_name()
    f.cache_app(db, other)
    definition = d.tool_feed(other, f"{other}_LIST_ORDERS")
    problem = feed_problem(db, ws, checked_feed("orders", definition))

    assert problem is not None and problem.status == "not_connected"
    assert _refused(manager, d.document({"orders": definition})) == problem.message
    assert _count(db, ws) == 0


def test_the_limit_counts_the_tool_feeds_of_other_dashboards_shown_versions(db, ws, manager, app, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TOOL_FEEDS_PER_WORKSPACE", 2)
    first = d.make_one(manager, document=d.document(_tools(app, ("one", "two"))))["dashboard"]["id"]

    sentence = _refused(manager, d.document(_tools(app, ("three",))))
    assert sentence == checks.OVER_THE_LIMIT.format(this=1, others=2, total=3, limit=2)
    assert _count(db, ws) == 1

    d.make_one(manager, title="Board only", document=d.document({"board": d.board_feed()}))
    again = manager.put(d.url(first, "/version"), json={"document": d.document(_tools(app, ("uno", "dos")))})
    assert again.status_code == 200, again.text


def test_a_version_within_the_limit_with_good_feeds_of_each_kind_is_saved(db, ws, manager, app):
    feeds = {"orders": d.tool_feed(*app, every=600), "board": d.board_feed()}

    made = d.make_one(manager, document=d.document(feeds))

    assert d.with_feeds(made["document"]) == feeds
    assert checks.shown_tool_feeds_elsewhere(db, ws, d.NO_SUCH_ID) == 1
    assert checks.shown_tool_feeds_elsewhere(db, ws, made["dashboard"]["id"]) == 0


def test_a_dashboard_auto_makes_says_so(db, ws, owner):
    caller = PageCaller(workspace_id=ws, user_id=owner[1], role="owner")

    made = make_dashboard(db, caller, NewDashboard(title="Made by Auto", document=d.document(), made_by_auto=True))

    assert made["dashboard"]["made_by_auto"] is True
    assert d.audit_rows(db, ws)[-1][3]["made_by_auto"] is True


# --------------------------------------------------------------------------- the read rule at a save


def _put_refused(manager, dashboard_id, document):
    answer = manager.put(d.url(dashboard_id, "/version"), json={"document": document})
    assert answer.status_code == 422, answer.text
    return answer.json()["detail"]


def test_a_version_whose_action_reads_by_its_name_but_is_marked_as_a_change_is_refused(db, ws, manager, app):
    name, _ = app
    marked = f"{name}_LIST_REFUNDS"
    f.cache_action(db, name, marked, parameters=f.ORDERS_SCHEMA, tags=["readOnlyHint", "updateHint"])
    made = d.make_one(manager)["dashboard"]["id"]

    sentence = _put_refused(manager, made, d.document({"orders": d.tool_feed(name, marked)}))

    assert sentence == tool_allowed.NOT_A_READ.format(
        key="orders", problem=read_rule.MARKED.format(action=marked, does="changes"))


def test_a_version_whose_action_has_a_read_word_that_is_not_first_is_refused(db, ws, manager, app):
    name, _ = app
    later = f"{name}_ORDERS_LIST"
    f.cache_action(db, name, later, parameters=f.ORDERS_SCHEMA)
    made = d.make_one(manager)["dashboard"]["id"]

    sentence = _put_refused(manager, made, d.document({"orders": d.tool_feed(name, later)}))

    assert sentence == tool_allowed.NOT_A_READ.format(key="orders",
                                                      problem=read_rule.NO_READ_WORD.format(action=later))


def test_a_version_whose_action_the_provider_marks_read_only_is_admitted_though_its_read_word_is_not_first(
        db, ws, manager, app):
    """14 Dec 2026, the maintainer's decision: the provider's read mark, with no change mark and no change verb,
    counts as a read (``read_rule``, check 3)."""
    name, _ = app
    later = f"{name}_ORDERS_LIST"
    f.cache_action(db, name, later, parameters=f.ORDERS_SCHEMA, tags=[" ReadOnlyHint "])
    feed = d.tool_feed(name, later)

    assert feed_problem(db, ws, checked_feed("orders", feed)) is None
    made = d.make_one(manager)["dashboard"]["id"]
    saved = manager.put(d.url(made, "/version"), json={"document": d.document({"orders": feed})})
    assert saved.status_code == 200, saved.text
