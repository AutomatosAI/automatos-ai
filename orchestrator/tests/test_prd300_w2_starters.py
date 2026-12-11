"""PRD-300 Wave 2 (US-203): ``GET /api/dashboards/starters``, the starting points a first visit offers.

* Four, in this order: ``agents_week``, ``shop_week``, ``inbox_diary``, ``support_queue``; each
  ``{key, title, described_as, apps, ready, document}``, its apps ``{app, label, connected}``.
* ``agents_week`` needs no app, is ready, and carries a document built only from core's named reads that passes
  the page check, the feeds' check and the workspace's check for a manager; it draws real figures as a draft.
* The others carry no document; ``ready`` is true only when every app they need is connected. An app is named as
  the connection rows and the action cache name it (upper case); its label is the app cache's when it has one.
* Titles and sentences are a person's words, with no dash between clauses.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import pytest

from api import kpi_api
from config import config
from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.document import checked_page, feeds_of
from services.dashboards.checks import checked_document
from services.dashboards.feeds.definition import KIND_AUTOMATOS, checked_feeds
from services.dashboards.feeds.reads import NAMED_READS
from services.dashboards.starters import STARTERS, StarterApp, agents_week_document, starter_answer
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

STARTERS_URL = d.DASHBOARDS + "/starters"
KEYS = ["agents_week", "shop_week", "inbox_diary", "support_queue"]
APPS = {"agents_week": [], "shop_week": ["SHOPIFY"], "inbox_diary": ["GMAIL", "GOOGLECALENDAR"],
        "support_queue": ["ZENDESK"]}
PERFORMANCE = {"agents": [{"agent_id": 1, "name": "Ada", "success_rate": 0.9, "tasks_completed": 5,
                           "avg_completion_seconds": 30.0},
                          {"agent_id": 2, "name": "Bo", "success_rate": 1.0, "tasks_completed": 2,
                           "avg_completion_seconds": 20.0}],
               "total_agents": 2, "period": "7d"}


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
def manager(db, ws):
    return d.client_factory(db)(h.member(db, ws, "owner")[0])


def test_the_four_starting_points_in_order_with_their_apps(manager):
    answer = manager.get(STARTERS_URL)

    assert answer.status_code == 200, answer.text
    starters = answer.json()["starters"]
    assert [item["key"] for item in starters] == KEYS
    for item in starters:
        assert set(item) == {"key", "title", "described_as", "apps", "ready", "document"}
        assert [app["app"] for app in item["apps"]] == APPS[item["key"]]
        assert all(set(app) == {"app", "label", "connected"} for app in item["apps"])
        assert (item["document"] is not None) == (item["key"] == "agents_week")
    by_key = {item["key"]: item for item in starters}
    assert by_key["agents_week"]["ready"] is True
    assert [by_key[key]["ready"] for key in KEYS[1:]] == [False, False, False]
    assert by_key["shop_week"]["described_as"] == "Orders and refunds this week, and what sold best."


def test_a_starting_point_is_ready_once_every_app_it_needs_is_connected(db, ws, manager):
    f.connect(db, ws, "SHOPIFY", "GMAIL")
    db.commit()

    by_key = {item["key"]: item for item in manager.get(STARTERS_URL).json()["starters"]}

    assert (by_key["shop_week"]["ready"], by_key["shop_week"]["apps"][0]["connected"]) == (True, True)
    assert by_key["inbox_diary"]["ready"] is False
    assert [app["connected"] for app in by_key["inbox_diary"]["apps"]] == [True, False]


def test_an_apps_label_comes_from_the_cache_when_it_has_one_else_from_the_table():
    starter = next(item for item in STARTERS if item.key == "inbox_diary")

    answer = starter_answer(starter, {"GMAIL": "Gmail (Google)", "GOOGLECALENDAR": "GOOGLECALENDAR"}, ("GMAIL",))

    assert answer["apps"] == [{"app": "GMAIL", "label": "Gmail (Google)", "connected": True},
                              {"app": "GOOGLECALENDAR", "label": "Google Calendar", "connected": False}]
    assert answer["ready"] is False and StarterApp("GMAIL", "Gmail") in starter.apps


def test_the_words_are_a_persons_with_no_dash():
    for starter in STARTERS:
        for words in (starter.title, starter.described_as, *(app.label for app in starter.apps)):
            assert words and "—" not in words and "–" not in words
        assert starter.described_as.endswith(".")


def test_agents_week_reads_only_cores_numbers_and_passes_every_check(db, ws):
    document = agents_week_document()
    page = checked_page(document, kind=DASHBOARD, surface_id="starter_check")
    feeds = checked_feeds(page.feeds)

    assert feeds and all(feed.kind == KIND_AUTOMATOS for feed in feeds)
    assert all(feed.source["read"] in NAMED_READS for feed in feeds)
    checked = checked_document(db, ws, document, "starter_check")
    assert [feed.key for feed in checked.feeds] == list(feeds_of(document))
    components = [item["component"] for item in document["createSurface"]["components"]]
    assert components.count("Stat") >= 2 and components.count("Chart") == 1
    assert agents_week_document() == document and agents_week_document() is not document


def test_agents_week_draws_its_figures_as_a_draft(db, ws, manager, monkeypatch):
    monkeypatch.setattr(kpi_api, "get_agent_performance", lambda **_kw: PERFORMANCE)
    monkeypatch.setattr("api.activity.get_board_stats", lambda **_kw: {"total_tasks": 6})
    document = manager.get(STARTERS_URL).json()["starters"][0]["document"]

    answer = manager.post(d.DASHBOARDS + "/draft", json={"document": document})

    assert answer.status_code == 200, answer.text
    (message,) = answer.json()["messages"]
    states = message["createSurface"]["dataModel"]["feeds"]
    assert {key: state["status"] for key, state in states.items()} == {
        "tasks_done": "ok", "agents_working": "ok", "board_tasks": "ok", "done_by_agent": "ok"}
    assert (states["tasks_done"]["data"], states["agents_working"]["data"]) == ({"value": 7}, {"value": 2})
    assert states["board_tasks"]["data"] == {"value": 6}
    assert states["done_by_agent"]["data"] == {"points": [{"x": "Ada", "y": 5}, {"x": "Bo", "y": 2}]}


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_only_a_manager_is_offered_starting_points(db, ws, role):
    client = d.client_factory(db)(h.member(db, ws, role)[0])

    assert client.get(STARTERS_URL).status_code == 403
