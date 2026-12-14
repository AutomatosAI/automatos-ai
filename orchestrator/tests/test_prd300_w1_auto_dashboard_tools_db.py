"""PRD-300 Wave 1 (US-113): Auto's four dashboard tools on the database, through the real dashboards service.

* The read tool lists only the dashboards the person may open (a viewer sees a ``workspace`` dashboard and not a
  ``managers`` one; an owner sees both), and one dashboard comes back with its stored document as data.
* The save tool makes a dashboard marked as made by Auto, and saves a version; a refused document answers the
  service's own sentence and makes nothing.
* D7: no value from a connected app reaches the model. A marker text in the fake executor's answer is nowhere in
  the trial tool's whole answer, as JSON; nor is the provider's error text when the app fails.
* The sources tool lists the connected app's read actions at most ``ACTIONS_PER_CALL`` at a time with the sentence
  that says which offset reads on and how to narrow them, narrows by ``search``, and gives a schema over the size
  as its outline.

No network: the executor is a fake (``feed_run.default_executor``).
"""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from config import config
from core.models.dashboards import Dashboard
from modules.tools.discovery import handlers_dashboard_sources as sources
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_guide_parts import GUIDE_INDEX
from services.dashboards import audit, feed_run
from services.dashboards.access import NO_DASHBOARD
from services.dashboards.feed_run import NO_ANSWER
from services.dashboards.records import NewDashboard, make_dashboard
from services.dashboards.shapes.outline import outline_of
from services.module_host.module_pages import PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MARKER = "Marker Customer, 12 Pine Road, owes 4410.17"
MARKED_ORDERS = {"orders": [{"id": 1, "total": "12.50", "note": MARKER, "customer": {"name": MARKER}},
                            {"id": 2, "total": "7.50", "note": MARKER, "customer": {"name": MARKER}}]}
EXTRA_ACTIONS = 30
BIG_SCHEMA = {"type": "object", "properties": {f"field_{i}": {"type": "string", "description": "y" * 80}
                                               for i in range(60)}}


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
def shop(db, ws):
    return r.shop(db, ws)


@pytest.fixture
def executor(monkeypatch):
    fake = r.FakeExecutor(answer=r.result_of(MARKED_ORDERS))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    return fake


def _call(handler, db, ws, pk, **params):
    """A tool call made for the person ``pk`` (None: for nobody), as the executor hands it to the handler."""
    given = dict(params)
    if pk is not None:
        given["_driving_user_id"] = pk
    return asyncio.run(handler(db, ws, given))


# ── the read tool ─────────────────────────────────────────────────────────────

def test_the_read_lists_only_what_the_person_may_open(db, ws, owner):
    caller = r.caller_of(ws, owner[1])
    everyone = r.make(db, caller, {}, audience="workspace")
    managers = r.make(db, caller, {}, audience="managers")
    viewer = h.member(db, ws, "viewer")

    seen_by_viewer = _call(handlers.read_dashboard_tool, db, ws, viewer[1])
    seen_by_owner = _call(handlers.read_dashboard_tool, db, ws, owner[1])

    assert [item["id"] for item in seen_by_viewer["dashboards"]] == [r.dashboard_id_of(everyone)]
    assert sorted(item["id"] for item in seen_by_owner["dashboards"]) == sorted(
        [r.dashboard_id_of(everyone), r.dashboard_id_of(managers)])
    assert seen_by_viewer["guide"] == list(GUIDE_INDEX) and "catalogue" not in seen_by_viewer


def test_one_dashboard_comes_back_with_its_document_as_data(db, ws, owner):
    made = r.make(db, r.caller_of(ws, owner[1]), {"board": d.board_feed()}, audience="managers")
    viewer = h.member(db, ws, "viewer")

    read = _call(handlers.read_dashboard_tool, db, ws, owner[1], dashboard_id=r.dashboard_id_of(made))
    refused = _call(handlers.read_dashboard_tool, db, ws, viewer[1], dashboard_id=r.dashboard_id_of(made))

    assert read["success"] is True and read["document_data"] == made["document"]
    assert read["about_document_data"] == handlers.DOCUMENT_IS_DATA and read["can_change"] is True
    assert refused == {"success": False, "error": NO_DASHBOARD}


# ── the save tool ─────────────────────────────────────────────────────────────

def test_the_save_makes_a_dashboard_marked_as_made_by_auto(db, ws, owner):
    document = d.document({"board": d.board_feed()})

    answer = _call(handlers.save_dashboard_tool, db, ws, owner[1], title="Board this week", document=document,
                   described_as="how many tasks the board holds", audience="workspace")

    assert answer["success"] is True, answer
    assert (answer["waiting"], answer["message"]) == (False, handlers.MADE_SHOWN)
    assert answer["dashboard"]["made_by_auto"] is True
    db.expire_all()
    row = db.get(Dashboard, uuid.UUID(answer["dashboard"]["id"]))
    assert (row.made_by_auto, row.title, row.audience, row.created_by) == (True, "Board this week", "workspace",
                                                                          owner[1])
    assert [entry[0] for entry in d.audit_rows(db, ws)] == [audit.DASHBOARD_MADE]


def test_the_save_with_an_id_saves_a_version(db, ws, owner):
    made = r.make(db, r.caller_of(ws, owner[1]), {})

    answer = _call(handlers.save_dashboard_tool, db, ws, owner[1], dashboard_id=r.dashboard_id_of(made),
                   document=d.document(heading="Board, changed"), note="A new heading")

    assert (answer["success"], answer["message"]) == (True, handlers.SAVED_SHOWN)
    shown = _call(handlers.read_dashboard_tool, db, ws, owner[1], dashboard_id=r.dashboard_id_of(made))
    assert shown["document_data"]["createSurface"]["components"][1]["text"] == "Board, changed"


def test_a_refused_document_answers_the_services_sentence_and_makes_nothing(db, ws, owner):
    bad = d.document()
    bad["createSurface"]["components"][1]["colour"] = "red"
    with pytest.raises(PageProblem) as service:
        make_dashboard(db, r.caller_of(ws, owner[1]), NewDashboard(title="Bad", document=bad))

    answer = _call(handlers.save_dashboard_tool, db, ws, owner[1], title="Bad", document=bad)

    assert answer == {"success": False, "error": service.value.message}
    db.expire_all()
    assert db.query(Dashboard).filter(Dashboard.workspace_id == ws).count() == 0


# ── the trial tool: no value reaches the model (D7) ───────────────────────────

def test_a_marker_in_the_apps_answer_is_nowhere_in_the_trials_answer(db, ws, owner, shop, executor):
    answer = _call(handlers.try_dashboard_feed_tool, db, ws, owner[1], feed=r.orders_feed(*shop))

    assert (answer["success"], answer["status"], answer["error"]) == (True, "ok", None), answer
    # The action's stored output names "orders" alone, so each order's own keys are only counted.
    assert answer["answer_outline"] == {"orders": {"list": 2, "first": {"map": 4, "each": "number"}}}
    assert answer["answer_outline"] == outline_of(MARKED_ORDERS, {"orders", "data", "successful", "error"})
    assert answer["data_outline"] == {"value": "number"}
    assert answer["about_outlines"] == handlers.OUTLINES_ONLY
    whole = json.dumps(answer)
    assert MARKER not in whole and "Pine" not in whole and "4410" not in whole
    assert len(executor.calls) == 1
    assert [row[0] for row in d.audit_rows(db, ws)] == [audit.FEED_TRIED]


BY_CUSTOMER = {"total": 4, "by_customer": {"Alice": {"spent": 1}, "acme.com": {"spent": 2}, "@janedoe": {"spent": 3},
                                           "U02ABCDEF": {"spent": 4}}}
TOTAL = {"kind": "value", "field": "/total"}


def _customers(db, shop, response_schema):
    app = shop[0]
    action = f"{app}_LIST_CUSTOMERS"
    f.cache_action(db, app, action, response_schema=response_schema)
    db.commit()
    return r.orders_feed(app, action, shape=TOTAL)


def test_keys_of_the_answer_its_stored_output_does_not_name_are_nowhere_in_the_trials_answer(db, ws, owner, shop,
                                                                                            executor):
    executor.answer = r.result_of(BY_CUSTOMER)
    feed = _customers(db, shop, {"type": "object", "properties": {"total": {"type": "integer"},
                                                                    "by_customer": {"type": "object"}}})

    answer = _call(handlers.try_dashboard_feed_tool, db, ws, owner[1], feed=feed)

    assert (answer["success"], answer["status"]) == (True, "ok"), answer
    assert answer["answer_outline"] == {"total": "number", "by_customer": {"map": 4, "each": {"map": 1,
                                                                                             "each": "number"}}}
    whole = json.dumps(answer)
    for key in ("Alice", "acme.com", "@janedoe", "U02ABCDEF", "spent"):
        assert key not in whole


def test_an_action_whose_stored_output_names_nothing_shows_no_key_and_says_so(db, ws, owner, shop, executor):
    executor.answer = r.result_of(BY_CUSTOMER)
    feed = _customers(db, shop, {})

    answer = _call(handlers.try_dashboard_feed_tool, db, ws, owner[1], feed=feed)

    assert (answer["success"], answer["status"], answer["data_outline"]) == (True, "ok", {"value": "number"}), answer
    assert answer["answer_outline"] == {"map": 2, "each": "number"}
    assert handlers.KEYS_HIDDEN in answer["about_outlines"]
    assert "total" not in json.dumps(answer["answer_outline"]) and "by_customer" not in json.dumps(answer)

def test_the_providers_error_text_is_nowhere_in_the_trials_answer(db, ws, owner, shop, executor):
    executor.answer = r.failed_result()

    answer = _call(handlers.try_dashboard_feed_tool, db, ws, owner[1], feed=r.orders_feed(*shop))

    assert (answer["success"], answer["status"]) == (True, "failed")
    assert answer["error"] == NO_ANSWER.format(label="Test Shop")
    assert answer["data_outline"] is None and answer["answer_outline"] is None
    whole = json.dumps(answer)
    assert r.PROVIDER_SECRET_TEXT not in whole and "tok_fake" not in whole


def test_a_trial_for_nobody_is_refused_and_runs_nothing(db, ws, shop, executor):
    answer = _call(handlers.try_dashboard_feed_tool, db, ws, None, feed=r.orders_feed(*shop))

    assert answer["success"] is False and answer["error"]
    assert executor.calls == [] and d.audit_rows(db, ws) == []


# ── the sources tool ──────────────────────────────────────────────────────────

def _more_actions(db, app):
    for number in range(EXTRA_ACTIONS):
        f.cache_action(db, app, f"{app}_LIST_ITEMS_{number:02d}", parameters={"type": "object"})
    f.cache_action(db, app, f"{app}_GET_BIG_REPORT", parameters=BIG_SCHEMA)
    db.commit()


def test_without_an_app_the_sources_list_the_reads_and_the_connected_apps(db, ws, owner, shop):
    answer = _call(sources.list_dashboard_sources_tool, db, ws, owner[1])

    assert answer["success"] is True
    assert "board.stats" in [read["read"] for read in answer["automatos"]]
    assert [app["app"] for app in answer["apps"]] == [shop[0]]


def test_an_apps_actions_are_capped_with_a_sentence_that_says_how_to_narrow_them(db, ws, owner, shop):
    app = shop[0]
    _more_actions(db, app)

    answer = _call(sources.list_dashboard_sources_tool, db, ws, owner[1], app=app.lower())
    listed = answer["app"]

    assert len(listed["actions"]) == sources.ACTIONS_PER_CALL
    assert listed["matching"] == EXTRA_ACTIONS + 2 == answer["page"]["total"]
    assert answer["read_on"] == sources.READ_ACTIONS_ON.format(next_offset=sources.ACTIONS_PER_CALL)
    assert "give search with words of the action's name" in answer["read_on"]


def test_search_narrows_the_actions_and_a_large_schema_is_its_outline(db, ws, owner, shop):
    app = shop[0]
    _more_actions(db, app)

    items = _call(sources.list_dashboard_sources_tool, db, ws, owner[1], app=app, search="items 07")["app"]
    big = _call(sources.list_dashboard_sources_tool, db, ws, owner[1], app=app, search="big report")["app"]

    # 14 Dec 2026: the action that matches every word comes first; those that match some ("items") follow.
    assert [action["action"] for action in items["actions"]][0] == f"{app}_LIST_ITEMS_07"
    assert items["matching"] == EXTRA_ACTIONS and items["about_search"] == sources.SOME_MATCH.format(every=1)
    assert [action["action"] for action in big["actions"]] == [f"{app}_GET_BIG_REPORT"]
    assert set(big["actions"][0]["input"]) == {"outline"} and "y" * 80 not in json.dumps(big)
    assert sources.SCHEMAS_CUT.format(count=1, most=sources.SCHEMA_MAX_CHARS) in big["cut"]


def test_a_viewer_cannot_list_the_sources(db, ws, shop):
    viewer = h.member(db, ws, "viewer")
    answer = _call(sources.list_dashboard_sources_tool, db, ws, viewer[1], app=shop[0])
    assert answer["success"] is False and "owner or admin" in answer["error"]
