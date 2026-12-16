"""PRD-300 §5.5, §5.9 (16 Dec 2026): a connected app's report, as the catalogue sync stores it, through Auto's tools.

The row holds its schemas only in the metadata (``input_parameters``, ``output_parameters``), as a synced one does:

* the sources tool lists the action, though its name begins with no read word, with its parameters and the paths of its
  fields;
* its trial shows the fields' names and never a value of the answer;
* a misspelled field fails the trial and names the closest one; a parameter it needs is asked for before any call;
* what a server key or an agent is told names only the keys its shape writes.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from config import config
from core.models.composio_cache import ComposioActionCache
from modules.tools.discovery import handlers_dashboard_sources as sources
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_maker_tools import OUTLINES, tried
from services.dashboards import feed_run
from services.dashboards.feeds.action_fields import input_listing, output_listing
from services.dashboards.figureless import trial_said
from services.dashboards.makers import MAKER_KEY, Maker, maker_caller
from services.dashboards.trial import try_feed
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r
from tests.test_prd300_app_fields_for_makers import REPORT, REPORT_INPUT, REPORT_OUTPUT, VISITS

PARAMS = {"property": "sites/1"}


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
def report(db, ws):
    """``(app, action)``: a connected app with one report, its schemas only in the row's metadata."""
    app = f.app_name()
    action = f"{app}_RUN_REPORT"
    f.cache_app(db, app)
    f.cache_action(db, app, action, tags=["readOnlyHint"],
                   metadata={"input_parameters": REPORT_INPUT, "output_parameters": REPORT_OUTPUT})
    f.connect(db, ws, app)
    db.commit()
    return app, action


@pytest.fixture
def executor(monkeypatch):
    fake = r.FakeExecutor(answer=r.result_of(REPORT))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    return fake


def _call(handler, db, ws, **params):
    owner = h.member(db, ws, "owner")
    return asyncio.run(handler(db, ws, {**params, "_driving_user_id": owner[1]}))


def _try(db, ws, report, shape=VISITS, params=PARAMS):
    return _call(handlers.try_dashboard_feed_tool, db, ws,
                 feed=r.orders_feed(*report, params=params, shape=shape))


def test_a_synced_rows_schemas_are_read_from_its_metadata_unless_it_has_its_own(db, report):
    row = db.query(ComposioActionCache).filter(ComposioActionCache.action_name == report[1]).one()
    assert (row.input_schema, row.output_schema) == (REPORT_INPUT, REPORT_OUTPUT)
    named = {"type": "object", "properties": {"id": {"type": "string"}}}
    own = ComposioActionCache(parameters=named, response_schema={"type": "object"},
                              action_metadata={"input_parameters": REPORT_INPUT, "output_parameters": REPORT_OUTPUT})
    assert (own.input_schema, own.output_schema) == (named, REPORT_OUTPUT)      # a bare object describes nothing
    assert ComposioActionCache(action_metadata=None).output_schema == {}


def test_the_sources_tool_lists_the_report_with_its_parameters_and_fields(db, ws, report):
    answer = _call(sources.list_dashboard_sources_tool, db, ws, app=report[0], search=report[1])

    (action,) = answer["app"]["actions"]
    assert (action["input"], action["output"]) == (input_listing(REPORT_INPUT), output_listing(REPORT_OUTPUT))
    assert answer["app"]["about_fields"] == sources.ABOUT_FIELDS


def test_the_reports_trial_shows_its_fields_names_and_no_value(db, ws, report, executor):
    answer = _try(db, ws, report)

    assert (answer["status"], answer["error"], answer["data_outline"]) == ("ok", None, {"value": "number"}), answer
    assert answer["answer_outline"]["rows"]["first"]["metricValues"]["first"] == {"value": "text"}
    assert "2026-12-01" not in json.dumps(answer) and "note" not in answer
    assert len(executor.calls) == 1


def test_a_misspelled_field_fails_the_trial_and_names_the_closest(db, ws, report, executor):
    answer = _try(db, ws, report, {**VISITS, "field": "/metricValue/0/value"})

    assert (answer["success"], answer["status"], answer["data_outline"]) == (True, "failed", None)
    assert 'Close to it: "/metricValues/0/value"' in answer["error"] and "2026-12-01" not in json.dumps(answer)


def test_a_parameter_the_report_needs_is_asked_for_before_any_call(db, ws, report, executor):
    answer = _try(db, ws, report, params={})

    assert answer["success"] is False and "property" in answer["error"]
    assert executor.calls == []


def test_a_parameter_with_a_default_is_never_asked_for(db, ws, report, executor):
    row = db.query(ComposioActionCache).filter(ComposioActionCache.action_name == report[1]).one()
    row.action_metadata = {**row.action_metadata,
                           "input_parameters": {**REPORT_INPUT, "required": ["property", "limit"]}}
    db.commit()

    assert _try(db, ws, report)["status"] == "ok" and len(executor.calls) == 1


@pytest.mark.parametrize("length", [1, 9])
def test_a_keys_note_never_tells_how_long_a_list_is(db, ws, report, monkeypatch, length):
    """A field read by its place in the answer's list is there or not by the list's length: a key is told neither."""
    rows = REPORT["rows"][:1] * length
    monkeypatch.setattr(feed_run, "default_executor", lambda: r.FakeExecutor(answer=r.result_of({"rows": rows})))
    feed = r.orders_feed(*report, params=PARAMS, shape={"kind": "value", "field": "/rows/5/metricValues/0/value"})
    key = maker_caller(ws, Maker(kind=MAKER_KEY, id="sdk:1"))

    async def work(act, *args):
        return act(db, *args)

    told = trial_said(asyncio.run(try_feed(key, feed, db_work=work)), feed)

    assert (told["status"], told["error"], told["note"]) == ("ok", None, None)


def test_a_key_or_an_agent_is_told_the_keys_of_its_own_shape_and_no_length():
    trial = {"status": "ok", "data": {"value": 12}, "outline": {"rows": {"list": 2, "first": {"value": "text"}}},
             "error": None, "took_ms": 1}
    feed = r.orders_feed("ACME", "ACME_RUN_REPORT", shape=VISITS)

    told = tried(handlers.outlined(trial, VISITS, None, OUTLINES), trial, feed)

    assert told["data_outline"] == {"keys": ["value"]} and told["about_outlines"] == OUTLINES
    assert told["answer_outline"] == {"rows": {"list": "…", "first": {"value": "text"}}}
