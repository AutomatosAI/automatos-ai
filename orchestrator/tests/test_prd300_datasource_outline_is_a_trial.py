"""PRD-300 (since 23 Dec 2026): reading a telemetry datasource's outline asks the datasource now, so it is a trial.

* ``GET /api/dashboards/sources?datasource=<id>`` counts against the workspace's trials of the hour
  (``DASHBOARD_FEED_TRIES_PER_HOUR``, shared with ``POST /feeds/try``) and writes the "feed tried" audit row naming
  the datasource and that its outline was read. Past the limit it is 429 and the datasource is not asked.
* A server key reads it only with ``dashboards:write``; one with ``dashboards:read`` alone is 403 with a sentence,
  nothing is counted and the datasource is not asked. Its listing without ``datasource`` is unchanged.
* The datasource is named by its id: anything else, or anything longer than an id's written forms, is refused
  before anything is counted or asked, and the audit row names the id in its one written form.
* While live telemetry is off the read is refused as before, and nothing is counted.
* Auto's sources tool (``platform_list_dashboard_sources`` with ``datasource``) is admitted the same way, before the
  datasource is asked; a server key's turn without ``dashboards:write`` is told the sentence.

The routes run on real Postgres in a transaction rolled back at the end (``savepoint_session``); the datasource's
outline is a stand-in, so nothing is called.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from config import config
from core.auth.scopes import DASHBOARDS_READ, DASHBOARDS_WRITE
from modules.tools.discovery import dashboard_source_choices as choices
from modules.tools.discovery import handlers_dashboard_sources as tool
from modules.tools.discovery import handlers_dashboards as handlers
from services.dashboards import audit, feed_run
from services.dashboards.telemetry import datasources
from services.dashboards.trial import (
    DATASOURCE_ID_MAX, NOT_A_DATASOURCE_ID, OUTLINE_NEEDS_WRITE, OUTLINE_READ, TOO_MANY_TRIES,
)
from services.module_host.module_pages import PageProblem
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r
from tests.helpers_prd303_rooms import server_key

SOURCES = d.DASHBOARDS + "/sources"
TRY = d.DASHBOARDS + "/feeds/try"
CONNECTION = "22222222-2222-2222-2222-222222222222"
OUTLINE = {"connection_id": CONNECTION, "name": "Metrics", "engine": "prometheus", "metric_names": ["up"],
           "label_keys": ["job"], "supported_shapes": ["value"], "values_hidden": True}
TRIED = {"kind": "datasource", "connection_id": CONNECTION, "read": OUTLINE_READ}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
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
def client_for(db):
    return d.client_factory(db)


@pytest.fixture
def asked(monkeypatch):
    """The datasource's outline as a stand-in; the ids it was asked for, in order."""
    calls = []

    def outline(db, workspace_id, datasource_id):
        calls.append(datasource_id)
        return dict(OUTLINE)

    monkeypatch.setattr(datasources, "datasource_metadata_sync", outline)
    return calls


def _tried(db, ws):
    return [row[3] for row in d.audit_rows(db, ws) if row[0] == audit.FEED_TRIED]


def _outline(client):
    return client.get(SOURCES, params={"datasource": CONNECTION})


# --------------------------------------------------------------------------- the route


def test_reading_a_datasources_outline_counts_as_a_trial_with_its_audit_row(db, ws, owner, client_for, asked):
    answer = _outline(client_for(owner[0]))

    assert answer.status_code == 200, answer.text
    assert answer.json()["datasource"] == OUTLINE
    assert asked == [CONNECTION]
    assert _tried(db, ws) == [TRIED]


def test_outline_reads_past_the_hours_trials_are_429_and_the_datasource_is_not_asked(db, ws, owner, client_for,
                                                                                     asked, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 2)
    manager = client_for(owner[0])

    answers = [_outline(manager) for _ in range(3)]

    assert [answer.status_code for answer in answers] == [200, 200, 429]
    assert answers[2].json()["detail"] == TOO_MANY_TRIES.format(limit=2)
    assert asked == [CONNECTION, CONNECTION] and len(_tried(db, ws)) == 2


def test_outline_reads_and_feed_trials_share_the_hours_trials(db, ws, owner, client_for, asked, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 1)
    fake = r.FakeExecutor(answer=r.result_of(r.ORDERS))
    monkeypatch.setattr(feed_run, "default_executor", lambda: fake)
    manager = client_for(owner[0])

    first = _outline(manager)
    trial = manager.post(TRY, json={"feed": r.orders_feed(*r.shop(db, ws))})

    assert (first.status_code, trial.status_code) == (200, 429)
    assert fake.calls == []


def test_a_key_with_dashboards_read_alone_may_not_read_an_outline(db, ws, client_for, asked):
    key = server_key(db, ws, (DASHBOARDS_READ,))
    client = client_for(key, key_scopes=(DASHBOARDS_READ,))

    refused, listing = _outline(client), client.get(SOURCES)

    assert (refused.status_code, refused.json()["detail"]) == (403, OUTLINE_NEEDS_WRITE)
    assert listing.status_code == 200, listing.text
    assert asked == [] and _tried(db, ws) == []


def test_a_key_with_dashboards_write_reads_an_outline_as_a_trial(db, ws, client_for, asked):
    key = server_key(db, ws, (DASHBOARDS_READ, DASHBOARDS_WRITE))

    answer = _outline(client_for(key, key_scopes=(DASHBOARDS_READ, DASHBOARDS_WRITE)))

    assert answer.status_code == 200, answer.text
    (tried,) = _tried(db, ws)
    assert asked == [CONNECTION] and {k: v for k, v in tried.items() if k != "maker"} == TRIED
    assert tried["maker"]["kind"] == "api_key"


def test_a_key_of_another_workspace_holding_write_is_not_taken_for_this_ones(db, ws, client_for, asked):
    theirs = server_key(db, h.workspace(db), (DASHBOARDS_READ, DASHBOARDS_WRITE))
    key = server_key(db, ws, (DASHBOARDS_READ,))
    borrowed = replace(key, api_key_id=theirs.api_key_id)

    answer = _outline(client_for(borrowed, key_scopes=(DASHBOARDS_READ,)))

    assert answer.status_code == 403
    assert asked == [] and _tried(db, ws) == []


@pytest.mark.parametrize("named", ["not-an-id", "1" * 40])
def test_a_datasource_not_named_by_its_id_is_refused_before_anything_is_counted(db, ws, owner, client_for, asked,
                                                                                 named):
    answer = client_for(owner[0]).get(SOURCES, params={"datasource": named})

    assert (answer.status_code, answer.json()["detail"]) == (422, NOT_A_DATASOURCE_ID)
    assert asked == [] and _tried(db, ws) == []


def test_a_datasource_longer_than_an_id_is_refused_by_the_route(db, ws, owner, client_for, asked):
    answer = client_for(owner[0]).get(SOURCES, params={"datasource": CONNECTION + "x" * DATASOURCE_ID_MAX})

    assert answer.status_code == 422
    assert asked == [] and _tried(db, ws) == []


def test_the_audit_row_names_the_datasource_in_its_one_written_form(db, ws, owner, client_for, asked):
    answer = client_for(owner[0]).get(SOURCES, params={"datasource": f"  {CONNECTION.upper()} "})

    assert answer.status_code == 200, answer.text
    assert _tried(db, ws) == [TRIED]


def test_while_telemetry_is_off_an_outline_read_counts_nothing(db, ws, owner, client_for, asked, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)

    answer = _outline(client_for(owner[0]))

    assert answer.status_code == 422
    assert asked == [] and _tried(db, ws) == []


# --------------------------------------------------------------------------- Auto's sources tool


@pytest.fixture
def on_the_tool(monkeypatch):
    """The tool's caller is an owner; what was admitted and asked, in order."""
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr(handlers, "role_of_user", lambda db, ws, user_id, super_admin: "owner")
    order = []
    monkeypatch.setattr(tool, "outline_read_admitted",
                        lambda db, caller, datasource: order.append(("admitted", datasource)))
    monkeypatch.setattr(datasources, "datasource_metadata_sync",
                        lambda db, ws, datasource: order.append(("asked", datasource)) or dict(OUTLINE))
    return order


def _tool_outline():
    params = {"_driving_user_id": 1, "datasource": CONNECTION}
    return asyncio.run(tool.list_dashboard_sources_tool(MagicMock(), uuid.UUID(int=7), params))


def test_the_tool_admits_an_outline_read_as_a_trial_before_the_datasource_is_asked(on_the_tool):
    answer = _tool_outline()

    assert answer["success"] is True
    assert on_the_tool == [("admitted", CONNECTION), ("asked", CONNECTION)]


def test_the_tool_past_the_hours_trials_does_not_ask_the_datasource(on_the_tool, monkeypatch):
    def refused(db, caller, datasource):
        raise PageProblem(429, "past the hour's trials")

    monkeypatch.setattr(tool, "outline_read_admitted", refused)

    assert _tool_outline() == {"success": False, "error": "past the hour's trials"}
    assert on_the_tool == []


def test_the_tool_refuses_a_datasource_not_named_by_its_id_before_it_is_admitted(on_the_tool):
    params = {"_driving_user_id": 1, "datasource": "x" * (DATASOURCE_ID_MAX + 1)}

    answer = asyncio.run(tool.list_dashboard_sources_tool(MagicMock(), uuid.UUID(int=7), params))

    assert answer == {"success": False, "error": NOT_A_DATASOURCE_ID} and on_the_tool == []


@pytest.mark.parametrize("scopes, admitted", [
    (frozenset({DASHBOARDS_READ}), False), (frozenset({DASHBOARDS_READ, DASHBOARDS_WRITE}), True)])
def test_a_server_keys_turn_reads_an_outline_only_with_dashboards_write(on_the_tool, monkeypatch, scopes, admitted):
    monkeypatch.setattr(choices, "server_key_turn", lambda: True)
    monkeypatch.setattr(choices, "server_key_scopes", lambda: scopes)

    answer = _tool_outline()

    if admitted:
        assert answer["success"] is True and on_the_tool[0] == ("admitted", CONNECTION)
    else:
        assert answer == {"success": False, "error": OUTLINE_NEEDS_WRITE} and on_the_tool == []
