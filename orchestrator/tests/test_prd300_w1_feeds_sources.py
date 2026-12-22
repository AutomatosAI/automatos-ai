"""PRD-300 §5.9, §5.10 (US-112, the listing): what a dashboard can read.

* For a manager: core's eight reads, the module on in the workspace with its record types (names and types, never
  a value), the connected apps each with how many actions a feed may run, and tool feeds available.
* A viewer is listed core's six reads that are not a manager's.
* An app's actions hold only the reads off the deny list (an action the provider marks as a change, or whose name
  does not begin with a read word, is neither listed nor counted), in name order, at most ``ACTIONS_MAX``, each with its
  parameters, the paths of what it answers and its description cut at 300 characters.
* Another workspace's apps are never listed, and asking for an app the workspace has not connected is refused.
* With Composio off on the install, ``tools`` says so in a sentence.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Nothing calls Composio.
"""
from __future__ import annotations

import pytest

from config import config
from services.dashboards.feeds import sources
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.sources import list_sources
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd300_feeds as f

ALL_READS = ["activity.stats", "board.stats", "needs_you", "schedule", "agent_reports", "cost.tracker",
             "agent.performance", "playbook.metrics", "deliverables.recent"]
INCIDENT_FIELDS = [{"name": "summary", "label": "Summary", "type": "text"},
                   {"name": "severity", "label": "Severity", "type": "choice"},
                   {"name": "status", "label": "Status", "type": "choice"}]


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def shop(db, ws, monkeypatch):
    """A connected app with five cached actions: two reads, a change, a download and a denied read."""
    app = f.app_name()
    f.cache_app(db, app, "Test Shop")
    f.connect(db, ws, app)
    f.cache_action(db, app, f"{app}_LIST_ORDERS", parameters=f.ORDERS_SCHEMA, response_schema=f.ORDERS_OUTPUT,
                   description="Lists orders. " + "x" * 400)
    f.cache_action(db, app, f"{app}_GET_ORDER", parameters={"type": "object"})
    f.cache_action(db, app, f"{app}_CREATE_ORDER")
    f.cache_action(db, app, f"{app}_DOWNLOAD_INVOICE")
    f.cache_action(db, app, f"{app}_GET_PAYOUTS")
    f.deny(monkeypatch, f"{app}_GET_PAYOUTS")
    return app


def test_a_manager_is_listed_every_read_the_module_on_here_and_the_connected_apps(db, ws, shop):
    owner_pk = h.member(db, ws, "owner")[1]
    mid = p.install_on(db, ws, owner_pk)

    answer = list_sources(db, ws, "owner")

    assert list(answer) == ["automatos", "modules", "apps", "tools", "app"]
    assert [read["read"] for read in answer["automatos"]] == ALL_READS
    board = answer["automatos"][1]
    assert sorted(board) == ["label", "outline", "params", "read"]
    assert board["params"] == {"period": ["1d", "7d", "30d", "90d"]}
    assert answer["modules"] == [{"module": mid, "label": "Example",
                                  "types": [{"type": "incident", "label": "Incident", "fields": INCIDENT_FIELDS}]}]
    assert answer["apps"] == [{"app": shop, "label": "Test Shop", "read_actions": 2}]
    assert answer["tools"] == {"available": True, "reason": None}
    assert answer["app"] is None


def test_a_viewer_is_listed_core_reads_but_not_the_kpi_reads(db, ws):
    answer = list_sources(db, ws, "viewer")
    assert [read["read"] for read in answer["automatos"]] == ALL_READS[:5] + ["deliverables.recent"]


def test_no_role_is_listed_no_read_and_no_module(db, ws):
    owner_pk = h.member(db, ws, "owner")[1]
    p.install_on(db, ws, owner_pk)

    answer = list_sources(db, ws, None)

    assert (answer["automatos"], answer["modules"]) == ([], [])


def test_a_module_that_is_off_is_not_listed(db, ws):
    owner_pk = h.member(db, ws, "owner")[1]
    p.store_package(db, Actor(workspace_id=ws, user_id=owner_pk), h.module_id())

    assert list_sources(db, ws, "owner")["modules"] == []


def test_an_apps_actions_hold_only_its_reads_off_the_deny_list_with_what_each_takes_and_answers(db, ws, shop):
    answer = list_sources(db, ws, "owner", app=shop.lower())

    listed = answer["app"]
    assert (listed["app"], listed["label"]) == (shop, "Test Shop")
    assert [action["action"] for action in listed["actions"]] == [f"{shop}_GET_ORDER", f"{shop}_LIST_ORDERS"]
    orders = listed["actions"][1]
    assert sorted(orders) == ["action", "input", "label", "output", "what"]
    assert orders["input"] == {"limit": {"type": "number"}, "created_at_min": {"type": "text"}}
    assert orders["output"] == {"rows": {"/orders": {}}}          # the schema does not say what an order holds
    assert orders["what"] == ("Lists orders. " + "x" * 400)[:300] and len(orders["what"]) == 300
    assert listed["actions"][0]["output"] == {}


def test_an_action_marked_as_a_change_or_whose_read_word_is_not_first_is_neither_listed_nor_counted(db, ws, shop):
    f.cache_action(db, shop, f"{shop}_LIST_REFUNDS", tags=["readOnlyHint", "updateHint"])
    f.cache_action(db, shop, f"{shop}_ORDERS_LIST")
    f.cache_action(db, shop, f"{shop}_LIST_PRODUCTS", tags=["readOnlyHint", "important"])

    answer = list_sources(db, ws, "owner", app=shop)

    assert answer["apps"] == [{"app": shop, "label": "Test Shop", "read_actions": 3}]
    assert [action["action"] for action in answer["app"]["actions"]] == [
        f"{shop}_GET_ORDER", f"{shop}_LIST_ORDERS", f"{shop}_LIST_PRODUCTS"]

def test_an_apps_actions_stop_at_the_cap_in_name_order(db, ws, shop, monkeypatch):
    monkeypatch.setattr(sources, "ACTIONS_MAX", 1)

    actions = list_sources(db, ws, "owner", app=shop)["app"]["actions"]

    assert [action["action"] for action in actions] == [f"{shop}_GET_ORDER"]


def test_another_workspaces_apps_are_never_listed_nor_its_actions(db, ws, shop):
    other = h.workspace(db)

    answer = list_sources(db, other, "owner")

    assert answer["apps"] == []
    with pytest.raises(FeedRefused) as refused:
        list_sources(db, other, "owner", app=shop)
    assert refused.value.message == ("Test Shop is not connected in this workspace. Connect it in Tools, then ask "
                                     "for its actions again.")


def test_with_composio_off_tools_say_so(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")

    assert sources.tools_state() == {
        "available": False,
        "reason": "Connected apps are switched off on this install, so a dashboard can show core's numbers and "
                  "modules' records, and no feed from a connected app."}
