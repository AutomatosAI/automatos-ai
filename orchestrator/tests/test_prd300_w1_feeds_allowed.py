"""PRD-300 §5.5 (US-109): whether a workspace may have a feed, checked when a version is saved and before a run.

* A tool feed: a good one passes; refused, with its state and a sentence, when Composio is off on the install, the
  app is not connected (another workspace's connection never counts, nor a pending one), the action is denied, it
  is not in the action cache for that app, its name does not only read, or its parameters do not pass the action's
  cached input schema (one left out, one it does not take, one in the wrong form). A schema that cannot be read is
  let through. A time word is resolved before the schema reads it.
* A module feed: the module off, not installed, a type it does not declare, a ``where`` that does not fit.
* An automatos feed: an unknown read, a parameter it does not take, a value it does not allow.
* ``check_allowed`` raises ``FeedRefused`` naming the first feed with a problem.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). Nothing calls Composio: the
connections and the action cache are rows, and the deny list is read through its one seam.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from config import config
from services.dashboards.feeds import tool_allowed
from services.dashboards.feeds.allowed import check_allowed, feed_problem
from services.dashboards.feeds.errors import FeedRefused
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_page_versions as p
from tests import helpers_prd300_feeds as f

NOW = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)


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
def app(db):
    name = f.app_name()
    f.cache_app(db, name)
    return name


@pytest.fixture
def orders(db, ws, app):
    """The connected app's LIST_ORDERS action, with an input schema of two optional parameters."""
    f.connect(db, ws, app)
    action = f"{app}_LIST_ORDERS"
    f.cache_action(db, app, action, parameters=f.ORDERS_SCHEMA)
    return action


def _problem(db, ws, feed):
    problem = feed_problem(db, ws, feed)
    return (problem.status, problem.message) if problem is not None else None


# --------------------------------------------------------------------------- a tool feed


def test_a_good_tool_feed_has_no_problem(db, ws, app, orders):
    assert feed_problem(db, ws, f.tool_feed(app, orders, {"limit": 50})) is None
    check_allowed(db, ws, [f.tool_feed(app, orders)])


def test_a_tool_feed_is_unavailable_while_composio_is_off_on_the_install(db, ws, app, orders, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "false")

    assert _problem(db, ws, f.tool_feed(app, orders)) == (
        "unavailable", "Connected apps are switched off on this install, so the feed 'orders' cannot run. Use "
                       "core's numbers or a module's records instead.")


def test_an_app_the_workspace_has_not_connected_is_not_connected(db, ws, app):
    f.cache_action(db, app, f"{app}_LIST_ORDERS")

    assert _problem(db, ws, f.tool_feed(app, f"{app}_LIST_ORDERS")) == (
        "not_connected", "The feed 'orders' reads Test Shop, which this workspace has not connected. Connect Test Shop "
                         "in Tools, then save again.")


def test_a_pending_connection_is_not_connected(db, ws, app):
    f.connect(db, ws, app, status="pending")
    f.cache_action(db, app, f"{app}_LIST_ORDERS")

    assert _problem(db, ws, f.tool_feed(app, f"{app}_LIST_ORDERS"))[0] == "not_connected"


def test_a_workspace_never_counts_another_workspaces_connection(db, ws, app):
    other = h.workspace(db)
    f.connect(db, other, app)
    f.cache_action(db, app, f"{app}_LIST_ORDERS")

    assert feed_problem(db, other, f.tool_feed(app, f"{app}_LIST_ORDERS")) is None
    assert _problem(db, ws, f.tool_feed(app, f"{app}_LIST_ORDERS"))[0] == "not_connected"


def test_an_action_on_the_deny_list_is_refused(db, ws, app, orders, monkeypatch):
    f.deny(monkeypatch, orders.lower())

    assert _problem(db, ws, f.tool_feed(app, orders)) == (
        "failed", f"The feed 'orders' asks for {orders}, which is blocked in Automatos. Choose another action of "
                  "Test Shop.")


def test_an_action_the_cache_does_not_hold_for_that_app_is_refused(db, ws, app, orders):
    other = f.app_name()
    f.cache_app(db, other)
    f.cache_action(db, other, f"{app}_LIST_REFUNDS")  # the name is in the cache, under another app

    assert _problem(db, ws, f.tool_feed(app, f"{app}_LIST_REFUNDS")) == (
        "failed", f"The feed 'orders' asks for {app}_LIST_REFUNDS, which is not an action of Test Shop that "
                  "Automatos knows. Choose one of the actions the sources list gives for Test Shop.")


def test_an_action_whose_name_does_not_only_read_is_refused(db, ws, app, orders):
    action = f"{app}_GET_OR_CREATE_ORDER"
    f.cache_action(db, app, action)

    status, message = _problem(db, ws, f.tool_feed(app, action))

    assert status == "failed"
    assert message == (f"The feed 'orders' asks for an action that may not only read. {action} holds the word "
                       "create, so it may change or send something: a feed runs only an action that reads.")


def test_a_parameter_the_action_needs_and_the_feed_leaves_out_is_refused(db, ws, app):
    f.connect(db, ws, app)
    action = f"{app}_LIST_ORDERS"
    f.cache_action(db, app, action, parameters={**f.ORDERS_SCHEMA, "required": ["status"]})

    assert _problem(db, ws, f.tool_feed(app, action, {"limit": 50})) == (
        "failed", f"The feed 'orders' leaves out the parameter \"status\", which {action} needs. Add it, then save "
                  "again.")


def test_a_parameter_the_action_does_not_take_is_refused(db, ws, app):
    f.connect(db, ws, app)
    action = f"{app}_LIST_ORDERS"
    f.cache_action(db, app, action, parameters={**f.ORDERS_SCHEMA, "additionalProperties": False})

    assert _problem(db, ws, f.tool_feed(app, action, {"limit": 50, "colour": "red"})) == (
        "failed", f"The feed 'orders' gives {action} the parameter \"colour\", which it does not take.")


def test_a_parameter_in_a_form_the_action_does_not_take_is_refused(db, ws, app, orders):
    assert _problem(db, ws, f.tool_feed(app, orders, {"limit": "fifty"})) == (
        "failed", f"The feed 'orders' gives {orders} the parameter \"limit\" in a form it does not take. The sources "
                  "list gives the action's input.")


def test_a_time_word_is_resolved_before_the_schema_reads_it(db, ws, app, orders):
    feed = f.tool_feed(app, orders, {"created_at_min": {"time": "start_of_week", "offset_days": -7}})

    # As written the parameter is an object, which the schema's string refuses; resolved, it is a text.
    assert tool_allowed.tool_problem(db, ws, feed, now=NOW) is None


@pytest.mark.parametrize("schema", [{"type": 12}, {"properties": "none"}, ["not", "a", "schema"], "text"])
def test_a_schema_that_cannot_be_read_lets_the_feed_through(db, ws, app, schema):
    f.connect(db, ws, app)
    action = f"{app}_LIST_ORDERS"
    f.cache_action(db, app, action, parameters=schema)

    assert feed_problem(db, ws, f.tool_feed(app, action, {"limit": "anything"})) is None


def test_an_empty_cached_schema_takes_any_parameters(db, ws, app):
    f.connect(db, ws, app)
    f.cache_action(db, app, f"{app}_LIST_ORDERS", parameters={})

    assert feed_problem(db, ws, f.tool_feed(app, f"{app}_LIST_ORDERS", {"anything": 1})) is None


# --------------------------------------------------------------------------- a module feed


@pytest.fixture
def owner_pk(db, ws):
    return h.member(db, ws, "owner")[1]


def test_a_module_feed_on_a_type_the_module_declares_has_no_problem(db, ws, owner_pk):
    mid = p.install_on(db, ws, owner_pk)

    assert feed_problem(db, ws, f.module_feed(mid, where={"status": "open"})) is None


def test_a_module_that_is_not_on_in_the_workspace_is_unavailable(db, ws, owner_pk):
    mid = h.module_id()
    p.store_package(db, Actor(workspace_id=ws, user_id=owner_pk), mid)

    assert _problem(db, ws, f.module_feed(mid)) == (
        "unavailable", f"The feed 'incidents' reads the module {mid}, which is not on in this workspace. Switch it "
                       "on in Modules, then save again.")


def test_a_module_the_install_does_not_have_is_unavailable(db, ws):
    assert _problem(db, ws, f.module_feed(h.module_id()))[0] == "unavailable"


def test_a_module_on_in_another_workspace_is_not_on_here(db, ws, owner_pk):
    mid = p.install_on(db, ws, owner_pk)
    other = h.workspace(db)

    assert _problem(db, other, f.module_feed(mid))[0] == "unavailable"


def test_a_type_the_module_does_not_declare_is_refused(db, ws, owner_pk):
    mid = p.install_on(db, ws, owner_pk)

    assert _problem(db, ws, f.module_feed(mid, type_name="invoice")) == (
        "failed", f"The feed 'incidents' reads invoice records, and the module {mid} has no record type by that "
                  "name.")


@pytest.mark.parametrize("where", [{"status": "maybe"}, {"nothere": "x"}])
def test_a_where_that_does_not_fit_the_type_is_refused(db, ws, owner_pk, where):
    mid = p.install_on(db, ws, owner_pk)

    status, message = _problem(db, ws, f.module_feed(mid, where=where))

    assert status == "failed"
    assert message.startswith("The where of the feed 'incidents' does not fit Incident records. ")


# --------------------------------------------------------------------------- an automatos feed


def test_a_read_of_core_with_an_allowed_value_has_no_problem(db, ws):
    assert feed_problem(db, ws, f.automatos_feed("board.stats", {"period": "30d"})) is None
    assert feed_problem(db, ws, f.automatos_feed("needs_you")) is None


def test_an_unknown_read_is_refused_naming_the_reads(db, ws):
    assert _problem(db, ws, f.automatos_feed("board.statz")) == (
        "failed", "The feed 'board' names the read \"board.statz\", which is not one of core's reads: use one of "
                  "activity.stats, board.stats, needs_you, schedule, agent_reports, cost.tracker, "
                  "agent.performance, playbook.metrics or deliverables.recent.")


def test_a_parameter_the_read_does_not_take_is_refused(db, ws):
    assert _problem(db, ws, f.automatos_feed("board.stats", {"range": "7d"})) == (
        "failed", "The feed 'board' gives the read board.stats the parameter \"range\", which it does not take.")
    assert _problem(db, ws, f.automatos_feed("needs_you", {"period": "7d"})) == (
        "failed", "The feed 'board' gives the read needs_you the parameter \"period\", and that read takes none.")


def test_a_value_the_read_does_not_allow_is_refused(db, ws):
    assert _problem(db, ws, f.automatos_feed("cost.tracker", {"period": "2d"})) == (
        "failed", "The feed 'board' gives the read cost.tracker the period \"2d\": use one of 1d, 7d, 30d or 90d.")


# --------------------------------------------------------------------------- check_allowed


def test_check_allowed_names_the_first_feed_with_a_problem(db, ws, app, orders):
    good = f.tool_feed(app, orders, key="orders")
    unknown = f.automatos_feed("nothing", key="mystery")
    also_bad = f.automatos_feed("board.stats", {"period": "2d"}, key="later")

    with pytest.raises(FeedRefused) as refused:
        check_allowed(db, ws, [good, unknown, also_bad])

    assert refused.value.message.startswith("The feed 'mystery' names the read \"nothing\"")
    check_allowed(db, ws, [])
