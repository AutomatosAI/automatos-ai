"""PRD-300 §5.7, §5.9 (review R1-03, R1-08): a limit is counted under a per-workspace lock.

* A trial takes the workspace's trial lock before it counts the last hour's trials, so a second trial at the same
  moment waits for the first one's audit row and counts it.
* A save with tool feeds takes the workspace's tool-feed lock before it counts the other dashboards' tool feeds.
* A save with no tool feed takes no lock.
* The lock is a real Postgres transaction lock on the workspace, and taking it twice in one transaction is fine.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``). The order is recorded by wrapping the
two seams each check calls.
"""
from __future__ import annotations

import pytest

from config import config
from services.dashboards import checks, locks, trial
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

BOARD = {"source": {"kind": "automatos", "read": "board.stats"}, "shape": dict(f.TOTAL_TASKS)}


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


def _recording(monkeypatch, module, counter_name):
    """Wrap ``module``'s lock and its counter so each call is recorded, in order, and still runs."""
    order = []
    real_hold, real_count = module.hold_workspace, getattr(module, counter_name)

    def hold(db, namespace, workspace_id):
        order.append(("lock", namespace, str(workspace_id)))
        return real_hold(db, namespace, workspace_id)

    def count(*args, **kwargs):
        order.append(("count",))
        return real_count(*args, **kwargs)

    monkeypatch.setattr(module, "hold_workspace", hold)
    monkeypatch.setattr(module, counter_name, count)
    return order


def test_a_trial_takes_the_workspaces_trial_lock_before_it_counts(db, ws, monkeypatch):
    order = _recording(monkeypatch, trial, "acts_since")
    caller = r.caller_of(ws, h.member(db, ws, "owner")[1])

    trial.admit_trial(db, caller, BOARD)

    assert order == [("lock", locks.TRIALS_LOCK_NAMESPACE, str(ws)), ("count",)]


def test_a_save_with_a_tool_feed_takes_the_tool_feed_lock_before_it_counts(db, ws, monkeypatch):
    order = _recording(monkeypatch, checks, "shown_tool_feeds_elsewhere")

    checks.check_tool_feed_limit(db, ws, d.NO_SUCH_ID, [f.tool_feed("SHOP", "SHOP_LIST_ORDERS")])

    assert order == [("lock", locks.TOOL_FEEDS_LOCK_NAMESPACE, str(ws)), ("count",)]


def test_a_save_with_no_tool_feed_takes_no_lock(db, ws, monkeypatch):
    order = _recording(monkeypatch, checks, "shown_tool_feeds_elsewhere")

    checks.check_tool_feed_limit(db, ws, d.NO_SUCH_ID, [f.automatos_feed()])

    assert order == []


def test_the_lock_is_a_postgres_transaction_lock_that_can_be_taken_again_in_one_transaction(db, ws):
    locks.hold_workspace(db, locks.TRIALS_LOCK_NAMESPACE, ws)
    locks.hold_workspace(db, locks.TRIALS_LOCK_NAMESPACE, ws)
    locks.hold_workspace(db, locks.TOOL_FEEDS_LOCK_NAMESPACE, ws)
