"""PRD-307 Wave 1 (§10.2): a workspace reset keeps its spending limit and what it spent; full deletion removes both.

``services.workspace_purge`` on the real database, where every table with a ``workspace_id`` is found and emptied. A
reset deletes the usage rows too, so adding the spend up again must never bring it down.
"""
from __future__ import annotations

from decimal import Decimal

import pytest
from sqlalchemy import text

from services import workspace_purge
from services.budgets import settings, store
from services.budgets.errors import BudgetExceededError
from services.budgets.settings import LimitChange
from tests import helpers_prd307 as h

LIMIT_TABLES = ("workspace_budgets", "workspace_budget_spend", "budget_alert_events", "budget_reservations")


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def ws(new_session, monkeypatch):
    """A workspace that spent $1 of its $1 a day in one real call, with its owners told and one call under way."""
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.start_again()
    made = h.make_workspace(new_session)
    h.set_limit(new_session, made, daily=1)
    h.call(h.manager(made, h.Provider()))
    s = new_session()
    store.reserve(s, made, Decimal(1), 600)
    s.commit()
    s.close()
    assert all(_rows(new_session, made, table) for table in LIMIT_TABLES)
    yield made
    h.drop_workspace(new_session, made)


def _rows(new_session, ws, table):
    return h.read(new_session, f"SELECT count(*) FROM {table} WHERE workspace_id = CAST(:ws AS uuid)", ws=str(ws))


def _reset(new_session, ws):
    s = new_session()
    workspace_purge.purge_built_artifacts(s, ws, wipe_s3=False)
    s.commit()
    s.close()
    h.start_again()


def test_a_reset_keeps_the_limit_the_spend_and_what_was_told_and_the_next_call_is_still_refused(new_session, ws):
    _reset(new_session, ws)
    assert _rows(new_session, ws, "workspace_budgets") == 1
    assert _rows(new_session, ws, "budget_alert_events") >= 1
    assert _rows(new_session, ws, "budget_reservations") == 0
    assert h.usage_rows(new_session, ws) == 0 and h.spent(new_session, ws) == 1
    provider = h.Provider()
    with pytest.raises(BudgetExceededError):
        h.call(h.manager(ws, provider))
    assert provider.calls == 0


def test_a_limit_changed_after_a_reset_still_counts_what_was_spent_before_it(new_session, ws):
    _reset(new_session, ws)
    s = new_session()
    saved = settings.save(s, ws, LimitChange(Decimal(4), None, True, None, None), None)
    s.close()
    assert saved["day"]["spent_usd"] == 1.0


def test_deleting_the_workspace_removes_all_of_it(new_session, ws, monkeypatch):
    s = new_session()
    s.execute(text("UPDATE workspaces SET deleted_at = now() WHERE id = CAST(:ws AS uuid)"), {"ws": str(ws)})
    s.commit()
    s.close()
    monkeypatch.setattr(workspace_purge, "_purge_external_stores", lambda *_a: True)
    result = workspace_purge.purge_workspace_sync(ws)
    assert result.workspace_row_deleted is True and result.failed_tables == []
    assert [_rows(new_session, ws, table) for table in LIMIT_TABLES] == [0, 0, 0, 0]
