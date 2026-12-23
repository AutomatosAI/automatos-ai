"""PRD-307 Wave 1 (§10.2, §10.3 items 3, 5, 9 and 10): saving a workspace's limits, and what its owners are told.

``services.budgets.settings`` on the real database, with calls through the real gate (``helpers_prd307``):

* a first limit counts what the workspace spent before it, and what other processes book while they learn of it;
* a save applies at once here; both limits empty removes the row, and work goes on; one audit record each time;
* the view carries the spend, the share used, the reset and the unpriced calls, of its own workspace only;
* owners and admins are told once for each share of a limit in a period, the highest when a call passes several, and
  again after a change that puts the spend back under a share.
"""
from __future__ import annotations

from decimal import Decimal

import pytest
from sqlalchemy import text

from services.budgets import notices, settings
from services.budgets.errors import BudgetExceededError
from services.budgets.settings import LimitChange
from tests import helpers_prd307 as h

PEOPLE = (7, 8)  # the workspace's owner and its admin


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def sent(monkeypatch):
    return h.notices_sent(monkeypatch, PEOPLE)


@pytest.fixture
def ws(new_session, monkeypatch, sent):
    h.known_price(monkeypatch)
    h.start_again()
    made = h.make_workspace(new_session)
    yield made
    h.drop_workspace(new_session, made)


def _usd(amount):
    return None if amount is None else Decimal(str(amount))


def _save(new_session, ws, *, daily=None, monthly=None, hard_stop=True, thresholds=None):
    s = new_session()
    try:
        return settings.save(s, ws, LimitChange(_usd(daily), _usd(monthly), hard_stop, None, thresholds), None)
    finally:
        s.close()


def _view(new_session, ws):
    s = new_session()
    try:
        return settings.view(s, ws)
    finally:
        s.close()


# ── saving ──────────────────────────────────────────────────────────────────

def test_a_first_limit_counts_what_was_spent_before_it_and_stops_the_next_call(new_session, ws):
    built = h.manager(ws, h.Provider())
    h.call(built)
    h.call(built)

    saved = _save(new_session, ws, daily=2, monthly=10)

    assert (saved["day"]["spent_usd"], saved["day"]["utilization_pct"]) == (2.0, 100.0)
    assert (saved["month"]["spent_usd"], saved["month"]["utilization_pct"]) == (2.0, 20.0)
    with pytest.raises(BudgetExceededError):  # though this process had just read that there is no limit
        h.call(built)


def test_what_another_process_books_before_it_sees_the_first_limit_is_added_up_later(new_session, ws):
    built = h.manager(ws, h.Provider())
    h.call(built)
    _save(new_session, ws, daily=3)
    s = new_session()  # another process, still sure there is no limit, writes a usage row and books nothing
    s.execute(text("INSERT INTO llm_usage (workspace_id, model_id, provider, tier, request_type, input_tokens, "
                   "output_tokens, total_tokens, input_cost, output_cost, total_cost, is_byok, status, created_at) "
                   "SELECT workspace_id, model_id, provider, tier, request_type, 0, 2000, 2000, 0, 2, 2, is_byok, "
                   "status, created_at FROM llm_usage WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": str(ws)})
    due = s.execute(text("UPDATE workspace_budgets SET recount_after = now() - interval '1 second' WHERE "
                         "workspace_id = CAST(:ws AS uuid) AND recount_after IS NOT NULL RETURNING 1"),
                    {"ws": str(ws)}).scalar()
    s.commit()
    s.close()
    assert due == 1
    with pytest.raises(BudgetExceededError, match=r"\$3\.00 is spent today"):
        h.call(built)


def test_raising_the_limit_lets_work_go_on_at_once_and_removing_it_leaves_no_row(new_session, ws):
    _save(new_session, ws, daily=1)
    built = h.manager(ws, h.Provider())
    h.call(built)
    with pytest.raises(BudgetExceededError):
        h.call(built)
    _save(new_session, ws, daily=2)
    h.call(built)
    with pytest.raises(BudgetExceededError):
        h.call(built)

    removed = _save(new_session, ws)

    assert (removed["daily_limit_usd"], removed["monthly_limit_usd"], removed["updated_at"]) == (None, None, None)
    assert removed["day"]["spent_usd"] == 2.0 and removed["day"]["utilization_pct"] is None
    h.call(built)
    assert h.read(new_session, "SELECT count(*) FROM workspace_budgets WHERE workspace_id = CAST(:ws AS uuid)",
                  ws=str(ws)) == 0


def test_every_change_leaves_one_audit_record_with_before_and_after(new_session, ws):
    _save(new_session, ws, daily=5)
    _save(new_session, ws, daily=5, monthly=60, hard_stop=False)
    s = new_session()
    records = s.execute(text("SELECT details FROM audit_logs WHERE workspace_id = CAST(:ws AS uuid) AND action = :a "
                             "ORDER BY created_at"), {"ws": str(ws), "a": settings.AUDIT_ACTION}).scalars().all()
    s.close()
    assert len(records) == 2
    assert records[0]["before"] is None and records[0]["after"]["daily_limit_usd"] == 5.0
    assert records[1]["before"]["hard_stop"] is True and records[1]["after"]["monthly_limit_usd"] == 60.0


def test_the_view_shows_a_workspace_its_own_limits_and_spend_only(new_session, ws):
    other = h.make_workspace(new_session, "prd307-other")
    try:
        _save(new_session, ws, daily=2, monthly=8)
        h.call(h.manager(ws, h.Provider()))
        mine, theirs = _view(new_session, ws), _view(new_session, other)
        assert mine["daily_limit_usd"] == 2.0 and mine["day"]["utilization_pct"] == 50.0
        assert mine["applies_within_seconds"] == 30 and mine["day"]["resets_at"] > mine["day"]["starts_at"]
        assert [alert["threshold_pct"] for alert in mine["recent_alerts"]] == [50]
        assert theirs["daily_limit_usd"] is None and theirs["day"]["spent_usd"] == 0 and theirs["recent_alerts"] == []
    finally:
        h.drop_workspace(new_session, other)


# ── what the owners and admins are told ─────────────────────────────────────

def _told(sent):
    """(title, status) of what one person was told, after every person was told the same."""
    by_person = {person: [(notice.title, notice.status) for notice in sent if notice.user_id == person]
                 for person in PEOPLE}
    assert by_person[7] == by_person[8]
    return by_person[7]


def test_owners_are_told_once_at_each_share_and_when_work_stops(new_session, ws, sent):
    _save(new_session, ws, daily=20)
    for cost in (10, 6, 3, 1):
        h.call(h.manager(ws, h.Provider(cost)))
    for _ in range(2):
        with pytest.raises(BudgetExceededError):
            h.call(h.manager(ws, h.Provider()))

    assert _told(sent) == [
        ("50% of the daily spending limit is used", notices.STATUS_NEAR),
        ("80% of the daily spending limit is used", notices.STATUS_NEAR),
        ("95% of the daily spending limit is used", notices.STATUS_NEAR),
        ("The daily spending limit is reached", notices.STATUS_REACHED),
    ]
    assert "has stopped" in sent[-1].message and "$20.00" in sent[-1].message
    assert {notice.event_type for notice in sent} == {notices.EVENT_TYPE}

    notices.forget_all()  # another process says nothing of what is told already
    with pytest.raises(BudgetExceededError):
        h.call(h.manager(ws, h.Provider()))
    assert len(_told(sent)) == 4


def test_a_call_that_passes_several_shares_sends_the_highest(new_session, ws, sent):
    _save(new_session, ws, daily=10, hard_stop=False)
    h.call(h.manager(ws, h.Provider(9)))
    assert [title for title, _ in _told(sent)] == ["80% of the daily spending limit is used"]
    h.call(h.manager(ws, h.Provider(2)))
    assert _told(sent)[-1][0] == "The daily spending limit is reached"
    assert "only warns: work goes on" in sent[-1].message and len(_told(sent)) == 2


def test_the_shares_a_raised_limit_puts_the_spend_under_are_told_again(new_session, ws, sent):
    _save(new_session, ws, daily=1)
    h.call(h.manager(ws, h.Provider()))
    _save(new_session, ws, daily=4)  # 25% now
    assert len(_told(sent)) == 1
    h.call(h.manager(ws, h.Provider()))
    assert _told(sent)[-1][0] == "50% of the daily spending limit is used" and len(_told(sent)) == 2


def test_the_shares_can_be_chosen(new_session, ws, sent):
    _save(new_session, ws, daily=10, thresholds=(30,))
    h.call(h.manager(ws, h.Provider(3)))
    h.call(h.manager(ws, h.Provider(3)))
    assert [title for title, _ in _told(sent)] == ["30% of the daily spending limit is used"]
