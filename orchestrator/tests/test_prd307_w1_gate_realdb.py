"""PRD-307 Wave 1 (§10.3, §10.5): the gate in front of every model call, and the ledger write that settles it.

Through the real ``LLMManager`` on the real database, with only the model stood in for (``helpers_prd307``):

* at a daily or a monthly limit the next call is refused before the model is asked, on the workspace's own key and on
  the install's, with a sentence naming the limit, the spend, the reset and where to change it;
* a limit that only warns never stops a call;
* ten calls at once pass the limit by at most one call;
* a call refused only for what calls under way may cost waits for them, a bounded time, and starts no hold;
* a reservation is given back when a call fails, never starts, or is cancelled, also while the gate still runs; one
  that leaks stops counting after its time; a long call's is renewed;
* the cost is booked in the usage row's own transaction: when that fails, the reservation stays;
* a new UTC day and month start at nothing;
* when the limit cannot be read, the workspace's own choice decides, or the install's when nothing is known yet;
* a workspace with no limit makes no query for it once that is known, and never sees another's limit.
"""
from __future__ import annotations

import asyncio
import time
from datetime import timedelta
from decimal import Decimal

import pytest
from sqlalchemy import text

from config import config
from core import best_effort
from services.budgets import holds, known, periods, reservation, store, waiting
from services.budgets.errors import BudgetCheckUnavailableError, BudgetExceededError
from tests import helpers_prd307 as h


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def ws(new_session, monkeypatch):
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.start_again()
    made = h.make_workspace(new_session)
    yield made
    h.drop_workspace(new_session, made)


# ── at the limit ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("own_key, edition", [(True, "saas"), (False, "local")])
def test_at_the_daily_limit_the_next_call_is_refused_and_the_model_is_not_asked(new_session, ws, monkeypatch, own_key,
                                                                                edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    h.set_limit(new_session, ws, daily=2)
    provider = h.Provider()
    built = h.manager(ws, provider, own_key=own_key)
    h.call(built)
    h.call(built)

    with pytest.raises(BudgetExceededError) as refused:
        h.call(built)

    said = str(refused.value)
    assert (refused.value.error_code, refused.value.status_code) == ("budget_exceeded", 402)
    assert "daily spending limit of $2.00 is reached: $2.00 is spent today" in said
    assert "It resets on" in said and "00:00 UTC" in said and "Settings → Limits" in said
    assert provider.calls == 2 and h.usage_rows(new_session, ws) == 2
    assert h.spent(new_session, ws) == 2 and h.reservations(new_session, ws) == 0


def test_the_monthly_limit_stops_a_call_too_and_is_named(new_session, ws):
    h.set_limit(new_session, ws, daily=50, monthly=1)
    built = h.manager(ws, h.Provider())
    h.call(built)
    with pytest.raises(BudgetExceededError, match=r"monthly spending limit of \$1\.00 is reached"):
        h.call(built)


def test_a_synchronous_call_is_stopped_the_same(new_session, ws):
    h.set_limit(new_session, ws, daily=1)
    provider = h.Provider()
    built = h.manager(ws, provider)
    built.generate_response_sync(h.MESSAGES)
    assert h.spent(new_session, ws) == 1 and h.reservations(new_session, ws) == 0
    with pytest.raises(BudgetExceededError):
        built.generate_response_sync(h.MESSAGES)
    assert provider.calls == 1


def test_a_limit_that_only_warns_never_stops_a_call_and_still_counts(new_session, ws):
    h.set_limit(new_session, ws, daily=1, hard_stop=False)
    provider = h.Provider()
    built = h.manager(ws, provider)
    for _ in range(4):
        h.call(built)
    assert provider.calls == 4 and h.spent(new_session, ws) == 4 and h.reservations(new_session, ws) == 0


# ── ten at once ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("before, limit, admitted", [(0, 5, 5), (Decimal("4.5"), 5, 1), (0, Decimal("0.5"), 1)])
def test_ten_calls_at_once_pass_the_limit_by_at_most_one_call(new_session, ws, before, limit, admitted):
    h.set_limit(new_session, ws, daily=limit)
    if before:
        s = new_session()
        store.add_spend(s, ws, store.database_now(s), before, 0)
        s.commit()
        s.close()
    provider = h.Provider(seconds=0.5)

    async def ten():
        return await asyncio.gather(*(h.manager(ws, provider).generate_response(h.MESSAGES) for _ in range(10)),
                                    return_exceptions=True)

    answers = asyncio.run(ten())
    assert best_effort.drain(h.SETTLED_SECONDS)

    refused = [answer for answer in answers if isinstance(answer, BudgetExceededError)]
    assert (len(refused), provider.calls) == (10 - admitted, admitted), answers
    assert h.spent(new_session, ws) == before + admitted
    assert h.spent(new_session, ws) - limit < 1 and h.reservations(new_session, ws) == 0


# ── only the calls under way are in the way ─────────────────────────────────

@pytest.fixture
def a_call_under_way(new_session, ws):
    """$0.40 of a $1 limit is spent and a call under way holds the rest. ``end()`` settles it at nothing."""
    h.set_limit(new_session, ws, daily=1)
    s = new_session()
    store.add_spend(s, ws, store.database_now(s), Decimal("0.4"), 0)
    held = store.reserve(s, ws, Decimal("1"), reservation.RESERVATION_TTL_SECONDS)
    s.commit()

    def end():
        store.release(s, ws, held)
        s.commit()

    yield end
    s.close()


def test_ten_cheap_calls_at_once_take_turns_and_none_is_refused(new_session, ws, monkeypatch):
    """Each reserves the whole limit and costs a twentieth of it."""
    monkeypatch.setattr(waiting, "ASK_AGAIN_SECONDS", 0.05)
    h.set_limit(new_session, ws, daily=1)
    provider = h.Provider(cost=0.05)

    async def ten():
        return await asyncio.gather(*(h.manager(ws, provider).generate_response(h.MESSAGES) for _ in range(10)))

    asyncio.run(ten())
    assert best_effort.drain(h.SETTLED_SECONDS)
    assert (provider.calls, h.spent(new_session, ws)) == (10, Decimal("0.5"))


def test_a_call_waits_off_the_loop_and_holds_nothing_until_the_others_end(new_session, ws, a_call_under_way,
                                                                         monkeypatch):
    monkeypatch.setattr(waiting, "ASK_AGAIN_SECONDS", 0.05)
    provider = h.Provider(cost=0.1)

    async def waits_then_goes():
        waiter = asyncio.create_task(h.manager(ws, provider).generate_response(h.MESSAGES))
        for _ in range(10):  # the loop turns meanwhile
            await asyncio.sleep(0.05)
        assert not waiter.done() and provider.calls == 0
        s = new_session()
        s.execute(text("SET LOCAL lock_timeout = '2s'"))  # the row is free: a wait that held it would refuse this
        assert store.read_budget(s, ws, lock=True) is not None
        s.close()
        a_call_under_way()
        await waiter

    asyncio.run(waits_then_goes())
    assert provider.calls == 1


@pytest.mark.usefixtures("a_call_under_way")
def test_a_call_that_still_does_not_fit_after_its_wait_is_refused(ws, monkeypatch):
    monkeypatch.setattr(waiting, "WAIT_FOR_CALLS_SECONDS", 0.2)
    monkeypatch.setattr(waiting, "ASK_AGAIN_SECONDS", 0.05)
    provider = h.Provider()
    with pytest.raises(BudgetExceededError, match="is nearly used"):
        h.call(h.manager(ws, provider))
    with pytest.raises(BudgetExceededError, match="is nearly used"):
        h.manager(ws, provider).generate_response_sync(h.MESSAGES)
    assert provider.calls == 0


@pytest.mark.usefixtures("a_call_under_way")
def test_calls_under_way_hold_no_work_that_is_about_to_start(new_session, ws):
    s = new_session()
    assert holds.limit_reached(s, ws) is None and holds.why_not_start(ws, "a ticket") is None
    assert "is nearly used" in holds.stop_reason(s, ws), "held work stays held until the gate would let it through"
    s.close()


# ── the reservation ─────────────────────────────────────────────────────────

def test_a_call_that_fails_gives_its_reservation_back(new_session, ws):
    h.set_limit(new_session, ws, daily=1)
    with pytest.raises(RuntimeError):
        h.call(h.manager(ws, h.Provider(fails=RuntimeError("upstream connect error"))))
    assert h.reservations(new_session, ws) == 0 and h.spent(new_session, ws) == 0
    h.call(h.manager(ws, h.Provider()))  # the limit is whole again


def test_a_call_that_stops_between_the_gate_and_the_model_gives_it_back(new_session, ws, monkeypatch):
    h.set_limit(new_session, ws, daily=1)

    async def _broken(*_a, **_k):
        raise RuntimeError("the tools could not be read")

    monkeypatch.setattr("core.llm.tool_use.tools_for_the_call", _broken)
    with pytest.raises(RuntimeError):
        h.call(h.manager(ws, h.Provider()))
    assert h.usage_rows(new_session, ws) == 0 and h.reservations(new_session, ws) == 0


def test_a_cancelled_call_gives_its_reservation_back(new_session, ws):
    h.set_limit(new_session, ws, daily=1)
    provider = h.Provider(seconds=30)

    async def cancel_it():
        task = asyncio.create_task(h.manager(ws, provider).generate_response(h.MESSAGES))
        while not provider.calls:
            await asyncio.sleep(0.01)
        assert h.reservations(new_session, ws) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_it())
    assert best_effort.drain(h.SETTLED_SECONDS)
    assert h.reservations(new_session, ws) == 0


def test_a_call_cancelled_while_the_gate_still_writes_gives_it_back(new_session, ws):
    """The gate runs on a thread, so its reservation can be made after the call is over."""
    h.set_limit(new_session, ws, daily=1)
    with reservation.holding(h.MESSAGES, None) as hold:
        pass
    s = new_session()
    late = store.reserve(s, ws, Decimal("1"), reservation.RESERVATION_TTL_SECONDS)
    s.commit()
    s.close()
    hold.hold(ws, late)
    assert h.reservations(new_session, ws) == 0


def test_a_leaked_reservation_counts_until_its_time_is_over(new_session, ws, monkeypatch):
    monkeypatch.setattr(waiting, "WAIT_FOR_CALLS_SECONDS", 0.1)
    monkeypatch.setattr(waiting, "ASK_AGAIN_SECONDS", 0.05)
    h.set_limit(new_session, ws, daily=1)
    s = new_session()
    store.reserve(s, ws, Decimal("1"), reservation.RESERVATION_TTL_SECONDS)
    s.commit()
    with pytest.raises(BudgetExceededError, match="is nearly used"):
        h.call(h.manager(ws, h.Provider()))

    s.execute(text("UPDATE budget_reservations SET expires_at = now() - interval '1 second' "
                   "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": str(ws)})
    s.commit()
    s.close()
    h.call(h.manager(ws, h.Provider()))
    assert h.reservations(new_session, ws) == 0, "the next call removed it"


def test_a_long_calls_reservation_is_renewed_while_it_runs(new_session, ws, monkeypatch):
    monkeypatch.setattr(reservation, "RENEW_EVERY_SECONDS", 0.05)
    s = new_session()
    made = store.reserve(s, ws, Decimal("1"), 1)
    s.commit()
    s.close()
    left = ("SELECT EXTRACT(EPOCH FROM expires_at - clock_timestamp()) FROM budget_reservations "
            "WHERE workspace_id = CAST(:ws AS uuid)")
    with reservation.holding(h.MESSAGES, None) as hold:
        hold.hold(ws, made)
        until = time.monotonic() + h.SETTLED_SECONDS
        while h.read(new_session, left, ws=str(ws)) < 200 and time.monotonic() < until:
            time.sleep(0.05)
        assert h.read(new_session, left, ws=str(ws)) > 200
    assert h.reservations(new_session, ws) == 0


# ── the ledger's write settles it ───────────────────────────────────────────

def test_a_ledger_write_that_fails_leaves_the_reservation_and_books_nothing(new_session, ws, monkeypatch):
    """The usage row, the spend and the reservation change together or not at all."""
    from services.budgets import settle as settling

    h.set_limit(new_session, ws, daily=5)
    real = settling.settle

    def _then_fails(*args, **kwargs):
        real(*args, **kwargs)
        raise RuntimeError("the database went away before the commit")

    monkeypatch.setattr(settling, "settle", _then_fails)
    h.call(h.manager(ws, h.Provider()))
    assert (h.usage_rows(new_session, ws), h.spent(new_session, ws), h.reservations(new_session, ws)) == (0, 0, 1)


def test_a_spend_that_cannot_be_booked_keeps_the_usage_row_and_is_added_up_later(new_session, ws, monkeypatch):
    h.set_limit(new_session, ws, daily=5)
    built = h.manager(ws, h.Provider())
    h.call(built)

    def _broken(*_a, **_k):
        raise RuntimeError("no such row")

    monkeypatch.setattr(store, "add_spend", _broken)
    h.call(built)
    monkeypatch.undo()
    assert h.usage_rows(new_session, ws) == 2 and h.spent(new_session, ws) == 1
    s = new_session()
    due = s.execute(text("UPDATE workspace_budgets SET recount_after = now() - interval '1 second' WHERE "
                         "workspace_id = CAST(:ws AS uuid) AND recount_after IS NOT NULL RETURNING 1"),
                    {"ws": str(ws)}).scalar()
    s.commit()
    s.close()
    assert due == 1, "it is marked to be added up again"
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.call(built)
    assert h.spent(new_session, ws) == 3, "all three calls, from the ledger"


def test_a_call_with_no_known_price_is_counted_and_costs_nothing(new_session, ws, monkeypatch):
    h.set_limit(new_session, ws, daily=1)
    h.known_price(monkeypatch, h.NO_PRICE)
    built = h.manager(ws, h.Provider())
    h.call(built)
    h.call(built)
    unpriced = h.read(new_session, "SELECT unpriced_calls_count FROM workspace_budget_spend WHERE workspace_id = "
                                   "CAST(:ws AS uuid) AND period_kind = 'month'", ws=str(ws))
    assert unpriced == 2 and h.spent(new_session, ws) == 0


# ── a new day, a new month ──────────────────────────────────────────────────

@pytest.mark.parametrize("limit, later", [({"daily": 1}, timedelta(days=1)), ({"monthly": 1}, timedelta(days=32))])
def test_a_new_period_starts_at_nothing(new_session, ws, monkeypatch, limit, later):
    h.set_limit(new_session, ws, **limit)
    built = h.manager(ws, h.Provider())
    h.call(built)
    with pytest.raises(BudgetExceededError):
        h.call(built)

    monkeypatch.setattr(store, "periods_at", lambda at: periods.periods_at(at + later))
    h.call(built)
    with pytest.raises(BudgetExceededError):
        h.call(built)
    assert h.spent(new_session, ws) == 2, "one dollar in each of the two periods"


# ── the limit cannot be read ────────────────────────────────────────────────

def _unreadable(monkeypatch):
    def _broken(*_a, **_k):
        raise RuntimeError("the database is away")

    monkeypatch.setattr(store, "read_budget", _broken)


@pytest.mark.parametrize("fail_closed", [True, False])
def test_a_limit_this_process_knows_is_unreadable_and_the_workspaces_choice_decides(new_session, ws, monkeypatch,
                                                                                   fail_closed):
    h.set_limit(new_session, ws, daily=50, fail_closed=fail_closed)
    provider = h.Provider()
    built = h.manager(ws, provider)
    h.call(built)
    _unreadable(monkeypatch)
    monkeypatch.setattr(config, "BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR", not fail_closed)  # not the one asked here

    if fail_closed:
        with pytest.raises(BudgetCheckUnavailableError) as refused:
            h.call(built)
        assert (refused.value.error_code, refused.value.status_code) == ("budget_check_unavailable", 503)
    else:
        h.call(built)
    assert provider.calls == (1 if fail_closed else 2)
    assert h.usage_rows(new_session, ws) == provider.calls, "a call that ran is in the ledger all the same"


@pytest.mark.parametrize("fail_closed", [True, False])
def test_with_nothing_known_yet_the_installs_setting_decides(ws, monkeypatch, fail_closed):
    _unreadable(monkeypatch)
    monkeypatch.setattr(config, "BUDGET_GATE_FAIL_CLOSED_ON_COLD_ERROR", fail_closed)
    provider = h.Provider()
    if fail_closed:
        with pytest.raises(BudgetCheckUnavailableError):
            h.call(h.manager(ws, provider))
    else:
        h.call(h.manager(ws, provider))
    assert provider.calls == (0 if fail_closed else 1)


def test_a_limit_that_only_warns_never_stops_work_when_it_cannot_be_read(new_session, ws, monkeypatch):
    h.set_limit(new_session, ws, daily=50, hard_stop=False)
    built = h.manager(ws, h.Provider())
    h.call(built)
    _unreadable(monkeypatch)
    monkeypatch.setattr(known, "_clock", lambda: time.monotonic() + known.FRESH_SECONDS + 1)
    h.call(built)


# ── no limit, and another workspace's limit ─────────────────────────────────

def test_a_workspace_with_no_limit_makes_no_query_for_it_once_that_is_known(new_session, ws):
    built = h.manager(ws, h.Provider())
    with h.spending_queries() as first:
        h.call(built)
    with h.spending_queries() as after:
        h.call(built)
        h.call(built)
    assert len(first) == 1, "read once"
    assert after == []
    assert h.usage_rows(new_session, ws) == 3
    assert h.read(new_session, "SELECT count(*) FROM workspace_budgets WHERE workspace_id = CAST(:ws AS uuid)",
                  ws=str(ws)) == 0, "a call never creates a limit"


def test_one_workspaces_limit_and_spend_are_never_anothers(new_session, ws):
    other = h.make_workspace(new_session, "prd307-other")
    try:
        h.set_limit(new_session, ws, daily=1)
        h.set_limit(new_session, other, daily=3)
        h.call(h.manager(ws, h.Provider()))
        with pytest.raises(BudgetExceededError):
            h.call(h.manager(ws, h.Provider()))
        h.call(h.manager(other, h.Provider()))
        h.call(h.manager(other, h.Provider()))
        assert (h.spent(new_session, ws), h.spent(new_session, other)) == (1, 2)
    finally:
        h.drop_workspace(new_session, other)
