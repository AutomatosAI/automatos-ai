"""PRD-319 US-104: scheduled work that nothing can pay for says so, once per workspace per outage.

The three timers (a Playbook's, a scheduled task, a check-in) ask the credit rule and are skipped as before; the
first skip of an outage also writes one notice, and the next outage writes another.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from config import config
from services import unpaid_work_notice
from services.credits import routing
from services.notification_events import soon
from tests.helpers_prd299 import drop_workspace, make_workspace
from tests.test_afp_spend_cap import PRD128_PREFERENCES
from tests.test_prd266_device_resolvers import PRD128_NOTIFICATIONS

TRIAL = "The trial pays for work you start, not for timers."
USED_UP = "Your credits are used up, so timers do not run."
AT_LIMIT = "This workspace has reached its monthly credit limit, so timers do not run."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    notices = ("notification_preferences", "notifications")
    with eng.begin() as conn:  # a test database built from the models has neither
        made = [t for t in notices if conn.execute(text("SELECT to_regclass(:t)"), {"t": t}).scalar() is None]
        for ddl in (PRD128_NOTIFICATIONS, PRD128_PREFERENCES):
            conn.execute(text(ddl))
    yield eng
    with eng.begin() as conn:  # other files test how a notice behaves without these tables
        for table in made:
            conn.execute(text(f"DROP TABLE {table}"))
    eng.dispose()


@pytest.fixture
def credit(monkeypatch):
    """The credit rule's two answers, set by the test: may background work start, and what each kind can spend."""
    state = NS(allowed=False, background=0, foreground=500)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(routing, "background_allowed", lambda db, ws: state.allowed)
    monkeypatch.setattr(routing, "workspace_funding", lambda db, ws, *, background=False: routing.Funding(
        routing.FUNDED_BY_CREDITS, spendable=state.background if background else state.foreground))
    monkeypatch.setattr(unpaid_work_notice, "_told", set())
    monkeypatch.setattr(unpaid_work_notice, "_to_clear", set())
    return state


@pytest.fixture
def ws(new_session):
    workspace = make_workspace(new_session, "prd319-us104")
    yield workspace
    drop_workspace(new_session, workspace, ("notifications",))


def _notices(new_session, ws):
    s = new_session()
    rows = s.execute(text(
        "SELECT title, message, link_type, user_id FROM notifications WHERE workspace_id = CAST(:w AS uuid) "
        "AND event_type = 'scheduled_work_unpaid' ORDER BY created_at"), {"w": ws}).fetchall()
    s.close()
    return rows


def _playbook_timer(new_session, ws):
    from services.playbook_scheduler import PlaybookSchedulerService

    return PlaybookSchedulerService._skipped_without_credits(new_session(), NS(id=1, workspace_id=ws))


def _scheduled_task(new_session, ws):
    from services.scheduled_task_steps import skipped_for_credits

    return skipped_for_credits(new_session(), NS(workspace_id=ws), 1)


def _check_in(new_session, ws):
    from services.heartbeat_service import HeartbeatService

    return HeartbeatService._trial_skip(None, ws) is not None


CALLERS = (_playbook_timer, _scheduled_task, _check_in)


def _on_the_loop(call, *args):
    """As the timers run: inside an event loop, where the notice is sent as a task of its own."""
    async def run():
        out = call(*args)
        await asyncio.gather(*soon._PENDING)
        return out

    return asyncio.run(run())


@pytest.mark.parametrize("caller", CALLERS)
def test_each_timer_is_skipped_and_says_so(credit, new_session, ws, caller):
    assert _on_the_loop(caller, new_session, ws) is True

    assert [tuple(n) for n in _notices(new_session, ws)] == [(
        "Scheduled work is not running", f"{TRIAL} Add your own AI key in Settings > Models.", "model_key", None)]


def test_a_caller_with_no_loop_sends_it_too(credit, new_session, ws):
    assert _scheduled_task(new_session, ws) is True

    assert len(_notices(new_session, ws)) == 1


def test_one_notice_per_outage_and_a_later_outage_gives_a_new_one(credit, new_session, ws):
    for caller in CALLERS:
        _on_the_loop(caller, new_session, ws)
    assert len(_notices(new_session, ws)) == 1

    credit.allowed = True
    assert _on_the_loop(_playbook_timer, new_session, ws) is False
    credit.allowed = False
    _on_the_loop(_check_in, new_session, ws)

    assert len(_notices(new_session, ws)) == 2


@pytest.mark.parametrize("caller", CALLERS)
def test_another_worker_sends_nothing_while_the_notice_is_unread(credit, new_session, ws, monkeypatch, caller):
    _on_the_loop(_playbook_timer, new_session, ws)
    monkeypatch.setattr(unpaid_work_notice, "_told", set())  # the memory of a worker that has not told it

    assert _on_the_loop(caller, new_session, ws) is True
    assert len(_notices(new_session, ws)) == 1


def test_a_recovery_that_cannot_mark_the_notice_read_still_lets_the_work_run(credit, new_session, ws, monkeypatch):
    from core.database import database

    _on_the_loop(_playbook_timer, new_session, ws)
    credit.allowed = True

    def no_session():
        raise RuntimeError("no database")

    monkeypatch.setattr(database, "SessionLocal", no_session)

    assert _on_the_loop(_scheduled_task, new_session, ws) is False


def test_a_recovery_whose_write_failed_is_tried_again(credit, new_session, ws, monkeypatch):
    from core.database import database

    _on_the_loop(_playbook_timer, new_session, ws)
    credit.allowed = True
    with monkeypatch.context() as broken:
        broken.setattr(database, "SessionLocal", lambda: (_ for _ in ()).throw(RuntimeError("no database")))
        _on_the_loop(_playbook_timer, new_session, ws)
    _on_the_loop(_playbook_timer, new_session, ws)
    credit.allowed = False
    _on_the_loop(_playbook_timer, new_session, ws)

    assert len(_notices(new_session, ws)) == 2


def test_a_clean_up_that_fails_does_not_silence_the_next_outage(credit, new_session, ws, monkeypatch):
    """Sent only outside the app, the notice leaves no unread row to speak for the next outage."""
    from core.services.notification_dispatcher import NotificationDispatcher

    sent = []

    async def outside_only(self, **notice):
        sent.append(notice["title"])
        return {"dispatched": ["telegram"]}

    monkeypatch.setattr(NotificationDispatcher, "dispatch", outside_only)
    monkeypatch.setattr(unpaid_work_notice, "_mark_read", lambda _ws: False)
    for allowed in (False, True, False):
        credit.allowed = allowed
        _on_the_loop(_playbook_timer, new_session, ws)

    assert len(sent) == 2


def test_a_worker_that_left_the_sending_to_another_still_clears_the_notice(credit, new_session, ws):
    s = new_session()
    s.execute(unpaid_work_notice._SENDING, {"ws": ws, "event": unpaid_work_notice.EVENT_TYPE})  # the other worker
    _on_the_loop(_playbook_timer, new_session, ws)
    s.execute(text("INSERT INTO notifications (workspace_id, event_type, title) "
                   "VALUES (CAST(:w AS uuid), :e, 'theirs')"), {"w": ws, "e": unpaid_work_notice.EVENT_TYPE})
    s.commit()

    credit.allowed = True
    _on_the_loop(_playbook_timer, new_session, ws)

    assert s.execute(unpaid_work_notice._UNREAD, {"ws": ws, "event": unpaid_work_notice.EVENT_TYPE}).first() is None


def test_a_worker_leaves_the_notice_to_the_one_already_sending_it_and_looks_again(
    credit, new_session, ws, monkeypatch,
):
    from core.services.notification_dispatcher import NotificationDispatcher

    real, other_worker = NotificationDispatcher.dispatch, set()

    async def both_at_once(self, **notice):
        mine, unpaid_work_notice._told = unpaid_work_notice._told, other_worker
        monkeypatch.setattr(NotificationDispatcher, "dispatch", real)
        other_worker.add(ws)
        await unpaid_work_notice._send(ws)  # the other worker, before this one has written anything
        unpaid_work_notice._told = mine
        return await real(self, **notice)

    monkeypatch.setattr(NotificationDispatcher, "dispatch", both_at_once)
    _on_the_loop(_playbook_timer, new_session, ws)

    assert len(_notices(new_session, ws)) == 1
    assert other_worker == set()  # it has not told the workspace, so its next refusal looks again


@pytest.mark.parametrize("first_try_fails", [False, True])
def test_a_notice_written_after_the_recovery_does_not_hide_the_next_outage(
    credit, new_session, ws, monkeypatch, first_try_fails,
):
    from core.services.notification_dispatcher import NotificationDispatcher

    real, mark_read = NotificationDispatcher.dispatch, unpaid_work_notice._mark_read

    def refused_once(_workspace_id):
        monkeypatch.setattr(unpaid_work_notice, "_mark_read", mark_read)
        return False

    async def recovers_first(self, **notice):
        monkeypatch.setattr(NotificationDispatcher, "dispatch", real)
        credit.allowed = True
        assert _playbook_timer(new_session, ws) is False
        if first_try_fails:
            monkeypatch.setattr(unpaid_work_notice, "_mark_read", refused_once)
        return await real(self, **notice)

    monkeypatch.setattr(NotificationDispatcher, "dispatch", recovers_first)
    _on_the_loop(_playbook_timer, new_session, ws)
    _on_the_loop(_playbook_timer, new_session, ws)  # allowed: the next check
    credit.allowed = False
    _on_the_loop(_playbook_timer, new_session, ws)

    assert len(_notices(new_session, ws)) == 2


def test_a_local_install_never_sends_it(credit, new_session, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")

    for caller in CALLERS:
        _on_the_loop(caller, new_session, ws)

    assert _notices(new_session, ws) == []


@pytest.mark.parametrize("background,foreground,reason", [(0, 500, TRIAL), (0, 0, USED_UP), (900, 900, AT_LIMIT)])
def test_the_sentence_names_the_reason_and_offers_no_paid_credits_while_billing_is_shut(
    credit, new_session, ws, monkeypatch, background, foreground, reason,
):
    monkeypatch.setattr(config, "BILLING_OPEN", False)
    credit.background, credit.foreground = background, foreground

    _on_the_loop(_playbook_timer, new_session, ws)

    [notice] = _notices(new_session, ws)
    assert notice.message == f"{reason} Add your own AI key in Settings > Models."
    assert not any(word in notice.message.lower() for word in ("top up", "upgrade", "billing", "buy"))


@pytest.mark.parametrize("caller", CALLERS)
def test_a_notice_that_fails_changes_nothing_and_is_tried_again(credit, new_session, ws, monkeypatch, caller):
    from core.services.notification_dispatcher import NotificationDispatcher

    real = NotificationDispatcher.dispatch

    async def boom(self, **_kwargs):
        raise RuntimeError("no bell")

    monkeypatch.setattr(NotificationDispatcher, "dispatch", boom)
    assert _on_the_loop(caller, new_session, ws) is True

    monkeypatch.setattr(NotificationDispatcher, "dispatch", real)
    assert _on_the_loop(caller, new_session, ws) is True
    assert len(_notices(new_session, ws)) == 1


def test_a_failed_credit_check_lets_the_work_run_and_says_nothing(credit, new_session, ws, monkeypatch):
    def unreadable(db, workspace_id):
        raise RuntimeError("no ledger")

    monkeypatch.setattr(routing, "background_allowed", unreadable)

    for caller in CALLERS:
        assert _on_the_loop(caller, new_session, ws) is False

    assert _notices(new_session, ws) == []


def test_the_event_is_offered_on_the_notifications_screen():
    from core.services.notification_catalogue import WORKSPACE_EVENT_TYPES
    from core.services.notification_dispatcher import VALID_EVENT_TYPES

    assert unpaid_work_notice.EVENT_TYPE in WORKSPACE_EVENT_TYPES
    assert unpaid_work_notice.EVENT_TYPE in VALID_EVENT_TYPES
