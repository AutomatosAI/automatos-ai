"""PRD-300, the dashboards review's package 5, "Alerts that fire, clear and reach people".

* **LV-5, an empty answer is clean and a gap clears the pending time**: a good run whose query answered no series
  (a PromQL comparison answers nothing while all is well) clears a pending breach and resolves a firing alert; a run
  whose samples were there but none a usable number (NaN) changes nothing; +Inf and -Inf are values, compared with
  the threshold; a breach whose last good run came more than ``PENDING_GAP_INTERVALS`` intervals before is pending
  afresh, as is one after ``PENDING_GAP_FAILURES`` failed runs in a row; a tick that runs late under load, with no
  failed run, is no gap; breaches in a row over ``for_seconds`` still fire.
* **LV-4, a failed handoff is told and owed**: when the task or room cannot be made, the managers are told once,
  the handoff is tried again at the next good runs while the alert fires and the run still breaches, at most
  ``HANDOFF_MAX_ATTEMPTS`` times, and a retry that works opens one task or one room only; a fire whose handoff
  never ran is owed too; a handoff for an incident that has since resolved opens nothing.
* **LV-7, no data when the source is down**: after ``DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES`` failed runs in a row
  of a watched feed a "no data" alert fires and the managers are told once; the next good run clears it; a second
  outage is told again; a firing alert stays firing meanwhile; deleting the dashboard clears it.
* **LV-8, a later incident posts into its room**: an alert that fires again after it resolved posts the new
  incident's opening message into the room it already has, once per incident; a person's own investigation posts
  nothing.
* **FE-18, the alerts list pages and counts the whole**: the workspace alerts route answers a page from ``offset``
  with ``total`` (all that match) and ``firing`` (all of the severity asked for that fire, whatever the status).
"""
from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import workspace_alerts as ws_alerts_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import BoardTask, Chat, Message
from core.models.rooms import CHAT_KIND_ROOM
from core.monitoring.automatos_alerts import upsert_workspace_alert
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.telemetry import adapters, alert_handoff
from services.dashboards.telemetry.alert_owed import HANDOFF_ATTEMPTS, HANDOFF_MAX_ATTEMPTS, HANDOFF_OWED, ROOM_ID, TASK_ID
from services.dashboards.records import delete_dashboard
from services.dashboards.telemetry.alert_tick import (
    NO_DATA_TITLE, OWED_NOTE, RunBefore, evaluate_alerts, feed_gap_allowed, still_firing,
)
from services.dashboards.telemetry.no_data import KIND_LABEL, NO_DATA_KIND
from services.dashboards.telemetry.threshold_alerts import (
    ALERT_STATUS_FIRING, ALERT_STATUS_OK, ALERT_STATUS_PENDING, ALERT_STATUS_RESOLVED, PENDING_GAP_FAILURES,
    PENDING_GAP_INTERVALS, evaluate_threshold_tick, extract_observed_value,
)
from services.dashboards.telemetry.ticker import run_telemetry_tick, telemetry_lease_seconds
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_alerts as a

T0 = datetime(2026, 12, 22, 9, 0, 0, tzinfo=timezone.utc)
BREACH = FeedOutcome(STATUS_OK, {"value": 0.5}, None, 5)
CLEAN = FeedOutcome(STATUS_OK, {"value": 0.01}, None, 5)
DOWN = FeedOutcome(STATUS_FAILED, None, "The datasource did not answer.", 5)


def _instant(*samples):
    """A Prometheus instant answer with one series for each sample, as the source writes it."""
    return {"status": "success", "data": {"resultType": "vector", "result": [
        {"metric": {"__name__": "errors", "pod": f"p{at}"}, "value": [1766394000, sample]}
        for at, sample in enumerate(samples)]}}


def _range(*samples):
    """A Prometheus range answer with one series whose samples are ``samples``, oldest first."""
    return {"status": "success", "data": {"resultType": "matrix", "result": [
        {"metric": {"__name__": "errors"}, "values": [[1766394000 + at, sample] for at, sample in enumerate(samples)]}]}}


def _ran(data):
    return FeedOutcome(STATUS_OK, data, None, 5)


EMPTY = _ran(adapters._shape_prometheus_instant(_instant(), "value", "workspace"))
EMPTY_SERIES = _ran(adapters._shape_prometheus_range({"status": "success", "data": {"result": []}}, "workspace"))
NAN = _ran(adapters._shape_prometheus_instant(_instant("NaN"), "value", "workspace"))
UNREADABLE = _ran(adapters._shape_prometheus_instant(_instant("not a number"), "value", "workspace"))
PLUS_INF = _ran(adapters._shape_prometheus_instant(_instant("+Inf"), "value", "workspace"))
MINUS_INF = _ran(adapters._shape_prometheus_instant(_instant("-Inf"), "value", "workspace"))


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr("services.dashboards.telemetry.stream_hub._redis_configured", lambda: False)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _tick(db, feed, row, outcome, at, previous_good_at=None):
    return evaluate_threshold_tick(db, row=row, feed=feed, outcome=outcome, now=at, previous_good_at=previous_good_at)


# --------------------------------------------------------------------------- LV-5: empty answers and gaps


@pytest.mark.parametrize("empty", [EMPTY, EMPTY_SERIES], ids=["value", "series"])
def test_an_empty_good_answer_resolves_a_firing_alert(db, empty):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)

    fired = _tick(db, feed, row, BREACH, T0)
    assert fired is not None and fired.kind == "fired" and row.alert_status == ALERT_STATUS_FIRING

    assert _tick(db, feed, row, empty, T0 + timedelta(seconds=10)) is None
    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 1
    resolved = _tick(db, feed, row, empty, T0 + timedelta(seconds=20))

    assert resolved is not None and resolved.kind == "resolved"
    assert row.alert_status == ALERT_STATUS_RESOLVED and row.alert_active_fired_at is None
    (alert,) = a.alert_rows(db, ws)
    assert alert.status == "resolved" and alert.resolved_at is not None


def test_an_empty_good_answer_clears_a_pending_breach_and_a_failed_run_does_not(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    assert _tick(db, feed, row, DOWN, T0 + timedelta(seconds=10)) is None
    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == T0  # a failed run is neither
    assert _tick(db, feed, row, EMPTY, T0 + timedelta(seconds=20)) is None
    assert row.alert_status == ALERT_STATUS_OK and row.alert_pending_since is None


def test_a_breach_after_a_gap_is_pending_afresh_and_does_not_fire(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    a_day_on = T0 + timedelta(days=1)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    assert _tick(db, feed, row, BREACH, a_day_on, previous_good_at=T0) is None

    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == a_day_on
    assert a.alert_rows(db, ws) == []


def test_the_gap_allowed_is_a_few_intervals_so_one_failed_run_between_breaches_keeps_the_pending_time(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    allowed = PENDING_GAP_INTERVALS * a.EVERY
    assert 2 * a.EVERY <= allowed < 4 * a.EVERY  # one failed run between, kept; two in a row, a gap

    assert _tick(db, feed, row, BREACH, T0) is None
    within = T0 + timedelta(seconds=allowed)
    assert _tick(db, feed, row, BREACH, within, previous_good_at=T0) is None
    assert row.alert_pending_since == T0
    past = within + timedelta(seconds=allowed + 1)
    assert _tick(db, feed, row, BREACH, past, previous_good_at=within) is None
    assert row.alert_pending_since == past


def test_breaches_in_a_row_over_for_seconds_still_fire_once(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    previous = None
    fired = []
    for step in range(0, 61, a.EVERY):
        at = T0 + timedelta(seconds=step)
        transition = _tick(db, feed, row, BREACH, at, previous_good_at=previous)
        fired.extend([transition] if transition is not None else [])
        previous = at

    assert [t.kind for t in fired] == ["fired"]
    assert fired[0].at == T0 + timedelta(seconds=60) and row.alert_status == ALERT_STATUS_FIRING
    assert len(a.alert_rows(db, ws)) == 1


def test_the_ticker_measures_the_gap_from_the_last_good_run_before_it_stores_this_one(db):
    ws = h.workspace(db)
    _dash, _feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    long_ago = now - timedelta(days=1)
    row.alert_status, row.alert_pending_since, row.fetched_at = ALERT_STATUS_PENDING, long_ago, long_ago
    row.next_run_at = now - timedelta(seconds=1)
    db.flush()

    async def breach(_feed, _ws, **_kw):
        return BREACH

    ran = asyncio.run(run_telemetry_tick(db_work=a.inline_work(db), now=now, active_dashboards=set(), runner=breach))

    assert ran == 1
    db.refresh(row)
    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == now
    assert a.alert_rows(db, ws) == []


# --------------------------------------------------------------------------- LV-5: what counts as a value


def test_the_adapters_mark_an_empty_answer_and_an_infinite_sample_and_mark_nothing_for_nan():
    assert EMPTY.data == {"value": None, adapters.EMPTY_KEY: True}
    assert EMPTY_SERIES.data == {"series": [], adapters.EMPTY_KEY: True}
    assert NAN.data == {"value": None} and UNREADABLE.data == {"value": None}
    assert PLUS_INF.data == {"value": None, adapters.INFINITE_KEY: [adapters.INF_UP]}
    assert MINUS_INF.data == {"value": None, adapters.INFINITE_KEY: [adapters.INF_DOWN]}
    two = adapters._shape_prometheus_instant(_instant("0.2", "+Inf"), "value", "workspace")
    assert two == {"value": 0.2, adapters.VALUES_KEY: [0.2], adapters.INFINITE_KEY: [adapters.INF_UP]}
    newest_inf = adapters._shape_prometheus_range(_range("0.2", "+Inf", "NaN"), "workspace")
    assert newest_inf["series"][0][adapters.INFINITE_KEY] == adapters.INF_UP
    assert adapters.INFINITE_KEY not in adapters._shape_prometheus_range(_range("+Inf", "0.2"), "workspace")["series"][0]


def test_infinite_values_are_compared_in_the_rules_direction():
    assert extract_observed_value(PLUS_INF.data, op="gt") == math.inf
    assert extract_observed_value(MINUS_INF.data, op="lt") == -math.inf
    two = adapters._shape_prometheus_instant(_instant("0.2", "-Inf"), "value", "workspace")
    assert extract_observed_value(two, op="gt") == 0.2 and extract_observed_value(two, op="lt") == -math.inf
    series = adapters._shape_prometheus_range(_range("0.2", "+Inf"), "workspace")
    assert extract_observed_value(series, op="gte") == math.inf
    assert extract_observed_value(NAN.data, op="gt") is None and extract_observed_value(EMPTY.data, op="gt") is None


def test_plus_inf_is_a_breach_of_a_pending_alert_and_fires_it_once_its_time_is_up(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=a.EVERY)

    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0
    fired = _tick(db, feed, row, PLUS_INF, T0 + timedelta(seconds=a.EVERY), previous_good_at=T0)

    assert fired is not None and fired.kind == "fired" and fired.observed == math.inf
    (alert,) = a.alert_rows(db, ws)
    assert alert.status == "firing" and alert.annotations["observed_value"] == adapters.INF_UP


def test_plus_inf_on_a_firing_alert_is_a_breach_and_holds_it_firing(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)
    assert _tick(db, feed, row, BREACH, T0).kind == "fired"
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=10)) is None and row.alert_clean_ticks == 1

    assert _tick(db, feed, row, PLUS_INF, T0 + timedelta(seconds=20)) is None
    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 0
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=30)) is None
    assert row.alert_status == ALERT_STATUS_FIRING  # the +Inf breach began the count again


def test_minus_inf_breaches_a_below_rule(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, op="lt")

    fired = _tick(db, feed, row, MINUS_INF, T0)

    assert fired is not None and fired.kind == "fired" and fired.observed == -math.inf
    assert a.alert_rows(db, ws)[0].annotations["observed_value"] == adapters.INF_DOWN


@pytest.mark.parametrize("unusable", [NAN, UNREADABLE], ids=["nan", "not-a-number"])
def test_samples_with_no_usable_number_leave_a_pending_alert_as_it_was(db, unusable):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    assert _tick(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0

    assert _tick(db, feed, row, unusable, T0 + timedelta(seconds=10), previous_good_at=T0) is None

    assert row.alert_status == ALERT_STATUS_PENDING and row.alert_pending_since == T0


@pytest.mark.parametrize("unusable", [NAN, UNREADABLE], ids=["nan", "not-a-number"])
def test_samples_with_no_usable_number_never_resolve_a_firing_alert(db, unusable):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=2)
    assert _tick(db, feed, row, BREACH, T0).kind == "fired"
    assert _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=10)) is None and row.alert_clean_ticks == 1

    for step in range(2, 6):
        assert _tick(db, feed, row, unusable, T0 + timedelta(seconds=10 * step)) is None

    assert row.alert_status == ALERT_STATUS_FIRING and row.alert_clean_ticks == 1
    assert a.alert_rows(db, ws)[0].status == "firing"


# --------------------------------------------------------------------------- LV-4: a failed handoff is owed

async def _breach(_feed, _ws, **_kw):
    return BREACH


def _ticks(db, count, notifier, runner=_breach, start=None):
    """``count`` telemetry ticks a minute apart (each feed due again by then), each with ``runner``'s answer."""
    first = start or datetime.now(timezone.utc) + timedelta(seconds=1)
    for step in range(count):
        asyncio.run(run_telemetry_tick(db_work=a.inline_work(db), now=first + timedelta(minutes=step),
                                       active_dashboards=set(), runner=runner, notifier=notifier))
    return first


def _flaky(real, failures):
    """``real``, raising for its first ``failures`` calls; counts every call."""
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise RuntimeError("the handoff could not be saved")
        return real(*args, **kwargs)
    return flaky, calls


OWED_SAID = OWED_NOTE.format(what="handoff").split(" for ")[1].split(",")[0]  # "this alert could not be opened"


def _owed_notes(sent):
    return [spec for spec in sent if OWED_SAID in spec.message]


def _annotations(db, ws):
    (alert,) = a.alert_rows(db, ws)
    return alert.annotations


def test_a_failed_handoff_tells_the_managers_once_and_a_later_check_opens_one_task(db, monkeypatch):
    ws = h.workspace(db)
    a.seed(db, ws, a.caller(db, ws), for_seconds=0, on_fire="create_task")
    flaky, calls = _flaky(alert_handoff.open_or_reuse_alert_task, failures=2)
    monkeypatch.setattr(alert_handoff, "open_or_reuse_alert_task", flaky)
    sent = []

    async def notifier(spec):
        sent.append(spec)

    _ticks(db, 1, notifier)
    assert len(sent) == 1 and len(_owed_notes(sent)) == 1 and "board task" in sent[0].message
    assert _annotations(db, ws)[HANDOFF_OWED] is True and _annotations(db, ws)[HANDOFF_ATTEMPTS] == 1
    assert db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").count() == 0

    _ticks(db, 3, notifier, start=datetime.now(timezone.utc) + timedelta(minutes=2))

    tasks = db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").all()
    assert len(tasks) == 1 and calls["n"] == 3  # the fire, a retry that failed, a retry that worked; then none
    assert len(_owed_notes(sent)) == 1 and len(sent) == 2  # the owed notice once, then the task's own notice
    said = _annotations(db, ws)
    assert said[HANDOFF_OWED] is False and said[TASK_ID] == tasks[0].id and said[HANDOFF_ATTEMPTS] == 3


def test_a_handoff_that_keeps_failing_is_tried_a_bounded_number_of_times_and_told_once(db, monkeypatch):
    ws = h.workspace(db)
    a.seed(db, ws, a.caller(db, ws), for_seconds=0, on_fire="create_task")
    flaky, calls = _flaky(alert_handoff.open_or_reuse_alert_task, failures=10 ** 6)
    monkeypatch.setattr(alert_handoff, "open_or_reuse_alert_task", flaky)
    sent = []

    async def notifier(spec):
        sent.append(spec)

    _ticks(db, HANDOFF_MAX_ATTEMPTS + 3, notifier)

    assert calls["n"] == HANDOFF_MAX_ATTEMPTS
    assert _annotations(db, ws)[HANDOFF_ATTEMPTS] == HANDOFF_MAX_ATTEMPTS
    assert len(sent) == 1 and len(_owed_notes(sent)) == 1


def _war_rooms(db, monkeypatch, ws, owner):
    """War rooms on, with ``make_room`` making a plain room row and counting; answers the counts."""
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(alert_handoff, "_war_room_kind_available", lambda _db, _ws: True)
    made, told = [], []

    def make_room(_db, **kwargs):
        room = Chat(workspace_id=ws, user_id=owner.user_id, title=kwargs["title"], kind=CHAT_KIND_ROOM,
                    room_kind=alert_handoff.WAR_ROOM_INCIDENT_KIND)
        _db.add(room)
        _db.flush()
        made.append(room.id)
        return SimpleNamespace(room=room, left_out=())

    monkeypatch.setattr("services.rooms.kind_rooms.make_room", make_room)
    monkeypatch.setattr("services.board_events.notify_room_event", lambda _db, **kw: told.append(kw))
    return made, told


def _opening_messages(db, room_id):
    return [m for m in db.query(Message).filter(Message.chat_id == room_id).order_by(Message.created_at).all()
            if (m.source or {}).get(alert_handoff.INCIDENT_KEY)]


def test_a_war_room_whose_first_message_failed_is_reused_by_the_retry_with_one_message(db, monkeypatch):
    ws = h.workspace(db)
    owner = a.caller(db, ws)
    a.seed(db, ws, owner, for_seconds=0, on_fire="open_war_room")
    made, _told = _war_rooms(db, monkeypatch, ws, owner)
    from services.rooms import messages

    flaky, calls = _flaky(messages.save_room_message, failures=1)
    monkeypatch.setattr(messages, "save_room_message", flaky)
    sent = []

    async def notifier(spec):
        sent.append(spec)

    _ticks(db, 3, notifier)

    assert len(made) == 1 and calls["n"] == 2
    assert len(_opening_messages(db, made[0])) == 1
    assert len(_owed_notes(sent)) == 1 and "war room" in _owed_notes(sent)[0].message
    said = _annotations(db, ws)
    assert said[HANDOFF_OWED] is False and said[ROOM_ID] == str(made[0])


def test_the_alert_row_names_the_task_its_handoff_opened_and_keeps_it_once_resolved(db):
    """FE-10: the alerts page links an alert's board task and room from its annotations (``task_id``,
    ``room_id``), which nothing wrote before; a resolve merges its annotations into the row's, so they stay."""
    ws = h.workspace(db)
    a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=1, on_fire="create_task")

    async def notifier(_spec):
        return None

    start = _ticks(db, 1, notifier)
    (task,) = db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").all()
    assert _annotations(db, ws)[TASK_ID] == task.id and _annotations(db, ws)[HANDOFF_OWED] is False

    _ticks(db, 1, notifier, runner=_clean_run, start=start + timedelta(minutes=1))

    (alert,) = a.alert_rows(db, ws)
    assert alert.status == "resolved" and alert.annotations[TASK_ID] == task.id


async def _clean_run(_feed, _ws, **_kw):
    return CLEAN


# --------------------------------------------------------------------------- LV-8: a later incident, the same room


async def _clean(_feed, _ws, **_kw):
    return CLEAN


def test_an_alert_that_fires_again_posts_the_new_incident_into_its_room(db, monkeypatch):
    ws = h.workspace(db)
    owner = a.caller(db, ws)
    _dash, _feed, row = a.seed(db, ws, owner, for_seconds=0, resolve_ticks=1, cooldown_seconds=0,
                               on_fire="open_war_room")
    made, told = _war_rooms(db, monkeypatch, ws, owner)

    async def notifier(_spec):
        return None

    start = _ticks(db, 1, notifier)                                       # incident 1: the room, its message
    _ticks(db, 1, notifier, runner=_clean, start=start + timedelta(minutes=1))   # resolved: the recovery notice
    _ticks(db, 2, notifier, start=start + timedelta(minutes=2))          # incident 2: the same room, a message

    db.refresh(row)
    assert len(made) == 1 and row.alert_active_room_id == made[0]
    openings = _opening_messages(db, made[0])
    assert len(openings) == 2
    assert len({m.source[alert_handoff.INCIDENT_KEY] for m in openings}) == 2
    assert len(told) == 3  # two openings and the recovery notice, each told to the room
    assert [r.status for r in a.alert_rows(db, ws)] == ["resolved", "firing"]


def test_an_incident_is_posted_once_and_a_persons_own_investigation_posts_nothing(db, monkeypatch):
    ws = h.workspace(db)
    owner = a.caller(db, ws)
    dash, feed, row = a.seed(db, ws, owner, for_seconds=0, on_fire="open_war_room")
    made, _told = _war_rooms(db, monkeypatch, ws, owner)
    rule = alert_handoff.ThresholdRule.from_feed(ws, dash.id, feed)
    handoff = alert_handoff.build_alert_handoff_payload(rule, observed=0.5, window_start=T0, window_end=T0)

    def opened(**extra):
        return alert_handoff.open_or_reuse_war_room_incident(
            db, workspace_id=ws, dashboard=dash, feed_row=row, rule=rule, handoff=handoff, **extra)

    first, again = opened(), opened()
    monkeypatch.setattr("services.rooms.members.person_membership", lambda _db, _room, _user: object())
    mine = opened(creator_override=owner.user_id)

    assert (first.reused, again.reused, mine.reused) == (False, True, True)
    assert len(made) == 1 and len(_opening_messages(db, made[0])) == 1


# --------------------------------------------------------------------------- LV-7: no data when the source is down


async def _down(_feed, _ws, **_kw):
    return DOWN


def _no_data_rows(db, ws):
    return [r for r in a.alert_rows(db, ws) if (r.labels or {}).get(KIND_LABEL) == NO_DATA_KIND]


def _no_data_notices(sent):
    no_data_title = NO_DATA_TITLE.format(key=a.FEED_KEY)
    return [spec for spec in sent if spec.title == no_data_title]


@pytest.fixture
def three(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_ALERT_NO_DATA_AFTER_FAILURES", 3)


def test_a_watched_source_down_raises_no_data_once_per_outage_and_a_good_run_clears_it(db, three):
    ws = h.workspace(db)
    a.seed(db, ws, a.caller(db, ws), for_seconds=0)
    sent = []

    async def notifier(spec):
        sent.append(spec)

    start = _ticks(db, 2, notifier, runner=_down)
    assert sent == [] and _no_data_rows(db, ws) == []          # two failures: a blip, nobody told

    _ticks(db, 3, notifier, runner=_down, start=start + timedelta(minutes=2))
    assert len(_no_data_notices(sent)) == 1 and len(sent) == 1  # the third failure tells; the fourth and fifth do not
    (raised,) = _no_data_rows(db, ws)
    assert raised.status == "firing" and raised.alertname == f"dashboard_feed_{a.FEED_KEY}_no_data"

    _ticks(db, 1, notifier, runner=_clean, start=start + timedelta(minutes=5))
    assert [r.status for r in _no_data_rows(db, ws)] == ["resolved"] and len(sent) == 1

    _ticks(db, 3, notifier, runner=_down, start=start + timedelta(minutes=6))
    assert [r.status for r in _no_data_rows(db, ws)] == ["resolved", "firing"]
    assert len(_no_data_notices(sent)) == 2                     # a second outage is told again, once


def test_a_firing_alert_stays_firing_while_its_source_has_no_data(db, three):
    ws = h.workspace(db)
    _dash, _feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0)

    async def notifier(_spec):
        return None

    start = _ticks(db, 1, notifier)
    _ticks(db, 3, notifier, runner=_down, start=start + timedelta(minutes=1))

    db.refresh(row)
    assert row.alert_status == ALERT_STATUS_FIRING
    statuses = {r.alertname: r.status for r in a.alert_rows(db, ws)}
    assert statuses == {f"dashboard_feed_{a.FEED_KEY}": "firing", f"dashboard_feed_{a.FEED_KEY}_no_data": "firing"}


def test_deleting_the_dashboard_clears_its_no_data_alert(db, three):
    ws = h.workspace(db)
    owner = a.caller(db, ws)
    dash, _feed, _row = a.seed(db, ws, owner, for_seconds=0)

    async def notifier(_spec):
        return None

    _ticks(db, 3, notifier, runner=_down)
    assert [r.status for r in _no_data_rows(db, ws)] == ["firing"]

    delete_dashboard(db, owner, dash.id)

    assert [r.status for r in _no_data_rows(db, ws)] == ["resolved"]


# ---- FE-18: the alerts list pages and counts the whole ------------------------------------------------------------


def _alerts_client(db, monkeypatch, ws):
    """The workspace alerts route, asked by an admin of ``ws``."""
    admin_ctx, _ = h.member(db, ws, "admin")
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    app = FastAPI()
    app.include_router(ws_alerts_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: admin_ctx
    return TestClient(app)


def _alert(db, ws, name, severity, status):
    upsert_workspace_alert(db, workspace_id=ws, fingerprint=f"fp-{name}", alertname=name, severity=severity,
                           status=status, starts_at=T0)


def test_the_alerts_route_pages_from_an_offset_and_counts_the_whole(db, monkeypatch):
    ws, other = h.workspace(db), h.workspace(db)
    _alert(db, ws, "a1", "critical", "firing")
    _alert(db, ws, "a2", "warning", "firing")
    _alert(db, ws, "a3", "critical", "resolved")
    _alert(db, other, "b1", "critical", "firing")
    db.flush()
    client = _alerts_client(db, monkeypatch, ws)

    first = client.get("/api/workspaces/current/alerts?limit=2").json()
    second = client.get("/api/workspaces/current/alerts?limit=2&offset=2").json()
    assert (first["count"], first["total"], first["firing"]) == (2, 3, 2)
    assert (second["count"], second["total"], second["firing"]) == (1, 3, 2)
    names = [x["alertname"] for x in first["alerts"] + second["alerts"]]
    assert sorted(names) == ["a1", "a2", "a3"]

    resolved = client.get("/api/workspaces/current/alerts?status=resolved").json()
    assert (resolved["count"], resolved["total"], resolved["firing"]) == (1, 1, 2)
    critical = client.get("/api/workspaces/current/alerts?severity=critical").json()
    assert (critical["total"], critical["firing"]) == (2, 1)
    assert client.get("/api/workspaces/current/alerts?offset=-1").status_code == 422
    assert client.get(f"/api/workspaces/current/alerts?offset={ws_alerts_api.MAX_OFFSET + 1}").status_code == 422


# --------------------------------------------------------------------------- review: gaps, retries, owed at fire


def _evaluate(db, feed, row, outcome, at, good_at=None, failures=0):
    work = evaluate_alerts(db, row=row, feed=feed, outcome=outcome, now=at,
                           before=RunBefore(good_at=good_at, failures=failures))
    return work.transition if work is not None else None


def test_failed_runs_in_a_row_before_a_breach_start_the_pending_time_afresh_and_one_does_not(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    assert _evaluate(db, feed, row, BREACH, T0) is None and row.alert_pending_since == T0

    one = T0 + timedelta(seconds=2 * a.EVERY)
    assert _evaluate(db, feed, row, BREACH, one, good_at=T0, failures=PENDING_GAP_FAILURES - 1) is None
    assert row.alert_pending_since == T0
    after = one + timedelta(seconds=3 * a.EVERY)
    assert _evaluate(db, feed, row, BREACH, after, good_at=one, failures=PENDING_GAP_FAILURES) is None
    assert row.alert_pending_since == after and a.alert_rows(db, ws) == []


def test_a_late_tick_with_no_failed_run_is_no_gap_so_the_rule_still_fires(db):
    """Ticks that run late under load, further apart than three intervals but within the claim's real cadence."""
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=60)
    late = PENDING_GAP_INTERVALS * a.EVERY + a.EVERY
    assert feed_gap_allowed(feed) >= PENDING_GAP_INTERVALS * telemetry_lease_seconds(a.EVERY) > late

    fired, previous = [], None
    for step in range(0, 2 * late + 1, late):
        at = T0 + timedelta(seconds=step)
        transition = _evaluate(db, feed, row, BREACH, at, good_at=previous)
        fired.extend([transition] if transition is not None else [])
        previous = at

    assert [t.kind for t in fired] == ["fired"] and row.alert_status == ALERT_STATUS_FIRING


@pytest.mark.parametrize("between", ["clean", "nan"])
def test_a_failed_handoff_is_tried_again_only_on_a_run_that_still_breaches(db, monkeypatch, between):
    ws = h.workspace(db)
    a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=3, on_fire="create_task")
    flaky, calls = _flaky(alert_handoff.open_or_reuse_alert_task, failures=1)
    monkeypatch.setattr(alert_handoff, "open_or_reuse_alert_task", flaky)
    sent = []

    async def notifier(spec):
        sent.append(spec)

    async def not_breaching(_feed, _ws, **_kw):
        return CLEAN if between == "clean" else NAN

    start = _ticks(db, 1, notifier)
    _ticks(db, 2, notifier, runner=not_breaching, start=start + timedelta(minutes=1))
    assert calls["n"] == 1 and _annotations(db, ws)[HANDOFF_ATTEMPTS] == 1
    assert db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").count() == 0

    _ticks(db, 1, notifier, start=start + timedelta(minutes=3))

    assert calls["n"] == 2 and db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").count() == 1
    assert _annotations(db, ws)[HANDOFF_OWED] is False


def test_a_fire_whose_handoff_never_ran_is_owed_and_the_next_breach_opens_its_task(db):
    """The fire commits, then the process stops before its handoff: the alert row says owed from the fire itself."""
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, on_fire="create_task")
    now = datetime.now(timezone.utc)
    fired = _tick(db, feed, row, BREACH, now)
    assert fired is not None and fired.kind == "fired"
    assert _annotations(db, ws)[HANDOFF_OWED] is True and _annotations(db, ws)[HANDOFF_ATTEMPTS] == 1

    async def notifier(_spec):
        return None

    _ticks(db, 1, notifier, start=now + timedelta(minutes=1))

    (task,) = db.query(BoardTask).filter_by(workspace_id=ws, source_type="alert").all()
    said = _annotations(db, ws)
    assert said[HANDOFF_OWED] is False and said[TASK_ID] == task.id and said[HANDOFF_ATTEMPTS] == 2


def test_a_handoff_is_for_its_incident_only_while_that_incident_still_fires(db):
    ws = h.workspace(db)
    _dash, feed, row = a.seed(db, ws, a.caller(db, ws), for_seconds=0, resolve_ticks=1)
    fired = _tick(db, feed, row, BREACH, T0)
    assert fired is not None and still_firing(row, fired)

    later = _tick(db, feed, row, CLEAN, T0 + timedelta(seconds=a.EVERY))
    assert later is not None and later.kind == "resolved"
    assert not still_firing(row, fired) and still_firing(row, later)

    again = _tick(db, feed, row, BREACH, T0 + timedelta(days=1))
    assert again is not None and still_firing(row, again) and not still_firing(row, fired)
