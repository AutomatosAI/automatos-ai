"""PRD-300 dashboards review, package 4: the feeds timer at scale.

* The claim holds a row for a short lease, not a whole interval: a run's outcome sets the real next time (the
  claim's time plus the interval), a process that stops mid-tick leaves only the lease, so its feeds are due again
  when it ends, and a refresh asked while a feed runs is kept.
* A workspace where background work is paused is due again an interval after the claim.
* A tick runs its feeds at once, at most ``DASHBOARD_FEEDS_AT_ONCE`` in all and
  ``DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE`` of one workspace.
* A failed run backs off (its interval times 2^(failures - 1), capped), never sooner than a provider's
  ``Retry-After``; after ``DASHBOARD_FEED_STOP_AFTER_FAILURES`` failures in a row a tool feed is stopped
  (``unavailable`` with its sentence, data kept, no next run), its managers are told once, a refresh runs it again,
  and a good run clears the failures. A telemetry 429's ``Retry-After`` reaches the outcome.
* An app's answer is shaped off the event loop's thread, and one larger than ``DASHBOARD_FEED_MAX_ANSWER_BYTES``
  is a failed run, never shaped; a telemetry answer is parsed and shaped off that thread too.
* A draft runs its feeds at once, at most ``DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE``, its trials taken in the
  document's order and its states kept in it; its database work runs one piece at a time, and a cancelled
  draft holds that turn until the piece's thread has ended. When one feed raises, the others are stopped and
  have ended before the error goes on; a datasource feed that raises is a failed run, never an error.

Real Postgres, in a transaction rolled back at the end (``savepoint_session``); the executor is a fake.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from services.dashboards import feed_claims
from services.dashboards import feed_scheduler as timer
from services.dashboards.feed_run import STATUS_OK, FeedOutcome
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.live import refresh_dashboard
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_feeds as f
from tests import helpers_prd300_runtime as r

MOMENT = datetime(2026, 12, 10, 15, 30, tzinfo=timezone.utc)
EVERY = 900
GOOD = FeedOutcome(STATUS_OK, {"value": 3}, None, 5)
FAILED = FeedOutcome(STATUS_FAILED, None, "The app did not answer.", 5)
EARLIER = {"value": 41}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def owner(db, ws):
    return r.caller_of(ws, h.member(db, ws, "owner")[1])


@pytest.fixture
def shop(db, ws):
    return r.shop(db, ws)


def _due(db, owner, shop, feeds=1):
    made = r.make(db, owner, {f"orders_{n}": r.orders_feed(*shop, every=EVERY) for n in range(feeds)})
    dashboard_id = r.dashboard_id_of(made)
    r.due_now(db, dashboard_id, MOMENT)
    return dashboard_id


def _lease():
    return MOMENT + timedelta(seconds=feed_claims.claim_lease_seconds())


# --------------------------------------------------------------------------- the lease


def test_a_settled_run_sets_the_next_run_to_the_claims_time_plus_its_interval(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    (item,) = feed_claims.claim_due(db, MOMENT)
    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == _lease()

    assert feed_claims.settle(db, item, GOOD, MOMENT + timedelta(seconds=20)) is True

    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == MOMENT + timedelta(seconds=EVERY)


def test_a_claim_that_never_settles_is_due_again_when_its_lease_ends_not_an_interval_later(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    assert len(feed_claims.claim_due(db, MOMENT)) == 1

    assert feed_claims.claim_due(db, _lease() - timedelta(seconds=1)) == ()
    (again,) = feed_claims.claim_due(db, _lease())

    assert (str(again.dashboard_id), again.feed.key) == (dashboard_id, "orders_0")


def test_a_refresh_asked_while_the_feed_runs_is_kept(db, owner, shop):
    dashboard_id = _due(db, owner, shop)
    (item,) = feed_claims.claim_due(db, MOMENT)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.next_run_at = MOMENT + timedelta(seconds=10)  # the refresh made it due now
    db.commit()

    feed_claims.settle(db, item, GOOD, MOMENT + timedelta(seconds=20))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.next_run_at) == ("ok", MOMENT + timedelta(seconds=10))


def test_a_paused_workspaces_feed_is_due_again_an_interval_after_its_claim(db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)
    monkeypatch.setattr(feed_claims, "background_allowed", lambda _db, _ws: False)

    counts = asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(), db_work=r.inline_work(db)))

    assert counts["paused"] == 1
    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == MOMENT + timedelta(seconds=EVERY)


# --------------------------------------------------------------------------- bounded concurrency


class CountingExecutor(r.FakeExecutor):
    """A fake executor that answers after a short wait and records how many calls were in flight at most, in all
    and in each workspace."""

    def __init__(self) -> None:
        super().__init__(answer=r.result_of(r.ORDERS), sleep_seconds=0.05)
        self.now = Counter()
        self.most = Counter()

    async def execute(self, action, params, agent_id, workspace_id, app_name=None, skip_validation=False):
        for key in ("all", str(workspace_id)):
            self.now[key] += 1
            self.most[key] = max(self.most[key], self.now[key])
        try:
            return await super().execute(action, params, agent_id, workspace_id, app_name, skip_validation)
        finally:
            for key in ("all", str(workspace_id)):
                self.now[key] -= 1


def test_a_tick_runs_its_feeds_at_once_within_its_bound_and_each_workspaces(db, owner, shop, monkeypatch):
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE", 3)
    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE", 2)
    first = _due(db, owner, shop, feeds=4)
    other_ws = h.workspace(db)
    other_owner = r.caller_of(other_ws, h.member(db, other_ws, "owner")[1])
    second = _due(db, other_owner, r.shop(db, other_ws), feeds=4)
    executor = CountingExecutor()

    counts = asyncio.run(timer.run_tick(MOMENT, executor=executor, db_work=r.inline_work(db)))

    assert counts == {"ran": 6, "paused": 0, "not_stored": 0}  # feeds_per_tick() is 2 waves of 3
    assert executor.most["all"] == 3
    # Which workspace's runs take the tick's places first is the event loop's, so each stays within its bound and
    # at least one reaches it.
    of_each = [executor.most[str(owner.workspace_id)], executor.most[str(other_ws)]]
    assert max(of_each) == 2 and all(1 <= most <= 2 for most in of_each)
    ran = [row for dashboard_id in (first, second) for row in r.rows(db, dashboard_id).values()
           if row.status == "ok"]
    assert len(ran) == 6 and {row.next_run_at for row in ran} == {MOMENT + timedelta(seconds=EVERY)}


# --------------------------------------------------------------------------- failures back off, then stop


def test_each_failure_in_a_row_waits_twice_as_long_up_to_its_caps():
    assert [feed_claims.backoff_seconds(300, n) for n in (1, 2, 3, 6, 7)] == [300, 600, 1200, 9600, 9600]
    assert feed_claims.backoff_seconds(3600, 9) == 86400


def _failing(db, owner, shop, failures):
    """A due feed whose row ran well once, then failed ``failures`` times in a row: claimed, with its row."""
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.status, row.data, row.failures = "failed", dict(EARLIER), failures
    db.commit()
    (item,) = feed_claims.claim_due(db, MOMENT)
    return dashboard_id, item


def test_a_failed_run_is_due_again_after_its_backoff(db, owner, shop):
    dashboard_id, item = _failing(db, owner, shop, failures=2)

    feed_claims.settle(db, item, FAILED, MOMENT + timedelta(seconds=20))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.failures, row.data) == (3, EARLIER)
    assert row.next_run_at == MOMENT + timedelta(seconds=EVERY * 4)


def test_a_providers_retry_after_longer_than_the_backoff_is_honoured(db, owner, shop):
    dashboard_id, item = _failing(db, owner, shop, failures=0)
    asked = FeedOutcome(STATUS_FAILED, None, "Too many requests.", 5, retry_after=5000)

    feed_claims.settle(db, item, asked, MOMENT + timedelta(seconds=20))

    assert r.rows(db, dashboard_id)["orders_0"].next_run_at == MOMENT + timedelta(seconds=5000)


def test_a_tool_feed_stops_at_its_limit_tells_its_managers_once_and_a_refresh_runs_it_again(db, owner, shop,
                                                                                            monkeypatch):
    told = []

    async def tell(notice):
        told.append(notice)

    monkeypatch.setattr(timer, "tell_managers", tell)
    limit = feed_claims.stop_after()
    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.status, row.data, row.failures = "failed", dict(EARLIER), limit - 1
    db.commit()
    failing = r.FakeExecutor(answer=r.failed_result())

    asyncio.run(timer.run_tick(MOMENT, executor=failing, db_work=r.inline_work(db)))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.error, row.data) == ("unavailable", feed_claims.STOPPED.format(failures=limit), EARLIER)
    assert row.next_run_at is None and row.failures == limit
    assert feed_claims.claim_due(db, MOMENT + timedelta(days=30)) == ()
    (notice,) = told
    assert notice.recipients == (owner.user_id,) and str(notice.dashboard_id) == dashboard_id
    assert "orders_0" in notice.message and "Refresh the dashboard" in notice.message

    refresh_dashboard(db, owner, dashboard_id)
    db.commit()
    later = r.rows(db, dashboard_id)["orders_0"].next_run_at
    assert later is not None
    asyncio.run(timer.run_tick(later, executor=failing, db_work=r.inline_work(db)))
    assert r.rows(db, dashboard_id)["orders_0"].failures == limit + 1 and len(told) == 1

    row = r.rows(db, dashboard_id)["orders_0"]
    row.next_run_at = later  # asked again, as a refresh does
    db.commit()
    asyncio.run(timer.run_tick(later, executor=r.FakeExecutor(answer=r.result_of(r.ORDERS)),
                               db_work=r.inline_work(db)))
    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.failures, row.next_run_at) == ("ok", 0, later + timedelta(seconds=EVERY))


def test_a_telemetry_429_carries_its_retry_after_and_other_answers_carry_none():
    import httpx

    from services.dashboards.telemetry import http_client

    assert http_client.retry_after_of(httpx.Response(429, headers={"Retry-After": "120"})) == 120
    assert http_client.retry_after_of(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert http_client.retry_after_of(httpx.Response(503, headers={"Retry-After": "120"})) is None
    with pytest.raises(http_client.TelemetryHttpError) as raised:
        http_client._check_status(httpx.Response(429, headers={"Retry-After": "30"}))
    assert raised.value.retry_after == 30


# --------------------------------------------------------------------------- a run's deadline


def test_a_run_past_its_deadline_has_failed_and_the_tick_goes_on(db, owner, shop, monkeypatch):
    dashboard_id = _due(db, owner, shop)

    async def hangs(*_args, **_kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(timer, "run_tool_feed", hangs)
    monkeypatch.setattr(timer, "feed_deadline_seconds", lambda: 0.1)

    counts = asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(), db_work=r.inline_work(db)))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert counts == {"ran": 1, "paused": 0, "not_stored": 0}
    assert (row.status, row.error, row.failures) == ("failed", timer.RUN_TOO_LONG.format(seconds="0.1"), 1)
    assert row.next_run_at == MOMENT + timedelta(seconds=EVERY)


# --------------------------------------------------------------------------- a watched feed never waits long


def _waited(every, failures, watched, retry_after=None):
    """How many seconds after its claim a failed run is due again, for a row with ``failures`` and an alert rule
    when ``watched``."""
    from types import SimpleNamespace

    item = feed_claims.Claimed(dashboard_id="d", workspace_id="ws", feed=SimpleNamespace(every=every),
                               claimed_at=MOMENT, lease_until=MOMENT)
    row = SimpleNamespace(failures=failures, has_alert_rule=watched)
    failed = FeedOutcome(STATUS_FAILED, None, "No answer.", 5, retry_after=retry_after)
    return int((feed_claims.next_after(item, row, failed, MOMENT) - MOMENT).total_seconds())


def test_a_feed_an_alert_rule_watches_backs_off_a_few_intervals_and_five_minutes_at_most():
    assert _waited(10, 9, watched=False) == 320
    assert _waited(10, 9, watched=True) == 10 * feed_claims.WATCHED_BACKOFF_MAX_INTERVALS == 30
    assert _waited(120, 9, watched=True) == feed_claims.WATCHED_BACKOFF_MAX_SECONDS == 300
    assert _waited(600, 3, watched=True) == 600  # never less than one interval


def test_a_retry_after_is_held_to_the_same_ceilings():
    from services.dashboards.feeds.definition import EVERY_MAX_SECONDS

    assert _waited(10, 1, watched=True, retry_after=5000) == 30
    assert _waited(10, 1, watched=False, retry_after=999999) == EVERY_MAX_SECONDS
    assert _waited(10, 1, watched=False, retry_after=120) == 120


def test_a_retry_after_is_read_only_as_a_short_run_of_ascii_digits():
    import httpx

    from services.dashboards.feeds.definition import EVERY_MAX_SECONDS
    from services.dashboards.telemetry import http_client

    def said(value):
        return http_client.retry_after_of(httpx.Response(429, headers={"Retry-After": value.encode("utf-8")}))

    assert said("\u0661\u0662\u0660") is None  # digits, but not ASCII ones
    assert said("1234567") is None and said("12a") is None and said("-5") is None
    assert said("999999") == http_client.RETRY_AFTER_MAX_SECONDS == EVERY_MAX_SECONDS


# --------------------------------------------------------------------------- shaping, off the event loop and bounded


def test_shaping_an_answer_runs_off_the_event_loops_thread(db, owner, shop, monkeypatch):
    import threading

    from services.dashboards import feed_run

    dashboard_id = _due(db, owner, shop)
    real, threads = feed_run.shaped_outcome, []

    def recording(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(feed_run, "shaped_outcome", recording)

    asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(answer=r.result_of(r.ORDERS)),
                               db_work=r.inline_work(db)))

    assert r.rows(db, dashboard_id)["orders_0"].status == "ok"
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


def test_an_answer_over_the_cap_is_a_failed_run_and_is_never_shaped(db, owner, shop, monkeypatch):
    from services.dashboards import feed_run

    dashboard_id = _due(db, owner, shop)
    row = r.rows(db, dashboard_id)["orders_0"]
    row.data = dict(EARLIER)
    db.commit()
    monkeypatch.setattr(config, "DASHBOARD_FEED_MAX_ANSWER_BYTES", 16)

    def never(*_args, **_kwargs):
        raise AssertionError("an answer over the cap was shaped")

    monkeypatch.setattr(feed_run, "shaped_outcome", never)

    asyncio.run(timer.run_tick(MOMENT, executor=r.FakeExecutor(answer=r.result_of(r.ORDERS)),
                               db_work=r.inline_work(db)))

    row = r.rows(db, dashboard_id)["orders_0"]
    assert (row.status, row.failures, row.data) == ("failed", 1, EARLIER)
    assert "more than a feed shapes" in row.error
    assert feed_run.answer_bytes({"a": [1, 2]}) == len('{"a":[1,2]}')



INSTANT = b'{"status":"success","data":{"resultType":"vector","result":[{"metric":{},"value":[1,"4"]}]}}'


def test_a_telemetry_answer_is_parsed_off_the_event_loops_thread(monkeypatch):
    import threading

    import httpx

    from services.dashboards.telemetry import http_client

    threads, real_parse, real_client = [], http_client._parse_json_bytes, httpx.AsyncClient

    def parsing(raw):
        threads.append(threading.current_thread())
        return real_parse(raw)

    def answering(**kwargs):
        return real_client(transport=httpx.MockTransport(lambda _request: httpx.Response(200, content=INSTANT)),
                           **kwargs)

    async def resolved(_url):
        return None

    monkeypatch.setattr(http_client, "_parse_json_bytes", parsing)
    monkeypatch.setattr(http_client, "resolve_telemetry_target_async", resolved)
    monkeypatch.setattr(http_client, "build_pinned_request",
                        lambda client, method, url, _target, headers: client.build_request(method, url,
                                                                                           headers=headers))
    monkeypatch.setattr(httpx, "AsyncClient", answering)

    payload = asyncio.run(http_client.telemetry_get_json_async("https://prom.example.com", "/api/v1/query", []))

    assert payload["status"] == "success"
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


def test_a_telemetry_answer_is_shaped_off_the_event_loops_thread(monkeypatch):
    import json
    import threading
    from types import SimpleNamespace

    from services.dashboards.telemetry import adapters

    threads, real_shape = [], adapters._shape_prometheus_instant

    def shaping(*args, **kwargs):
        threads.append(threading.current_thread())
        return real_shape(*args, **kwargs)

    async def answered(*_args, **_kwargs):
        return json.loads(INSTANT)

    monkeypatch.setattr(adapters, "_shape_prometheus_instant", shaping)
    monkeypatch.setattr(adapters, "telemetry_get_json_async", answered)
    monkeypatch.setattr(adapters, "build_auth_headers", lambda *_a, **_k: {})
    target = SimpleNamespace(engine="prometheus", tenant_label="namespace", tenant_values=("shop",),
                             auth_mode="none", credential=None, workspace_id="ws-1",
                             base_url="https://prom.example.com")

    data, _query = asyncio.run(adapters.query_datasource_async(target, query="up", shape_kind="value"))

    assert data == {"value": 4.0}
    assert len(threads) == 1 and threads[0] is not threading.main_thread()


# --------------------------------------------------------------------------- a draft's feeds run at once


LIMIT_ABOVE_THE_ROWS = 11


def test_a_drafts_feeds_run_at_once_within_a_workspaces_bound_and_keep_their_order(db, owner, shop, monkeypatch):
    from services.dashboards.draft import draft_states
    from tests import helpers_prd300_dashboards as d

    monkeypatch.setattr(config, "DASHBOARD_FEEDS_AT_ONCE_PER_WORKSPACE", 2)
    monkeypatch.setattr(config, "DASHBOARD_FEED_TRIES_PER_HOUR", 3)
    keys = ["e_last", "b_second", "d_third", "a_fourth"]  # not in sorted order, so the order kept is the document's
    # Each limit is above the answer's 3 rows, so no run reads as cut at its limit (shapes.cutoff: partial).
    feeds = {key: r.orders_feed(*shop, params={"limit": LIMIT_ABOVE_THE_ROWS + n}) for n, key in enumerate(keys)}
    executor = CountingExecutor()

    _checked, states = asyncio.run(draft_states(owner, d.document(feeds), None, db_work=r.inline_work(db), ctx=None,
                                                executor=executor))

    assert list(states) == keys
    assert [states[key]["status"] for key in keys] == ["ok", "ok", "ok", "unavailable"]  # the trials go first come
    assert executor.most["all"] == 2
    assert [call["params"]["limit"] for call in executor.calls] == [LIMIT_ABOVE_THE_ROWS + n for n in range(3)]


def test_a_drafts_database_work_runs_one_piece_at_a_time_in_the_order_asked():
    from services.dashboards.draft import one_at_a_time

    running, most, order = [0], [0], []

    async def work(fn, *args):
        running[0] += 1
        most[0] = max(most[0], running[0])
        await asyncio.sleep(0.01)
        running[0] -= 1
        return fn(None, *args)

    async def asked():
        serial = one_at_a_time(work)
        return await asyncio.gather(*(serial(lambda _db, n: order.append(n) or n, n) for n in range(5)))

    assert asyncio.run(asked()) == [0, 1, 2, 3, 4]
    assert most[0] == 1 and order == [0, 1, 2, 3, 4]


def test_when_one_of_a_drafts_feeds_raises_the_others_are_stopped_and_have_ended_before_the_error_goes_on():
    from services.dashboards.draft import in_order

    ended = []

    async def slow():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(0.02)  # a feed that takes a moment to stop
            ended.append(True)
            raise

    async def fails():
        raise ValueError("no")

    async def run():
        with pytest.raises(ValueError):
            await in_order([slow(), fails()])
        return list(ended)

    assert asyncio.run(run()) == [True]


def test_a_cancelled_drafts_database_work_holds_the_lock_until_its_thread_has_ended():
    import threading

    from services.dashboards.draft import one_at_a_time

    async def scenario():
        loop, started, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()

        async def db_work(fn, *args):
            return await asyncio.to_thread(fn, None, *args)

        def blocking(_db):
            loop.call_soon_threadsafe(started.set)
            release.wait(5)
            return "first"

        serial = one_at_a_time(db_work)
        first = asyncio.ensure_future(serial(blocking))
        await started.wait()
        first.cancel()
        second = asyncio.ensure_future(serial(lambda _db: "second"))
        await asyncio.sleep(0.05)
        held = not first.done() and not second.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        return held, await second

    assert asyncio.run(scenario()) == (True, "second")


def test_a_datasource_feed_that_raises_is_a_failed_run_never_an_error():
    from services.dashboards.feed_run import RUN_FAILED
    from services.dashboards.feeds.definition import Feed
    from services.dashboards.telemetry import runner

    feed = Feed(key="m1", kind="datasource", source={"kind": "datasource", "connection_id": "c", "query": "up"},
                shape={"kind": "value"}, every=60, digest="d")

    async def broken(_fn, *_args):
        raise RuntimeError("the database went away")

    outcome = asyncio.run(runner.run_datasource_feed(feed, "ws-1", db_work=broken))

    assert (outcome.status, outcome.data, outcome.error) == (STATUS_FAILED, None, RUN_FAILED)
