"""PRD-286 Wave 5 (US-501 to US-503) — the three ways the platform learns a sign-in ended.

* Composio's ``composio.connected_account.expired`` event on ``POST /api/composio/webhook``, after
  the signature and replay checks: the account's row (found in any workspace by its account id)
  goes through the one function; an unknown account, a still-live account and a malformed body are
  acknowledged (2xx) and change nothing.
* An agent's call that fails in a way that could mean the account is no longer usable gets one
  check (at most one per workspace and app in the memo's window, off the event loop); when the row
  is expired the agent is told plainly, with its own ``error_type``. Any other failure reads as
  before. The executor's own refusal says "sign-in has expired" for an expired row, and a run that
  wrote no answer says it plainly.
* The daily step lists each workspace's Composio accounts once and marks only the rows with no
  ACTIVE account; an unreachable Composio changes nothing; no Composio, no check.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (engine, two_workspaces: fixtures)
    WS, _account, _Client, engine, two_workspaces,
)

SECRET_B64 = base64.b64encode(b"composio-test-secret").decode()
EXPIRED_EVENT = "composio.connected_account.expired"


# --- B1: Composio's expiry event on the webhook ------------------------------------------------


def _event(account_id, slug="gmail", **overrides):
    body = {"id": f"msg_{uuid.uuid4().hex[:8]}", "timestamp": "2026-12-02T10:00:00Z", "type": EXPIRED_EVENT,
            "metadata": {"project_id": "pr_test"},
            "data": {"id": account_id, "toolkit": {"slug": slug}, "status": "EXPIRED", "user_id": "ignored"}}
    return {**body, **overrides}


def _signed(body: bytes, webhook_id: str, timestamp: str, secret_b64: str = SECRET_B64) -> str:
    digest = hmac.new(base64.b64decode(secret_b64), f"{webhook_id}.{timestamp}.".encode() + body, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode()


def _request(payload, *, signature=None, timestamp=None, webhook_id=None) -> Request:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    webhook_id = webhook_id or f"wh_{uuid.uuid4().hex[:8]}"
    timestamp = timestamp or str(int(time.time()))
    headers = {"webhook-id": webhook_id, "webhook-timestamp": timestamp,
               "webhook-signature": signature or _signed(body, webhook_id, timestamp)}
    scope = {"type": "http", "method": "POST", "path": "/api/composio/webhook", "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


class _Redis:
    """The replay guard's store: SET NX EX."""

    def __init__(self):
        self.seen = set()

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.seen:
            return None
        self.seen.add(key)
        return True


class _Untouchable:
    def query(self, *args, **kwargs):
        raise AssertionError("the database is never reached on this path")


@pytest.fixture
def webhook(monkeypatch):
    """The route, with a webhook secret set, a replay store, and Composio answering ``accounts``;
    ``told`` holds each notice sent."""
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api
    from api import composio_account_events as events
    from core.composio import expiry_notice
    from services import webhook_dedup

    state = SimpleNamespace(client=_Client(), told=[], api=composio_api)
    monkeypatch.setattr(composio_api.config, "COMPOSIO_WEBHOOK_SECRET", SECRET_B64)
    monkeypatch.setattr(webhook_dedup, "_get_redis", lambda: state.redis)
    monkeypatch.setattr(events, "_client", lambda: state.client)
    monkeypatch.setattr(expiry_notice, "notify_expired", lambda ws, app: state.told.append((ws, app)))
    state.redis = _Redis()
    state.post = lambda request, db: asyncio.run(composio_api.handle_webhook(request=request, x_composio_signature=None, db=db))
    return state


@pytest.fixture
def held(two_workspaces, new_session):  # noqa: F811
    """Wave 1's first workspace's row holds an account id no other row holds."""
    from sqlalchemy import text

    seed = two_workspaces
    seed.account = f"ca_w5_{uuid.uuid4().hex[:10]}"
    s = new_session()
    s.execute(text("UPDATE composio_connections SET connection_id = :ca WHERE entity_id = :e"),
              {"ca": seed.account, "e": seed.entities[0]})
    s.commit()
    s.close()
    return seed


def _status(new_session, entity_pk):
    from core.models.composio import ComposioConnection

    return new_session().query(ComposioConnection.status).filter(ComposioConnection.entity_id == entity_pk).scalar()


def test_the_expiry_event_marks_the_accounts_row_expired_and_tells_the_owner(webhook, held, new_session):
    answer = webhook.post(_request(_event(held.account, held.app.lower())), new_session())

    assert answer == {"status": "expired", "event_type": EXPIRED_EVENT, "app_name": held.app}
    assert _status(new_session, held.entities[0]) == "expired"
    assert _status(new_session, held.entities[1]) == "active", "the other workspace's row is left alone"
    assert webhook.told == [(held.workspaces[0], held.app)]


def test_an_event_for_an_account_no_row_holds_is_acknowledged_and_changes_nothing(webhook, held, new_session):
    answer = webhook.post(_request(_event("ca_nobody_holds_this")), new_session())

    assert answer["status"] == "ignored" and answer["event_type"] == EXPIRED_EVENT
    assert _status(new_session, held.entities[0]) == "active" and webhook.told == []


def test_an_event_for_an_app_that_still_has_a_live_account_changes_nothing(webhook, held, new_session):
    webhook.client = _Client(_account("ca_other", "ACTIVE", slug=held.app.lower()))

    answer = webhook.post(_request(_event(held.account, held.app.lower())), new_session())

    assert answer == {"status": "unchanged", "event_type": EXPIRED_EVENT, "app_name": held.app,
                      "reason": "The app still has a live account, or its connection was not active."}
    assert _status(new_session, held.entities[0]) == "active" and webhook.told == []


@pytest.mark.parametrize("data", [None, {}, {"id": ""}, {"id": "x" * 201}, "ca_1", {"id": ["ca_1"]}])
def test_a_malformed_expiry_event_is_acknowledged_and_logged_never_a_500(webhook, data, caplog):
    with caplog.at_level(logging.WARNING, logger="api.composio_account_events"):
        answer = webhook.post(_request(_event("ca_1", data=data)), _Untouchable())

    assert answer == {"status": "ignored", "event_type": EXPIRED_EVENT,
                      "reason": "The event's body is not Composio's expiry event shape."}
    assert "malformed expiry event" in caplog.text


def test_a_failure_while_handling_the_event_is_acknowledged_logged_and_rolled_back(webhook, caplog):
    rolled = []
    db = SimpleNamespace(query=lambda *a: (_ for _ in ()).throw(RuntimeError("db gone")), rollback=lambda: rolled.append(1))

    with caplog.at_level(logging.ERROR, logger="api.composio_account_events"):
        answer = webhook.post(_request(_event("ca_1")), db)

    assert answer["status"] == "failed" and "db gone" not in json.dumps(answer)
    assert rolled == [1] and "could not be handled" in caplog.text


def test_the_expiry_event_still_needs_a_valid_signature(webhook):
    request = _request(_event("ca_1"), signature="v1,not-the-signature")

    with pytest.raises(HTTPException) as refused:
        webhook.post(request, _Untouchable())

    assert refused.value.status_code == 401


def test_a_stale_expiry_event_is_refused_as_a_replay(webhook):
    from config import config

    stale = str(int(time.time()) - config.WEBHOOK_TIMESTAMP_SKEW_SECONDS - 120)
    body = json.dumps(_event("ca_1")).encode()
    request = _request(body, timestamp=stale, webhook_id="wh_old", signature=_signed(body, "wh_old", stale))

    with pytest.raises(HTTPException) as refused:
        webhook.post(request, _Untouchable())

    assert refused.value.status_code == 401


def test_a_redelivered_expiry_event_is_a_no_op_ack(webhook, held, new_session):
    body = json.dumps(_event(held.account, held.app.lower())).encode()
    now = str(int(time.time()))

    def delivery():
        return _request(body, timestamp=now, webhook_id="wh_twice", signature=_signed(body, "wh_twice", now))

    first = webhook.post(delivery(), new_session())
    again = webhook.post(delivery(), _Untouchable())

    assert first["status"] == "expired"
    assert again == {"status": "duplicate", "webhook_id": "wh_twice"}
    assert len(webhook.told) == 1


def test_any_other_event_is_left_to_the_route():
    from api.composio_account_events import account_event_answer

    assert asyncio.run(account_event_answer(_Untouchable(), {"type": "composio.trigger.message"})) is None
    assert asyncio.run(account_event_answer(_Untouchable(), ["not", "a", "dict"])) is None


# --- B2: a call that fails ----------------------------------------------------------------------


@pytest.mark.parametrize("error", [
    "Error code: 401 - Unauthorized", "403 Forbidden: insufficient permissions", "Invalid token for this request",
    "The access token has expired", "ConnectedAccountNotFound: ca_1", "No connected account found for user",
    "Connected account ca_1 is inactive", "Authentication failed",
])
def test_a_failure_that_could_mean_the_account_is_unusable_is_a_candidate(error):
    from core.composio.expired_calls import is_candidate

    assert is_candidate(error) is True


@pytest.mark.parametrize("error", [
    "429 Too Many Requests", "Connection reset by peer", "400 Bad Request: 'to' is required",
    "Integrations are disabled on this server", "Message not found", "", None,
])
def test_any_other_failure_is_not_a_candidate(error):
    from core.composio.expired_calls import is_candidate

    assert is_candidate(error) is False


class _Rows:
    """The ``EntityManager`` surface the check and the one function use, over one app's row."""

    def __init__(self, status="active"):
        self.status = status

    def get_entity_by_workspace(self, workspace_id):
        return {"id": 11, "composio_entity_id": "entity-c1", "workspace_id": workspace_id}

    def get_entity_connections(self, entity_id):
        return [{"app_name": "GMAIL", "status": self.status, "connection_id": "ca_gmail"}]

    def get_connection_metadata(self, entity_id, app_name):
        return {}

    def mark_expired(self, entity_id, app_name):
        changed, self.status = self.status == "active", "expired" if self.status == "active" else self.status
        return changed


@pytest.fixture
def failing(monkeypatch):
    """The check after a failed call over ``rows``: ``live`` is Composio's answer; ``asked``
    holds the thread each Composio lookup ran on; ``told`` each notice."""
    import core.composio.entity_manager as entity_manager
    from core.composio import expired_calls, expired_connections, expiry_notice

    state = SimpleNamespace(rows=_Rows(), live=None, asked=[], told=[], closed=[], no_sign_in=set())

    def live_account(client, entity_id, app, auth_config_id):
        state.asked.append(threading.current_thread())
        return state.live

    monkeypatch.setattr(entity_manager, "EntityManager", lambda db: state.rows)
    monkeypatch.setattr(expired_connections, "EntityManager", lambda db: state.rows)
    monkeypatch.setattr(expired_connections, "live_account", live_account)
    monkeypatch.setattr(expired_connections, "no_sign_in_apps", lambda db, apps: state.no_sign_in & set(apps))
    monkeypatch.setattr(expiry_notice, "notify_expired", lambda ws, app: state.told.append((ws, app)))
    monkeypatch.setattr(expired_calls, "_client", lambda: SimpleNamespace(composio=object()))
    monkeypatch.setattr(expired_calls, "_default_session_factory",
                        lambda: lambda: SimpleNamespace(close=lambda: state.closed.append(1)))
    monkeypatch.setattr(expired_calls, "_checked_at", {})
    state.answer = {"success": False, "data": None, "error": "Error code: 401 - Unauthorized",
                    "execution_time_ms": 12, "action": "GMAIL_SEND_EMAIL", "entity_id": "entity-c1"}
    state.check = lambda answer=None: asyncio.run(expired_calls.expiry_checked(answer or state.answer, WS, "gmail", 7))
    return state


def test_a_candidate_with_no_live_account_marks_the_row_and_names_the_app(failing):
    answer = failing.check()

    assert answer == {**failing.answer, "error_type": "composio_sign_in_expired",
                      "error": "'GMAIL' cannot be used by agent 7: its sign-in for this workspace has expired. "
                               "Reconnect it on Tools & Integrations, then retry."}
    assert failing.rows.status == "expired" and failing.told == [(WS, "GMAIL")]
    assert failing.asked and failing.asked[0] is not threading.main_thread(), "the SDK runs off the event loop"
    assert failing.closed == [1]


def test_a_candidate_with_a_live_account_changes_nothing(failing):
    failing.live = _account("ca_live", "ACTIVE")

    assert failing.check() == failing.answer
    assert failing.rows.status == "active" and failing.told == []


def test_an_auth_looking_failure_of_an_app_that_needs_no_sign_in_changes_nothing(failing):
    failing.no_sign_in = {"GMAIL"}

    assert failing.check() == failing.answer
    assert failing.asked == [] and failing.rows.status == "active" and failing.told == []


def test_any_other_failure_reads_as_before_and_asks_no_one(failing):
    rate_limited = {**failing.answer, "error": "429 Too Many Requests"}

    assert failing.check(rate_limited) == rate_limited
    assert failing.check({**failing.answer, "success": True, "error": None})["success"] is True
    assert failing.asked == [] and failing.rows.status == "active"


def test_the_memo_allows_one_check_per_workspace_and_app_in_its_window(failing):
    from core.composio import expired_calls

    failing.live = _account("ca_live", "ACTIVE")
    failing.check()
    failing.check()

    assert len(failing.asked) == 1, "a burst of failures costs one Composio check"
    assert expired_calls._due(WS, "GMAIL", now=time.monotonic() + expired_calls.CHECK_WINDOW_SECONDS + 1) is True
    assert expired_calls._due(uuid.uuid4(), "GMAIL") is True, "another workspace has its own window"


def test_a_row_already_expired_says_so_within_the_window(failing):
    failing.rows.status = "expired"
    failing.check()

    assert failing.check()["error_type"] == "composio_sign_in_expired"
    assert failing.told == [], "only the change from active tells the owner"


def test_a_check_that_cannot_open_a_session_reads_as_before(failing, monkeypatch, caplog):
    from core.composio import expired_calls

    def no_session():
        raise RuntimeError("pool exhausted")

    monkeypatch.setattr(expired_calls, "_default_session_factory", lambda: no_session)
    with caplog.at_level(logging.ERROR, logger="core.composio.expired_calls"):
        assert failing.check() == failing.answer
    assert "No session" in caplog.text


@pytest.mark.parametrize("status, said, kind", [
    ("expired", "its sign-in for this workspace has expired", "composio_sign_in_expired"),
    ("disconnected", "is assigned to agent 7 but is not connected for this workspace", "composio_not_connected"),
])
def test_the_executors_refusal_says_an_expired_sign_in_has_expired(failing, status, said, kind):
    from core.composio.expired_calls import connection_refusal

    failing.rows.status = status
    refusal = connection_refusal(None, WS, "GMAIL", 7)

    assert refusal["success"] is False and said in refusal["error"] and refusal["error_type"] == kind


def test_a_refusal_whose_row_cannot_be_read_says_not_connected_and_logs(caplog):
    from core.composio.expired_calls import connection_refusal

    with caplog.at_level(logging.ERROR, logger="core.composio.expired_calls"):
        refusal = connection_refusal(None, WS, "GMAIL", 7)

    assert refusal["error_type"] == "composio_not_connected"
    assert "Could not read" in caplog.text


@pytest.mark.parametrize("error_type", ["composio_not_connected", "composio_sign_in_expired"])
def test_the_chat_stops_on_an_expired_sign_in_as_on_an_app_not_connected(error_type):
    """Retrying cannot fix either: the chat's tool loop stops and says the executor's words."""
    from unittest.mock import MagicMock

    from consumers.chatbot.service import StreamingChatService

    said = "'GMAIL' cannot be used by agent 7: reconnect it on Tools & Integrations, then retry."
    result = {"success": False, "error_type": error_type, "raw_result": {"error": said}}

    recovery = StreamingChatService._handle_composio_error_recovery(
        MagicMock(), result, "composio_execute", llm_messages=[], agent_runtime=MagicMock(),
        action_not_mapped_retry_budget=1, invalid_parameters_retry_budget=1, followup_system_messages=[])

    assert recovery == {"_early_return": True, "message": said}


def test_a_run_that_wrote_no_answer_says_the_sign_in_expired_plainly():
    from core.composio.expired_calls import EXPIRED_SAID
    from services.harness_metrics import ERROR_CLASS_AUTH, classify_tool_error
    from services.result_substance import TOOL_RESULTS_HEADER, plain_no_answer

    said = json.dumps({"success": False, "error": EXPIRED_SAID.format(app="GOOGLE_DRIVE", agent_id=323),
                       "error_type": "composio_sign_in_expired", "data": None})
    plain = plain_no_answer(f"{TOOL_RESULTS_HEADER}\n\n**composio_execute**: {said}")

    assert "Google Drive's sign-in has expired, so the agent could not use it: reconnect it on Tools & Integrations" in plain
    assert classify_tool_error("composio_sign_in_expired", None) == ERROR_CLASS_AUTH


# --- B3: the daily step -------------------------------------------------------------------------


class _Listing:
    """Composio's accounts by entity: each list answers that entity's accounts (``by_entity``),
    narrowed to the toolkit when asked; ``down`` entities raise."""

    def __init__(self, by_entity, down=()):
        self.by_entity, self.down, self.queries = by_entity, set(down), []

    def list(self, **query):
        self.queries.append(query)
        (entity,) = query["user_ids"]
        if entity in self.down:
            raise ConnectionError("Composio unreachable")
        slugs = query.get("toolkit_slugs")
        items = [a for a in self.by_entity.get(entity, []) if not slugs or a.toolkit.slug in slugs]
        return SimpleNamespace(items=items)


def _daily_seed(two_workspaces, new_session):  # noqa: F811
    """Each of Wave 1's workspaces gets a second active app; returns (seed, second app)."""
    from core.models.composio import ComposioConnection

    seed, second = two_workspaces, f"W5D{uuid.uuid4().hex[:8].upper()}"
    s = new_session()
    for entity_pk in seed.entities:
        s.add(ComposioConnection(entity_id=entity_pk, app_name=second, status="active", connection_id=f"ca_{entity_pk}"))
    s.commit()
    s.close()
    return seed, second


def _statuses(new_session, entity_pk):
    from core.models.composio import ComposioConnection

    rows = new_session().query(ComposioConnection).filter(ComposioConnection.entity_id == entity_pk).all()
    return {row.app_name: row.status for row in rows}


def _entities(seed, n):
    """Wave 1's entity ``n`` as the daily step reads it."""
    return {"id": seed.entities[n], "composio_entity_id": f"prd286-{seed.app[3:]}-{n}", "workspace_id": seed.workspaces[n]}


def test_the_daily_step_lists_once_per_workspace_and_marks_only_rows_with_no_active_account(
        two_workspaces, new_session, monkeypatch):  # noqa: F811
    from core.composio import expiry_notice, expiry_sweep

    seed, second = _daily_seed(two_workspaces, new_session)
    mine = _entities(seed, 0)
    listing = _Listing({mine["composio_entity_id"]: [_account("ca_0", "ACTIVE", slug=seed.app.lower()),
                                                     _account("ca_x", "EXPIRED", slug=second.lower())]})
    told = []
    monkeypatch.setattr(expiry_notice, "notify_expired", lambda ws, app: told.append((ws, app)))
    client = SimpleNamespace(composio=SimpleNamespace(connected_accounts=listing))

    changed = expiry_sweep.check_workspace(new_session(), client, mine, [seed.app, second])

    assert changed == 1
    assert _statuses(new_session, seed.entities[0]) == {seed.app: "active", second: "expired"}
    assert _statuses(new_session, seed.entities[1]) == {seed.app: "active", second: "active"}
    every = [q for q in listing.queries if "toolkit_slugs" not in q]
    assert every == [{"user_ids": [mine["composio_entity_id"]], "limit": 100}], "one listing of every toolkit"
    assert told == [(seed.workspaces[0], second)]


def test_the_daily_step_finds_each_workspace_with_active_rows(two_workspaces, new_session):  # noqa: F811
    """Only rows whose sign-in could end: ``active``, with an account id, for an app that needs a
    sign-in. The no-sign-in app (``active``, an account id even) and the row with none are left out."""
    from sqlalchemy import text

    from core.composio.expiry_sweep import _workspaces_with_active_rows
    from core.models.composio import ComposioConnection
    from core.models.composio_cache import ComposioAppCache

    seed, second = _daily_seed(two_workspaces, new_session)
    search, bare = (f"W5{k}{uuid.uuid4().hex[:8].upper()}" for k in "SB")
    s = new_session()
    s.execute(text("UPDATE composio_connections SET status = 'expired' WHERE entity_id = :e AND app_name = :a"),
              {"e": seed.entities[1], "a": second})
    s.add(ComposioAppCache(app_name=search, app_slug=search.lower(), display_name="Search", categories=[],
                           auth_schemes=["NO_AUTH"]))
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=search, status="active", connection_id="ca_odd"))
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=bare, status="active"))
    s.commit()

    try:
        found = {entity["id"]: apps for entity, apps in _workspaces_with_active_rows(new_session())
                 if entity["id"] in seed.entities}
    finally:
        t = new_session()
        t.execute(text("DELETE FROM composio_connections WHERE app_name = :a"), {"a": search})
        t.execute(text("DELETE FROM composio_apps_cache WHERE app_name = :a"), {"a": search})
        t.commit()

    assert found == {seed.entities[0]: sorted([seed.app, second]), seed.entities[1]: [seed.app]}


def test_an_unreachable_composio_changes_nothing_for_that_workspace(two_workspaces, new_session, caplog):  # noqa: F811
    from core.composio import expiry_sweep

    seed, second = _daily_seed(two_workspaces, new_session)
    mine = _entities(seed, 0)
    client = SimpleNamespace(composio=SimpleNamespace(connected_accounts=_Listing({}, down={mine["composio_entity_id"]})))

    with caplog.at_level(logging.ERROR, logger="core.composio.expiry_sweep"):
        assert expiry_sweep.check_workspace(new_session(), client, mine, [seed.app, second]) == 0

    assert _statuses(new_session, seed.entities[0]) == {seed.app: "active", second: "active"}
    assert "nothing changed" in caplog.text


def test_the_daily_step_checks_every_workspace_and_a_failure_never_stops_it(monkeypatch, caplog):
    from core.composio import expiry_sweep

    first, second = ({"id": n, "composio_entity_id": f"e{n}", "workspace_id": n} for n in (1, 2))
    checked, opened = [], []

    def session():
        db = SimpleNamespace(rollback=lambda: None, closed=[])
        db.close = lambda: db.closed.append(1)
        opened.append(db)
        return db

    def check(db, client, entity, apps):
        checked.append((entity["id"], db))
        if entity["id"] == 1:
            raise RuntimeError("one workspace broke")
        return 2

    monkeypatch.setattr(expiry_sweep, "_client", lambda: SimpleNamespace(composio=object()))
    monkeypatch.setattr(expiry_sweep, "_workspaces_with_active_rows", lambda db: [(first, ["GMAIL"]), (second, ["SLACK"])])
    monkeypatch.setattr(expiry_sweep, "check_workspace", check)

    with caplog.at_level(logging.ERROR, logger="core.composio.expiry_sweep"):
        result = expiry_sweep.check_expired_connections(session_factory=session)

    assert result == {"workspaces": 2, "expired": 2}
    assert checked == [(1, opened[1]), (2, opened[2])], "one session for the list, then one per workspace"
    assert [db.closed for db in opened] == [[1], [1], [1]], "each closed after its work"
    assert "daily check of workspace 1 failed" in caplog.text


def test_without_composio_configured_the_daily_step_is_skipped(monkeypatch):
    from core.composio import expiry_sweep

    monkeypatch.setattr(expiry_sweep, "_client", lambda: None)

    assert expiry_sweep.check_expired_connections(session_factory=pytest.fail) == {"skipped": "not_configured"}


@pytest.fixture
def daily_job(monkeypatch):
    """The daily job with the catalogue sync and the check recorded in ``ran`` (``broken``: the
    sync raises)."""
    import sys

    from core.composio import expiry_sweep

    state = SimpleNamespace(ran=[], broken=False)

    async def sync_all_composio_actions():
        state.ran.append("sync")
        if state.broken:
            raise RuntimeError("catalogue unavailable")
        return {"status": "ok"}

    monkeypatch.setattr(expiry_sweep, "check_expired_connections",
                        lambda: state.ran.append(("expiry", threading.current_thread() is threading.main_thread())))
    monkeypatch.setitem(sys.modules, "jobs.sync_composio_actions",
                        SimpleNamespace(sync_all_composio_actions=sync_all_composio_actions))
    return state


def test_the_daily_job_checks_after_the_sync_has_succeeded_off_the_event_loop(daily_job):
    from services.composio_sync_scheduler import ComposioSyncScheduler

    asyncio.run(ComposioSyncScheduler._run_sync(None))

    assert daily_job.ran == ["sync", ("expiry", False)]


def test_a_failed_sync_is_retried_without_the_check(daily_job):
    from services.composio_sync_scheduler import ComposioSyncScheduler

    daily_job.broken = True
    with pytest.raises(RuntimeError, match="catalogue unavailable"):
        asyncio.run(ComposioSyncScheduler._run_sync(None))

    assert daily_job.ran == ["sync"], "a retried sync never repeats the check"


def test_the_memo_drops_checks_older_than_its_window(monkeypatch):
    from core.composio import expired_calls

    monkeypatch.setattr(expired_calls, "_checked_at", {})
    window = expired_calls.CHECK_WINDOW_SECONDS
    assert expired_calls._due("ws-a", "GMAIL", now=0.0) and expired_calls._due("ws-b", "SLACK", now=window - 1)

    assert expired_calls._due("ws-c", "GITHUB", now=window + 1) is True

    assert set(expired_calls._checked_at) == {("ws-b", "SLACK"), ("ws-c", "GITHUB")}
