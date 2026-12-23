"""PRD-314 §4.3: the shared app's one address for events.

A signature is checked before anything is read, Slack is answered before the work runs, a retry and an
unknown team do nothing, only a person's words are queued, and a removal in Slack disconnects the channel.
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from api import slack_events as events_route
from config import config
from core.database.database import get_db
from services import slack_events
from tests.helpers_prd314_slack import (  # noqa: F401  (fixtures)
    BOT_USER,
    INSTALLER,
    TEAM,
    connect,
    direct_message,
    new_workspace,
    row_of,
    signed,
    slack,
    slack_app,
    slack_db,
    slack_tables,
)

ADDRESS = events_route.SLACK_EVENTS_ROUTE


@pytest.fixture
def client(slack_db, slack_app):  # noqa: F811
    app = FastAPI()
    app.include_router(events_route.router)
    app.dependency_overrides[get_db] = lambda: slack_db
    return TestClient(app)


@pytest.fixture
def connected(slack_db, slack_app):  # noqa: F811
    ws = new_workspace(slack_db)
    return connect(slack_db, ws)


def _jobs(db) -> list:
    return db.execute(text("SELECT workspace_id, payload FROM jobs.jobs WHERE kind = 'slack.event'")).fetchall()


# ------------------------------------------------------------------ the signature


@pytest.mark.parametrize("how", [
    {"secret": "placeholder-wrong"}, {"at": time.time() - 3600}, {"at": time.time() + 3600},
], ids=["wrong secret", "stale", "from the future"])
def test_a_bad_or_stale_signature_is_refused(client, connected, slack_db, how):  # noqa: F811
    assert client.post(ADDRESS, **signed(direct_message(), **how)).status_code == 401
    assert _jobs(slack_db) == []


def test_a_missing_signature_is_refused_even_for_the_address_check(client, slack_db):  # noqa: F811
    for body in (direct_message(), {"type": "url_verification", "challenge": "abc"}):
        assert client.post(ADDRESS, json=body).status_code == 401
    assert _jobs(slack_db) == []


def test_with_no_signing_secret_everything_is_refused(client, monkeypatch):
    monkeypatch.setattr(config, "SLACK_SIGNING_SECRET", "")
    assert client.post(ADDRESS, **signed(direct_message(), secret="")).status_code == 401


def test_the_signature_is_checked_before_the_body_is_parsed(client):
    assert client.post(ADDRESS, **signed(b"not json", secret="placeholder-wrong")).status_code == 401
    assert client.post(ADDRESS, **signed(b"not json")).status_code == 400


def test_slacks_address_check_is_answered_once_signed(client):
    answer = client.post(ADDRESS, **signed({"type": "url_verification", "challenge": "abc"}))
    assert (answer.status_code, answer.json()) == (200, {"challenge": "abc"})


# ------------------------------------------------------------------ what is queued


def test_a_message_is_acknowledged_and_queued_for_its_workspace_without_being_worked_on(
        client, connected, slack_db, monkeypatch):  # noqa: F811
    async def never(*args, **kwargs):
        raise AssertionError("the work ran before Slack was answered")

    monkeypatch.setattr("api.webhooks.process_inbound_message", never)
    started = time.monotonic()
    answer = client.post(ADDRESS, **signed(direct_message("What is on today?")))
    assert (answer.status_code, answer.json()) == (200, {"ok": True})
    assert time.monotonic() - started < 3
    [job] = _jobs(slack_db)
    assert job.workspace_id == row_of(slack_db, connected.channel_id).workspace_id
    assert job.payload["body"]["event"]["text"] == "What is on today?"
    assert "placeholder-old-style-value" not in json.dumps(job.payload)


def test_a_message_that_cannot_be_saved_is_an_error_whose_log_has_none_of_its_words(
        client, connected, monkeypatch, caplog):  # noqa: F811
    def refused(db, kind, payload, **_kwargs):
        raise OperationalError("INSERT INTO jobs.jobs", {"payload": json.dumps(payload)}, Exception("no room"))

    monkeypatch.setattr(slack_events, "enqueue", refused)
    answer = client.post(ADDRESS, **signed(direct_message("What is on today?")))
    assert (answer.status_code, answer.json()) == (500, {"detail": events_route.NOT_SAVED})
    assert "OperationalError" in caplog.text and "What is on today?" not in caplog.text


def test_slacks_retry_queues_nothing(connected, slack_db):  # noqa: F811
    body = direct_message()
    assert slack_events.accept_event(slack_db, body) == slack_events.QUEUED
    assert slack_events.accept_event(slack_db, body) == slack_events.DUPLICATE
    assert len(_jobs(slack_db)) == 1


def test_an_unknown_team_is_answered_and_nothing_is_queued(client, slack_db):  # noqa: F811
    assert client.post(ADDRESS, **signed(direct_message())).status_code == 200
    assert _jobs(slack_db) == []


def test_an_event_of_another_slack_app_is_ignored(connected, slack_db):  # noqa: F811
    body = {**direct_message(), "api_app_id": "A0EXAMPLE9"}
    assert slack_events.accept_event(slack_db, body) == slack_events.IGNORED


@pytest.mark.parametrize("event", [
    {"user": BOT_USER}, {"bot_id": "B0EXAMPLE1"}, {"subtype": "bot_message"}, {"user": "USLACKBOT"},
    {"subtype": "message_changed"}, {"subtype": "message_deleted"}, {"user": None}, {"channel_type": "channel"},
], ids=["itself", "another bot", "a bot message", "Slackbot", "an edit", "a deletion", "nobody", "a whole channel"])
def test_only_a_persons_message_to_the_bot_counts(connected, slack_db, event):  # noqa: F811
    assert slack_events.accept_event(slack_db, direct_message(**event)) == slack_events.IGNORED
    assert _jobs(slack_db) == []


def test_a_mention_is_queued_without_the_bots_own_name(connected, slack_db):  # noqa: F811
    body = direct_message(f"<@{BOT_USER}> book a table", type="app_mention", channel_type=None, channel="C0EXAMPLE1")
    assert slack_events.accept_event(slack_db, body) == slack_events.QUEUED
    assert _jobs(slack_db)[0].payload["body"]["event"]["text"] == "book a table"


@pytest.mark.parametrize("event", [{}, {"blocks": [], "attachments": []}, {"blocks": [{"type": "divider"}]}])
def test_an_event_with_no_words_and_no_file_is_not_queued(connected, slack_db, event):  # noqa: F811
    assert slack_events.accept_event(slack_db, direct_message("", **event)) == slack_events.IGNORED
    assert _jobs(slack_db) == []


# ------------------------------------------------------------------ who Automatos's own messages go to


def test_an_inbound_message_never_changes_where_automatoss_own_messages_go(
        connected, slack_db, monkeypatch):  # noqa: F811
    from tests.test_prd314_slack_event_work import run_message

    run_message(slack_db, connected.channel_id, direct_message("hello", channel="D0EXAMPLE9"), monkeypatch)
    assert row_of(slack_db, connected.channel_id).metadata_["default_target"] == INSTALLER


# ------------------------------------------------------------------ removed in Slack


@pytest.mark.parametrize("event", [
    {"type": "app_uninstalled"}, {"type": "tokens_revoked", "tokens": {"bot": [BOT_USER]}},
], ids=["uninstalled", "revoked"])
def test_removing_the_app_in_slack_disconnects_the_channel(connected, slack_db, event):  # noqa: F811
    body = {**direct_message(), "event": event, "event_time": int(time.time()) + 5}
    assert slack_events.accept_event(slack_db, body) == slack_events.DISCONNECTED
    row = row_of(slack_db, connected.channel_id)
    assert (row.status, row.slack_team_id) == ("inactive", None)
    assert "bot_token_encrypted" not in row.config
    actions = slack_db.execute(text("SELECT action FROM audit_logs WHERE workspace_id = CAST(:w AS uuid)"),
                               {"w": str(row.workspace_id)}).scalars().all()
    assert "channels:slack_removed_in_slack" in actions
    assert slack_events.accept_event(slack_db, direct_message()) == slack_events.IGNORED


@pytest.mark.parametrize("body", [
    {"event": {"type": "tokens_revoked", "tokens": {"oauth": ["U0EXAMPLEW"]}}},
    {"event": {"type": "app_uninstalled"}, "event_time": 1700000000},
], ids=["a person's token", "older than the connection"])
def test_a_removal_that_is_not_about_this_token_changes_nothing(connected, slack_db, body):  # noqa: F811
    slack_events.accept_event(slack_db, {**direct_message(), **body})
    row = row_of(slack_db, connected.channel_id)
    assert (row.status, row.slack_team_id) == ("active", TEAM)


def test_a_removal_is_judged_on_the_row_as_it_is_now(connected, slack_db):  # noqa: F811
    """A reconnect that finished after the event's first read: its newer time is what the event is held to."""
    stale = row_of(slack_db, connected.channel_id)
    slack_db.execute(text(
        "UPDATE channel_connections SET metadata = CAST(jsonb_set(CAST(metadata AS jsonb), '{installed_at}', "
        "to_jsonb(CAST(:later AS bigint))) AS json) WHERE CAST(id AS TEXT) = :id"),
        {"later": int(time.time()) + 3600, "id": connected.channel_id})
    event = slack_events.read_event({**direct_message(), "event": {"type": "app_uninstalled"},
                                     "event_time": int(time.time()) + 5})
    assert slack_events._disconnect(slack_db, stale, event) == slack_events.IGNORED


def test_a_test_after_the_removal_does_not_make_the_removal_old(connected, slack_db):  # noqa: F811
    """A Test that Slack answered before the app was removed, saved afterwards, moves ``last_verified``."""
    slack_db.execute(text("UPDATE channel_connections SET last_verified = NOW() + INTERVAL '1 hour' "
                          "WHERE CAST(id AS TEXT) = :id"), {"id": connected.channel_id})
    slack_db.commit()
    body = {**direct_message(), "event": {"type": "app_uninstalled"}, "event_time": int(time.time()) + 5}
    assert slack_events.accept_event(slack_db, body) == slack_events.DISCONNECTED
