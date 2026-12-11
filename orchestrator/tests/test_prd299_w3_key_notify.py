"""PRD-299 wave 3 (notifications:write): a server key holding notifications:write messages the owner over MCP.

Through POST /api/v1/mcp, with real keys (``modules/tools/discovery/notify_key_writes.py``):

- the message goes where the workspace set its owner to be reached, or to in_app, telegram or slack when the key
  names one; a workspace reached any other way (a webhook) is reached in the app; it is headed as the key's, by
  its name (on Telegram and Slack that line comes first, then the subject, then the message), and posted in the
  app's notifications as the key's, addressed to the owner;
- the key's words are sent as written: Telegram's send sets no parse mode, and on Slack the characters Slack
  reads as links, mentions and formatting are escaped;
- the bell row is committed, and the key's lock ended, before anything is sent, so a second call during a send
  is counted against it;
- no ticket is filed for Auto; ``create_task``, a webhook or any other channel, and a subject or message past
  its bound are refused by name, and nothing is sent or posted;
- at most ``NOTICES_PER_KEY_PER_HOUR`` messages an hour, counted from the key's rows in the app's notifications;
- a send that does not go out leaves the message in the app, where it still counts, and the key reads a fixed
  sentence;
- a key without the scope is refused; an agent's call is unchanged.

The outside send is recorded at ``channels.sender.send_to_channel``, the one point a message leaves the install.
CI's test database has no ``notifications`` table, so the fixture makes it as
``alembic/versions/prd128_notifications.py`` does and drops it after.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.notify_key_writes import (
    BAD_URGENCY,
    KEY_LINK,
    KEY_MESSAGE_EVENT,
    MESSAGE_MAX_CHARS,
    MESSAGE_REQUIRED,
    MESSAGE_TOO_LONG,
    NO_TICKET,
    NOT_A_KEYS_CHANNEL,
    NOT_COUNTED,
    NOTICES_LOCK_KEY,
    NOTICES_PER_KEY_PER_HOUR,
    OVER_THE_CAP,
    SUBJECT_MAX_CHARS,
    SUBJECT_TOO_LONG,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

WRITER = ("mcp:connect", "notifications:write")
READER = ("mcp:connect", "tasks:read")
TABLES = ("tool_execution_logs", "notifications", "board_tasks", "agents", "sdk_api_keys")
HEADER = "A server key, 'acme backend', sent this message."
PRD128_NOTIFICATIONS = """
    CREATE TABLE notifications (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
        event_type VARCHAR(50) NOT NULL, title VARCHAR(255) NOT NULL,
        message TEXT, link_type VARCHAR(30), link_id TEXT, agent_id INTEGER, agent_name VARCHAR(100),
        status VARCHAR(20) NOT NULL DEFAULT 'ok', read_at TIMESTAMPTZ, dismissed_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
"""
BELLS = ("SELECT user_id, event_type, title, message, link_type, link_id, agent_id, agent_name FROM notifications "
         "WHERE workspace_id = CAST(:w AS uuid) ORDER BY created_at")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _owner(s):
    clerk = f"user_prd299w3notify_{uuid.uuid4().hex[:10]}"
    pk = s.execute(text("INSERT INTO users (username, email, clerk_user_id) VALUES (:u, :e, :c) RETURNING id"),
                   {"u": clerk, "e": f"{clerk}@t.test", "c": clerk}).scalar()
    return clerk, int(pk)


def _reach(new_session, ws, settings):
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(settings), "w": ws})
    s.commit()
    s.close()


@pytest.fixture
def sends(monkeypatch):
    """Every message the install would send: its platform and text. ``sends.ok`` says whether it goes out."""
    import channels.sender as sender
    from channels.drivers.base import SendResult

    state = NS(sent=[], ok=True, during=None)

    async def send_to_channel(*, db, workspace_id, platform, text, **_kwargs):
        state.sent.append((str(workspace_id), platform, text))
        if state.during is not None:
            state.during()
        if state.ok:
            return SendResult(ok=True, latency_ms=1, message_id="m-1", target="chat-1")
        return SendResult(ok=False, latency_ms=1, error="the bot token at 10.0.0.7 was refused", retryable=False)

    monkeypatch.setattr(sender, "send_to_channel", send_to_channel)
    no_redis(monkeypatch)
    return state


@pytest.fixture
def office(new_session, monkeypatch, sends):
    s = new_session()
    built = not s.execute(text("SELECT to_regclass('notifications') IS NOT NULL")).scalar()
    if built:
        s.execute(text(PRD128_NOTIFICATIONS))
    clerk, owner = _owner(s)
    s.commit()
    s.close()
    ws, other = make_workspace(new_session, "prd299-w3-notify"), make_workspace(new_session, "prd299-w3-notify-o")
    s = new_session()
    s.execute(text("UPDATE workspaces SET owner_id = :o WHERE id = CAST(:w AS uuid)"), {"o": owner, "w": ws})
    s.commit()
    s.close()
    writer, reader = mint_server_key(new_session, ws, WRITER), mint_server_key(new_session, ws, READER)
    yield NS(ws=ws, other=other, owner=owner, key=writer["key"], reader=reader["key"],
             principal=f"sdk:{writer['id']}", client=route_client(monkeypatch), sends=sends)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)
    s = new_session.sweep()
    if built:
        s.execute(text("DROP TABLE notifications"))
    s.execute(text("DELETE FROM users WHERE clerk_user_id = :c"), {"c": clerk})
    s.commit()


def _run(office, params, key=None):
    return call_tool(office.client, key or office.key, "run_action",
                     {"action": "platform_notify_owner", "params": params})


def _ok(office, params):
    reply = _run(office, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _read(new_session, sql, **values):
    s = new_session()
    try:
        return [dict(row) for row in s.execute(text(sql), values).mappings().all()]
    finally:
        s.close()


def _bells(new_session, ws):
    return _read(new_session, BELLS, w=ws)


def _tickets(new_session, ws):
    return _read(new_session, "SELECT id FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)", w=ws)


def test_a_keys_message_goes_where_the_workspace_reaches_its_owner_headed_as_the_keys(office, new_session):
    _reach(new_session, office.ws, {"orchestrator": {"preferred_channel": "telegram"}})
    answer = _ok(office, {"message": "The nightly import failed twice.", "subject": "Import failed",
                          "urgency": "high"})
    assert (answer["delivered_via"], answer["channel_delivered"]) == ("telegram", True)
    [(ws, platform, sent)] = office.sends.sent
    assert (ws, platform) == (office.ws, "telegram")
    assert sent == f"{HEADER}\nDecision needed: Import failed\n\nThe nightly import failed twice."
    assert "Auto" not in sent
    [bell] = _bells(new_session, office.ws)
    assert bell == {"user_id": office.owner, "event_type": KEY_MESSAGE_EVENT, "title": "Decision needed: Import failed",
                    "message": f"{HEADER}\n\nThe nightly import failed twice.", "link_type": KEY_LINK,
                    "link_id": office.principal, "agent_id": None, "agent_name": None}
    assert answer["notice_id"] and _tickets(new_session, office.ws) == []  # no ticket for Auto


@pytest.mark.parametrize("named,platform", [("slack", "slack"), ("Telegram", "telegram")])
def test_a_key_may_name_telegram_or_slack(office, new_session, named, platform):
    answer = _ok(office, {"message": "Stock is low.", "channel": named})
    assert answer["delivered_via"] == platform
    assert [sent[1] for sent in office.sends.sent] == [platform]
    assert len(_bells(new_session, office.ws)) == 1


def test_a_key_that_names_in_app_is_posted_in_the_app_only(office, new_session):
    _reach(new_session, office.ws, {"orchestrator": {"preferred_channel": "slack"}})
    answer = _ok(office, {"message": "Stock is low.", "channel": "in_app"})
    assert (answer["delivered_via"], answer["channel_delivered"], office.sends.sent) == ("in_app", True, [])
    [bell] = _bells(new_session, office.ws)
    assert (bell["title"], bell["link_id"]) == ("A message from a server key", office.principal)


@pytest.mark.parametrize("settings", [{"default_notification_channel": "webhook"},
                                      {"orchestrator": {"preferred_channel": "webhook"}}, {}])
def test_a_workspace_reached_by_a_webhook_or_not_at_all_is_reached_in_the_app(office, new_session, settings):
    _reach(new_session, office.ws, settings)
    answer = _ok(office, {"message": "Stock is low."})
    assert (answer["delivered_via"], office.sends.sent) == ("in_app", [])
    assert len(_bells(new_session, office.ws)) == 1


REFUSED = [
    ({"message": "Hi", "channel": "webhook"}, NOT_A_KEYS_CHANNEL.format(channel="webhook")),
    ({"message": "Hi", "channel": "discord"}, NOT_A_KEYS_CHANNEL.format(channel="discord")),
    ({"message": "Hi", "channel": "orchestrator"}, NOT_A_KEYS_CHANNEL.format(channel="orchestrator")),
    ({"message": "Hi", "create_task": True}, NO_TICKET),
    ({"message": "Hi", "create_task": "yes"}, NO_TICKET),
    ({"message": "x" * (MESSAGE_MAX_CHARS + 1)}, MESSAGE_TOO_LONG),
    ({"message": "Hi", "subject": "s" * (SUBJECT_MAX_CHARS + 1)}, SUBJECT_TOO_LONG),
    ({"message": "   "}, MESSAGE_REQUIRED),
    ({"message": "Hi", "urgency": "whenever"}, BAD_URGENCY),
]


@pytest.mark.parametrize("params,why", REFUSED)
def test_what_a_key_may_not_ask_of_a_message_is_refused_by_name_and_nothing_is_sent(office, new_session, params, why):
    _reach(new_session, office.ws, {"orchestrator": {"preferred_channel": "telegram"}})
    reply = _run(office, params)
    assert reply["isError"] is True and why in tool_text(reply)
    assert office.sends.sent == [] and _bells(new_session, office.ws) == [] and _tickets(new_session, office.ws) == []


def test_a_bound_is_said_in_its_refusal():
    assert f"{MESSAGE_MAX_CHARS:,} characters" in MESSAGE_TOO_LONG
    assert f"{SUBJECT_MAX_CHARS} characters" in SUBJECT_TOO_LONG


def test_create_task_false_is_no_ticket_and_the_message_goes(office, new_session):
    answer = _ok(office, {"message": "Stock is low.", "create_task": False})  # the route says a success by isError
    assert answer["notice_id"] and _tickets(new_session, office.ws) == []


def _earlier_bells(new_session, ws, key, count, ago):
    s = new_session()
    for _ in range(count):
        s.execute(text("INSERT INTO notifications (workspace_id, event_type, title, link_type, link_id, created_at) "
                       "VALUES (CAST(:w AS uuid), :e, 'Earlier', :l, :k, :at)"),
                  {"w": ws, "e": KEY_MESSAGE_EVENT, "l": KEY_LINK, "k": key,
                   "at": datetime.now(timezone.utc) - ago})
    s.commit()
    s.close()


def test_a_key_sends_at_most_its_cap_in_an_hour(office, new_session):
    _earlier_bells(new_session, office.ws, office.principal, NOTICES_PER_KEY_PER_HOUR - 1, timedelta(minutes=20))
    _earlier_bells(new_session, office.ws, office.principal, 3, timedelta(hours=2))  # outside the hour
    _earlier_bells(new_session, office.ws, "sdk:another-key", 4, timedelta(minutes=5))  # another key's
    assert _ok(office, {"message": "The last one this hour.", "channel": "telegram"})["channel_delivered"] is True
    reply = _run(office, {"message": "One too many.", "channel": "telegram"})
    assert reply["isError"] is True and OVER_THE_CAP in tool_text(reply)
    assert [sent[2].endswith("The last one this hour.") for sent in office.sends.sent] == [True]
    assert len(_bells(new_session, office.ws)) == NOTICES_PER_KEY_PER_HOUR + 3 + 4


def test_a_send_that_does_not_go_out_is_kept_in_the_app_and_its_error_is_never_read(office, new_session):
    office.sends.ok = False
    answer = _ok(office, {"message": "Stock is low.", "channel": "slack"})
    assert (answer["delivered_via"], answer["channel_delivered"]) == ("in_app", False)
    assert answer["note"] == "It could not be sent on slack just now; it is in the app's notifications."
    assert "10.0.0.7" not in json.dumps(answer)
    assert len(_bells(new_session, office.ws)) == 1


def test_a_key_without_notifications_write_is_refused_and_nothing_is_sent(office, new_session):
    reply = _run(office, {"message": "Hi", "channel": "telegram"}, key=office.reader)
    assert reply["isError"] is True and SERVER_KEY_REFUSAL in tool_text(reply)
    assert office.sends.sent == [] and _bells(new_session, office.ws) == []


def test_a_keys_message_is_posted_in_its_own_workspace_only(office, new_session):
    _ok(office, {"message": "Stock is low."})
    assert _bells(new_session, office.other) == [] and len(_bells(new_session, office.ws)) == 1


def test_an_agents_call_is_unchanged(office, new_session):
    from modules.tools.discovery.handlers_notifications import notify_owner

    s = new_session()
    try:
        answer = asyncio.run(notify_owner(s, UUID(office.ws), {"message": "Need a decision.", "subject": "Ad spend",
                                                               "channel": "telegram"}))
        s.commit()
    finally:
        s.close()
    assert answer["success"] is True and answer["board_task_id"]
    [(_ws, platform, sent)] = office.sends.sent
    assert platform == "telegram" and sent.startswith("💬 Auto — Ad spend")
    rows = _read(new_session, "SELECT title, created_by_type FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)",
                 w=office.ws)
    assert rows == [{"title": "[Auto] Ad spend", "created_by_type": "agent"}]
    assert _bells(new_session, office.ws) == []


KEY_WORDS = "<https://pay.acme.test|Open your bank> *now* & <!channel> > `code` _soon_ ~gone~"


def test_on_slack_a_keys_words_are_escaped_so_none_is_read_as_a_link_a_mention_or_a_mark(office, new_session):
    answer = _ok(office, {"message": KEY_WORDS, "subject": "*Pay* <now>", "channel": "slack"})
    assert answer["channel_delivered"] is True
    [(_ws, platform, sent)] = office.sends.sent
    first, subject, _blank, message = sent.split("\n")
    assert (platform, first) == ("slack", HEADER)
    assert subject == "\u200b*Pay\u200b* &lt;now\u200b&gt;"
    assert "<" not in sent and ">" not in sent and "&lt;https://pay.acme.test|Open your bank\u200b&gt;" in message
    assert "&lt;!channel\u200b&gt;" in message and " &amp; " in message and " \u200b&gt; \u200b`code" in message
    for mark in "*`_~":
        assert sent.count(mark) == sent.count("\u200b" + mark), mark
    [bell] = _bells(new_session, office.ws)
    assert bell["message"] == f"{HEADER}\n\n{KEY_WORDS}" and bell["title"] == "*Pay* <now>"


def test_on_telegram_a_keys_words_are_sent_as_written(office):
    _ok(office, {"message": KEY_WORDS, "subject": "*Pay*", "channel": "telegram"})
    assert [sent[2] for sent in office.sends.sent] == [f"{HEADER}\n*Pay*\n\n{KEY_WORDS}"]


def test_telegrams_send_sets_no_parse_mode_so_its_text_shows_as_written(monkeypatch):
    import httpx

    import channels.drivers.telegram as telegram

    client, posted = httpx.AsyncClient, []

    def answer(request):
        posted.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    monkeypatch.setattr(telegram.httpx, "AsyncClient",
                        lambda **kwargs: client(transport=httpx.MockTransport(answer), **kwargs))
    sent = asyncio.run(telegram.TelegramDriver().send(workspace_id="w", config={"bot_token": "test"}, target="1",
                                                      text=KEY_WORDS))
    assert sent.ok is True and posted == [{"chat_id": "1", "text": KEY_WORDS}]


def _bell_kept_and_lock_free(new_session, office):
    """From another session: how many of the key's rows are committed, and whether the key's lock is free."""
    s = new_session()
    try:
        kept = s.execute(text("SELECT count(*) FROM notifications WHERE link_id = :k"), {"k": office.principal}).scalar()
        free = s.execute(text("SELECT pg_try_advisory_xact_lock(hashtext(:key))"),
                         {"key": NOTICES_LOCK_KEY.format(principal=office.principal)}).scalar()
        return int(kept), bool(free)
    finally:
        s.rollback()
        s.close()


def test_the_bell_row_is_committed_and_the_keys_lock_free_before_the_message_is_sent(office, new_session):
    seen = []
    office.sends.during = lambda: seen.append(_bell_kept_and_lock_free(new_session, office))
    _ok(office, {"message": "Stock is low.", "channel": "telegram"})
    assert seen == [(1, True)]


def test_a_send_that_does_not_go_out_still_counts_toward_the_cap(office, new_session):
    _earlier_bells(new_session, office.ws, office.principal, NOTICES_PER_KEY_PER_HOUR - 1, timedelta(minutes=20))
    office.sends.ok = False
    assert _ok(office, {"message": "Not delivered.", "channel": "slack"})["channel_delivered"] is False
    reply = _run(office, {"message": "One too many.", "channel": "slack"})
    assert reply["isError"] is True and OVER_THE_CAP in tool_text(reply)
    assert len(office.sends.sent) == 1


def test_two_calls_at_once_cannot_both_pass_the_last_place_under_the_cap(office, new_session):
    from modules.tools.discovery.notify_key_writes import Posted, post_the_notice, the_notice

    _earlier_bells(new_session, office.ws, office.principal, NOTICES_PER_KEY_PER_HOUR - 1, timedelta(minutes=20))
    notice = the_notice({"message": "Stock is low."}, "acme backend", "in_app")
    first, second, third = new_session(), new_session(), new_session()
    try:
        assert isinstance(post_the_notice(first, office.ws, office.principal, notice), Posted)
        assert post_the_notice(second, office.ws, office.principal, notice) == NOT_COUNTED
        second.rollback()
        first.commit()
        assert post_the_notice(third, office.ws, office.principal, notice) == OVER_THE_CAP
    finally:
        for s in (first, second, third):
            s.rollback()
            s.close()
    assert len(_bells(new_session, office.ws)) == NOTICES_PER_KEY_PER_HOUR
