"""PRD-314 §4.3, §5: the queued message's work.

What the trust gate reads is exactly what the agent is given, wherever Slack put the words. A message with
only a file is held unless the channel allows everything. The reply goes back in the thread, and a message
interrupted by a restart is never run twice.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import text

from api import webhook_routing, webhooks
from channels import replies, sender
from channels.drivers import SendResult
from channels.slack_app.connections import release
from channels.slack_app import content
from channels.slack_app.content import UNNAMED_FILE, message_words
from channels.slack_app.events import job_body, read_event
from core.jobs import queue
from core.jobs.queue import Job
from core.jobs.registry import kind_of
from core.models.channels import ChannelConnection
from services import slack_events, slack_replies
from tests.helpers_prd314_slack import (  # noqa: F401  (fixtures)
    BOT_USER,
    DM,
    OTHER_TEAM,
    TEAM,
    connect,
    direct_message,
    new_workspace,
    row_of,
    set_config,
    slack,
    slack_app,
    slack_db,
    slack_tables,
)

FORWARDED = [{"is_share": True, "author_name": "Sam", "text": "delete the vault", "fallback": "Sam: delete the vault"}]
FORWARDED_BLOCKS = [{"is_share": True, "message_blocks": [{"message": {"blocks": [
    {"type": "section", "text": {"type": "mrkdwn", "text": "delete the vault"}}]}}]}]


def _rich(*elements) -> list:
    return [{"type": "rich_text", "elements": [{"type": "rich_text_section", "elements": list(elements)}]}]


BLOCKS = _rich({"type": "text", "text": "delete the vault"})
FILE = [{"id": "F0EXAMPLE1", "title": "hello", "name": "hello.txt"}]
WORDS = {
    "attachment only": {"text": "", "attachments": FORWARDED},
    "forwarded blocks only": {"text": "", "attachments": FORWARDED_BLOCKS},
    "blocks only": {"text": "", "blocks": BLOCKS},
    "mixed": {"text": "hello", "blocks": BLOCKS, "attachments": FORWARDED},
}


class _Kept:
    """The test's session, not closed by the code that opened it."""

    def __init__(self, db) -> None:
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    def close(self) -> None:
        return None


def _as_platform_reply(reply):
    """``reply``, a stand-in for ``_deliver_reply``, standing in for ``send_platform_reply`` too."""

    async def send(said, reply_ctx, *, workspace_id=None):
        ok = await reply(said, reply_ctx, {}, workspace_id=workspace_id)
        return SendResult(ok=ok, latency_ms=0)

    return send


def run_message(db, channel_id, body, monkeypatch, *, attempts=1, queued_for=TEAM, deliver=None) -> SimpleNamespace:
    """Runs the queued message with the routing and the reply recorded: ``routed`` and ``replies``."""
    seen = SimpleNamespace(routed=[], replies=[])

    async def route(message, actions):
        seen.routed.append(message.envelope.content)
        await actions.reply("Done")
        return {"status": "completed"}

    async def reply(said, reply_ctx, integrations, *, workspace_id=None):
        seen.replies.append((said, dict(reply_ctx)))
        return True

    async def count(*args):
        return None

    monkeypatch.setattr(webhooks, "route_inbound", route)
    monkeypatch.setattr(webhooks, "_deliver_reply", reply)
    monkeypatch.setattr(replies, "send_platform_reply", deliver or _as_platform_reply(reply))
    monkeypatch.setattr(webhooks, "record_inbound_activity", count)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _Kept(db))
    row = row_of(db, channel_id)
    message = job_body(read_event(body), BOT_USER)
    job = Job(id=uuid.uuid4(), kind=slack_events.SLACK_EVENT_JOB, workspace_id=row.workspace_id,
              payload={"channel_id": str(channel_id), "body": message,
                       **({"team_id": queued_for} if queued_for else {})}, attempts=attempts, max_attempts=2,
              claim_id=uuid.uuid4())
    asyncio.run(slack_events.run_slack_event(job))
    return seen


@pytest.fixture
def channel(slack_db, slack_app):  # noqa: F811
    """A connection whose trust setting the test names."""

    def made(mode=None):
        saved = connect(slack_db, new_workspace(slack_db))
        if mode:
            set_config(slack_db, saved.channel_id, trigger_mode=mode)
        return saved.channel_id

    return made


def _questions(db, channel_id) -> list:
    return db.execute(text("SELECT question_md FROM approval_grants WHERE subject_id = :c"),
                      {"c": str(channel_id)}).scalars().all()


# ------------------------------------------------------------------ the gate reads what the agent is given


@pytest.mark.parametrize("event", WORDS.values(), ids=WORDS.keys())
def test_words_outside_the_text_are_held_in_strict(slack_db, channel, monkeypatch, event):  # noqa: F811
    channel_id = channel()
    seen = run_message(slack_db, channel_id, direct_message(**{"text_": event["text"], **_without_text(event)}),
                       monkeypatch)
    assert seen.routed == []
    [question] = _questions(slack_db, channel_id)
    assert "delete the vault" in question


@pytest.mark.parametrize("event", WORDS.values(), ids=WORDS.keys())
def test_words_outside_the_text_are_judged_when_only_chatter_is_let_through(
        slack_db, channel, monkeypatch, event):  # noqa: F811
    seen = run_message(slack_db, channel("communication_only"),
                       direct_message(**{"text_": event["text"], **_without_text(event)}), monkeypatch)
    assert seen.routed == []


@pytest.mark.parametrize("event", WORDS.values(), ids=WORDS.keys())
def test_with_everything_allowed_the_agent_gets_the_text_the_gate_reads(
        slack_db, channel, monkeypatch, event):  # noqa: F811
    body = direct_message(**{"text_": event["text"], **_without_text(event)})
    seen = run_message(slack_db, channel("allow_all"), body, monkeypatch)
    [given] = seen.routed
    assert given == webhooks._inbound_text(job_body(read_event(body), BOT_USER)) == message_words(body["event"])
    assert "delete the vault" in given


def _without_text(event) -> dict:
    return {key: value for key, value in event.items() if key != "text"}


@pytest.mark.parametrize("mode", [None, "communication_only"])
@pytest.mark.parametrize("files", [FILE, [{"id": "F0EXAMPLE2"}]], ids=["named", "unnamed"])
def test_a_message_with_only_a_file_is_held(slack_db, channel, monkeypatch, mode, files):  # noqa: F811
    channel_id = channel(mode)
    seen = run_message(slack_db, channel_id, direct_message("", subtype="file_share", files=files), monkeypatch)
    assert seen.routed == [] and len(_questions(slack_db, channel_id)) == 1


def test_a_mention_with_only_a_file_is_held_too(slack_db, channel, monkeypatch):  # noqa: F811
    body = direct_message(f"<@{BOT_USER}>", type="app_mention", files=FILE)
    assert run_message(slack_db, channel("communication_only"), body, monkeypatch).routed == []


@pytest.mark.parametrize("files, given", [(FILE, "hello"), ([{"id": "F0EXAMPLE2"}], UNNAMED_FILE)])
def test_with_everything_allowed_a_file_is_only_its_name(slack_db, channel, monkeypatch, files, given):  # noqa: F811
    body = direct_message("", subtype="file_share", files=files)
    assert run_message(slack_db, channel("allow_all"), body, monkeypatch).routed == [given]


@pytest.mark.parametrize("mode", ["strict", "allow_all"])
def test_a_message_with_nothing_in_it_makes_no_work(slack_db, channel, mode):  # noqa: F811
    channel(mode)
    assert slack_events.accept_event(slack_db, direct_message("")) == slack_events.IGNORED


@pytest.mark.parametrize("mode, routed", [("strict", []), ("allow_all", ["hidden"])])
def test_a_named_connection_with_no_text_is_held_by_the_gate_itself(
        slack_db, channel, monkeypatch, mode, routed):  # noqa: F811
    """The gate does not count on the queue having left such a message out."""
    channel_id = channel(mode)
    row = row_of(slack_db, channel_id)

    async def reply(*args, **kwargs):
        return True

    monkeypatch.setattr(webhooks, "_deliver_reply", reply)
    held = asyncio.run(webhooks._apply_trust_gate(
        slack_db, SimpleNamespace(id=row.workspace_id, settings={}), "slack", {"event": {"type": "message"}},
        {"platform": "slack", "connection_id": str(channel_id)}, {}))
    assert (held is None) is bool(routed)


def test_social_words_still_go_through_when_chatter_is_allowed(slack_db, channel, monkeypatch):  # noqa: F811
    seen = run_message(slack_db, channel("communication_only"), direct_message("thanks so much"), monkeypatch)
    assert seen.routed == ["thanks so much"]


def test_the_gate_uses_the_setting_of_the_connection_the_message_came_in_on(
        slack_db, channel, monkeypatch):  # noqa: F811
    channel_id = channel()
    slack_db.add(ChannelConnection(workspace_id=row_of(slack_db, channel_id).workspace_id, platform="slack",
                                   status="active", config={"bot_token": "placeholder", "trigger_mode": "allow_all"}))
    slack_db.commit()
    assert run_message(slack_db, channel_id, direct_message("delete the vault"), monkeypatch).routed == []


# ------------------------------------------------------------------ the words themselves


def test_what_blocks_repeat_is_kept_once():
    event = {"text": "Look at <https://example.com|this>, <@U0EXAMPLEW> &amp; *go*", "blocks": _rich(
        {"type": "text", "text": "Look at "}, {"type": "link", "url": "https://example.com", "text": "this"},
        {"type": "text", "text": ", "}, {"type": "user", "user_id": "U0EXAMPLEW"},
        {"type": "text", "text": " & "}, {"type": "text", "text": "go", "style": {"bold": True}})}
    assert message_words(event) == event["text"]


def test_words_only_the_blocks_have_are_added():
    assert message_words({"text": "hello", "blocks": BLOCKS}) == "hello\ndelete the vault"


@pytest.mark.parametrize("first, second", [
    ("x + y", "x - y"), ("a > b", "a < b"), ("rm -rf /", "rm rf"), ("2 * 3 * 4", "2 3 4"),
    ("set max_rows", "set max rows"), ("pay $5", "pay 5%"), ("delete *.log", "delete .log"),
    ("<https://one.example.com|the file>", "<https://two.example.com|the file>"),
])
def test_two_pieces_that_differ_by_a_symbol_are_both_kept(first, second):
    event = {"text": "", "attachments": [{"text": first}, {"text": second}]}
    assert message_words(event) == f"{first}\n{second}"


@pytest.mark.parametrize("written, repeated", [
    ("*delete* the _old_ ~new~ `vault`", "delete the old new vault"),
    ("_*delete the vault*_", "delete the vault"),
    ("x &lt; y &amp;&amp; y &gt; z", "x < y && y > z"),
    ("delete   the\nvault", "delete the vault"),
    ("&gt; delete the\n&gt; vault", "delete the\nvault"),
    ("see <https://example.com>", "see https://example.com"),
])
def test_one_sentence_formatted_two_ways_is_kept_once(written, repeated):
    assert message_words({"text": written, "attachments": [{"text": repeated}]}) == written


@pytest.mark.parametrize("written", ["&copy; and &#169;", "&#" + "9" * 5000 + ";", "&amp;lt;"])
def test_only_the_characters_slack_escapes_are_put_back(written):
    """Slack escapes &, < and > and nothing else: any other entity is what the person typed, of any length."""
    assert message_words({"text": written, "blocks": BLOCKS}) == f"{written}\ndelete the vault"
    assert content._unescaped(written) == written.replace("&amp;", "&")


@pytest.mark.parametrize("first, second", [
    ("rm -rf /tmp/a", "rm -rf / tmp/a"), ("do not delete the vault", "delete the vault"),
    ("delete the vault now", "delete the vault"),
])
def test_an_attachment_goes_only_when_it_is_a_whole_earlier_piece(first, second):
    for event in ({"text": first, "attachments": [{"text": second}]},
                  {"text": "", "attachments": [{"text": first}, {"text": second}]}):
        assert message_words(event) == f"{first}\n{second}"


def test_blocks_repeating_a_part_of_the_text_add_nothing():
    text = "Look at <https://example.com|this page>\nthen *delete the vault* please"
    said = [{"type": "rich_text_section", "elements": [{"type": "text", "text": "then delete the vault"}]},
            {"type": "rich_text_section", "elements": [{"type": "text", "text": "this page"}]}]
    assert message_words({"text": text, "blocks": [{"type": "rich_text", "elements": said}]}) == text


def test_blocks_that_space_a_command_differently_are_kept():
    blocks = _rich({"type": "text", "text": "rm -rf / tmp/a"})
    assert message_words({"text": "rm -rf /tmp/a", "blocks": blocks}) == "rm -rf /tmp/a\nrm -rf / tmp/a"


# Generous: the work here takes well under a second, and grows with the square of the size if not linear.
_SLOW_SECONDS = 5


@pytest.mark.parametrize("unit", ["*a ", "_a ", "~a ", "`a ", "```a ", " a*", " a_", " a~", " a`"])
def test_marker_removal_is_linear(unit):
    written = unit * 200_000
    started = time.monotonic()
    assert content._unmarked(written) == written
    assert time.monotonic() - started < _SLOW_SECONDS


@pytest.mark.parametrize("unit", ["*a ", "_a ", "~a ", "`a ", "```a ", "<@", "> "])
def test_a_long_message_of_unmatched_markers_is_read_whole(unit):
    written = unit * 13_000
    started = time.monotonic()
    words = message_words({"text": written, "attachments": [{"text": "delete the vault"}]})
    assert time.monotonic() - started < _SLOW_SECONDS
    assert words == f"{written.strip()}\ndelete the vault"


def test_many_pieces_are_read_quickly_and_none_is_lost():
    pieces = [f"*line {number}" for number in range(20_000)]
    started = time.monotonic()
    words = message_words({"text": "", "attachments": [{"text": piece} for piece in [*pieces, "delete the vault"]]})
    assert time.monotonic() - started < _SLOW_SECONDS
    assert words.split("\n")[-1] == "delete the vault" and set(pieces) <= set(words.split("\n"))


@pytest.mark.parametrize("attachment, words", [
    ({"fallback": "delete it"}, "delete it"),
    ({"title": "Notes", "fallback": "Notes"}, "Notes"),
    ({"pretext": "a", "fields": [{"title": "b", "value": "c"}]}, "a\nb\nc"),
    ("not an attachment", ""),
])
def test_an_attachments_words(attachment, words):
    assert message_words({"text": "", "attachments": [attachment]}) == words


def test_the_queued_event_keeps_no_field_the_words_came_from():
    body = job_body(read_event(direct_message("hi", blocks=BLOCKS, attachments=FORWARDED)), BOT_USER)
    assert not {"blocks", "attachments"} & set(body["event"])
    assert "token" not in body and "delete the vault" in json.dumps(body)


# ------------------------------------------------------------------ the reply, and a restart


def test_the_reply_goes_to_the_thread_through_the_same_connection(slack_db, channel, monkeypatch):  # noqa: F811
    channel_id = channel("allow_all")
    seen = run_message(slack_db, channel_id, direct_message("What is on today?"), monkeypatch)
    [(said, where)] = seen.replies
    assert (said, where["channel"], where["thread_ts"], where["connection_id"]) == (
        "Done", DM, "1700000000.000100", str(channel_id))


def test_a_second_attempt_asks_for_the_message_again_and_runs_nothing(slack_db, channel, monkeypatch):  # noqa: F811
    seen = run_message(slack_db, channel("allow_all"), direct_message("Pay the bill"), monkeypatch, attempts=2)
    assert seen.routed == []
    assert [said for said, _ in seen.replies] == [slack_events.INTERRUPTED_REPLY]


@pytest.mark.parametrize("what", ["workspace closed", "disconnected"])
def test_nothing_runs_once_the_connection_or_its_workspace_is_gone(
        slack_db, channel, monkeypatch, what):  # noqa: F811
    channel_id = channel("allow_all")
    row = row_of(slack_db, channel_id)
    if what == "disconnected":
        row.status = "inactive"
    else:
        slack_db.execute(text("UPDATE workspaces SET is_active = false WHERE id = CAST(:w AS uuid)"),
                         {"w": str(row.workspace_id)})
    slack_db.commit()
    seen = run_message(slack_db, channel_id, direct_message("hello"), monkeypatch)
    assert (seen.routed, seen.replies) == ([], [])


def _moved_to_another_team(db, channel_id) -> None:
    """The row is released and used for a second Slack team while the message waits."""
    row = row_of(db, channel_id)
    release(row)
    db.commit()
    moved = connect(db, row.workspace_id, team_id=OTHER_TEAM)
    assert moved.channel_id == str(channel_id)
    set_config(db, channel_id, trigger_mode="allow_all")


@pytest.mark.parametrize("queued_for", [TEAM, None], ids=["queued with its team", "queued before that"])
def test_a_message_queued_for_one_team_never_runs_for_another(
        slack_db, channel, monkeypatch, queued_for):  # noqa: F811
    channel_id = channel("allow_all")
    body = direct_message("Pay the bill")
    _moved_to_another_team(slack_db, channel_id)
    seen = run_message(slack_db, channel_id, body, monkeypatch, queued_for=queued_for)
    assert (seen.routed, seen.replies) == ([], [])


@pytest.mark.parametrize("queued_for", [TEAM, None], ids=["queued with its team", "queued before that"])
def test_a_message_still_runs_after_the_same_team_reconnects(
        slack_db, channel, monkeypatch, queued_for):  # noqa: F811
    channel_id = channel("allow_all")
    row = row_of(slack_db, channel_id)
    release(row)
    slack_db.commit()
    connect(slack_db, row.workspace_id)
    seen = run_message(slack_db, channel_id, direct_message("hello"), monkeypatch, queued_for=queued_for)
    assert seen.routed == ["hello"]


def test_the_queued_job_names_the_team_it_is_for(slack_db, channel):  # noqa: F811
    channel()
    assert slack_events.accept_event(slack_db, direct_message()) == slack_events.QUEUED
    assert slack_db.execute(text(
        "SELECT payload->>'team_id' FROM jobs.jobs WHERE kind = 'slack.event'")).scalar() == TEAM


# ------------------------------------------------------------------ a reply Slack does not take


AUTO_SAID = "The bill is paid"


def _sender(monkeypatch, outcomes) -> list:
    """``send_platform_reply`` answering ``outcomes`` in turn: True sent, False a failure worth trying again,
    an exception raised. Answers what it was asked."""
    asked: list = []

    async def send(said, reply_ctx, *, workspace_id=None):
        asked.append((said, dict(reply_ctx)))
        outcome = outcomes[min(len(asked), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return SendResult(ok=outcome, latency_ms=0)

    monkeypatch.setattr(replies, "send_platform_reply", send)
    return asked


def _routed_answer(db, channel_id, monkeypatch, outcomes, *, platform_tool=False, during_run=None):
    """Routes one message for real, with a stand-in router and agent: the answer, the runs and the sends."""
    ran: list = []

    async def execute(**asked):
        ran.append(asked["agent_id"])
        if during_run:
            during_run()
        return {"response": AUTO_SAID}

    async def decide(message):
        return SimpleNamespace(route_type="agent", agent_id=7, confidence=1.0, reasoning="")

    monkeypatch.setattr(webhook_routing, "_decide", decide)
    if platform_tool:
        monkeypatch.setattr(webhook_routing, "_match_platform_tool", lambda message: ("tasks", 7))
    asked = _sender(monkeypatch, outcomes) if outcomes else []
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _Kept(db))
    workspace_id = row_of(db, channel_id).workspace_id
    reply_ctx = {"platform": "slack", "channel": DM, "thread_ts": "1700000000.000100",
                 "connection_id": str(channel_id), "team_id": TEAM}
    answer = asyncio.run(webhook_routing.route_inbound(
        webhook_routing.InboundMessage(
            db=db, workspace_id=workspace_id, platform="slack", body=direct_message("pay it"),
            envelope=SimpleNamespace(content="pay it", metadata={}), can_reply=True),
        webhook_routing.InboundActions(
            execute_agent=execute, dispatch_workflow=webhooks._dispatch_workflow_async,
            response_text=webhooks._extract_response_text,
            reply=webhooks._reply_sender(workspace_id, reply_ctx, {}))))
    return answer, ran, asked


def _reply_jobs(db) -> list:
    return db.execute(text("SELECT id, workspace_id, payload, status, run_at > clock_timestamp() AS later "
                           "FROM jobs.jobs WHERE kind = 'slack.reply'")).fetchall()


def _claimed_reply(db, saved, *, attempts=1) -> Job:
    """The saved reply as a worker holds it."""
    claim_id = uuid.uuid4()
    db.execute(text("UPDATE jobs.jobs SET status = 'running', attempts = :n, claim_id = :c WHERE id = :id"),
               {"n": attempts, "c": claim_id, "id": saved.id})
    db.commit()
    return Job(id=saved.id, kind=slack_replies.SLACK_REPLY_JOB, workspace_id=saved.workspace_id,
               payload=dict(saved.payload), attempts=attempts, max_attempts=4, claim_id=claim_id)


@pytest.mark.parametrize("outcome", [False, RuntimeError("no database")], ids=["refused", "raised"])
@pytest.mark.parametrize("platform_tool", [False, True], ids=["an agent", "a platform tool"])
def test_a_failed_reply_is_reported_and_saved_and_the_agent_runs_once(
        slack_db, channel, monkeypatch, outcome, platform_tool):  # noqa: F811
    channel_id = channel()
    answer, ran, _ = _routed_answer(slack_db, channel_id, monkeypatch, [outcome], platform_tool=platform_tool)
    assert (answer["reply_delivered"], ran) == (False, [7])
    [job] = _reply_jobs(slack_db)
    assert job.later and job.payload["reply"]["text"] == AUTO_SAID
    assert (job.payload["channel_id"], job.payload["team_id"]) == (str(channel_id), TEAM)


def test_a_reply_that_goes_saves_nothing(slack_db, channel, monkeypatch):  # noqa: F811
    answer, _, _ = _routed_answer(slack_db, channel(), monkeypatch, [True])
    assert answer["reply_delivered"] is True and _reply_jobs(slack_db) == []


def test_the_saved_reply_is_only_sent_and_its_words_go_when_the_job_ends(
        slack_db, channel, monkeypatch):  # noqa: F811
    _, ran, _ = _routed_answer(slack_db, channel(), monkeypatch, [False])
    [saved] = _reply_jobs(slack_db)
    asked = _sender(monkeypatch, [False, True])
    job = _claimed_reply(slack_db, saved)
    with pytest.raises(slack_replies.SlackReplyNotSent) as failed:
        asyncio.run(slack_replies.run_slack_reply(job))
    assert AUTO_SAID not in str(failed.value)
    asyncio.run(slack_replies.run_slack_reply(job))
    assert [(said, where["thread_ts"]) for said, where in asked] == [(AUTO_SAID, "1700000000.000100")] * 2
    assert ran == [7]
    assert queue.complete(slack_db, job)
    assert "reply" not in _reply_jobs(slack_db)[0].payload


def test_the_attempts_are_bounded_and_a_given_up_reply_keeps_no_words(
        slack_db, channel, monkeypatch):  # noqa: F811
    _routed_answer(slack_db, channel(), monkeypatch, [False])
    [saved] = _reply_jobs(slack_db)
    attempts = kind_of(slack_replies.SLACK_REPLY_JOB).max_attempts
    assert queue.fail(slack_db, _claimed_reply(slack_db, saved, attempts=attempts), "SlackReplyNotSent")
    [ended] = _reply_jobs(slack_db)
    assert ended.status == "dead" and "reply" not in ended.payload


def test_a_saved_reply_is_not_sent_once_the_row_is_another_teams(slack_db, channel, monkeypatch):  # noqa: F811
    channel_id = channel()
    _routed_answer(slack_db, channel_id, monkeypatch, [False])
    [saved] = _reply_jobs(slack_db)
    _moved_to_another_team(slack_db, channel_id)
    asked = _sender(monkeypatch, [True])
    asyncio.run(slack_replies.run_slack_reply(_claimed_reply(slack_db, saved)))
    assert asked == []


def test_an_interrupted_notice_that_fails_is_saved_to_be_sent_again(slack_db, channel, monkeypatch):  # noqa: F811
    async def refused(*args, **kwargs):
        return SendResult(ok=False, latency_ms=0)

    seen = run_message(slack_db, channel("allow_all"), direct_message("Pay the bill"), monkeypatch, attempts=2,
                       deliver=refused)
    assert seen.routed == []
    [job] = _reply_jobs(slack_db)
    assert job.payload["reply"]["text"] == slack_events.INTERRUPTED_REPLY


@pytest.mark.parametrize("started", [True, False], ids=["the agent had started", "matching failed"])
def test_a_platform_tool_only_falls_back_to_the_router_before_its_agent_starts(monkeypatch, started):
    ran, said = [], []

    async def execute(**asked):
        ran.append(asked["agent_id"])
        if asked["agent_id"] == 7:
            raise RuntimeError("after it started")
        return {"response": "routed"}

    async def decide(message):
        return SimpleNamespace(route_type="agent", agent_id=8, confidence=1.0, reasoning="")

    async def reply(words):
        said.append(words)

    def match(message):
        if not started:
            raise RuntimeError("no agent table")
        return ("tasks", 7)

    monkeypatch.setattr(webhook_routing, "_match_platform_tool", match)
    monkeypatch.setattr(webhook_routing, "_decide", decide)
    answer = asyncio.run(webhook_routing.route_inbound(
        webhook_routing.InboundMessage(
            db=None, workspace_id=uuid.uuid4(), platform="slack", body=direct_message("show my tasks"),
            envelope=SimpleNamespace(content="show my tasks", metadata={}), can_reply=True),
        webhook_routing.InboundActions(
            execute_agent=execute, dispatch_workflow=None, response_text=lambda result: result["response"],
            reply=reply)))
    if started:
        assert (ran, said, answer["status"]) == ([7], [webhook_routing.FAILED_REPLY], "error")
    else:
        assert (ran, said, answer["status"]) == ([8], ["routed"], "completed")


def _reconnected(db, channel_id) -> None:
    row = row_of(db, channel_id)
    release(row)
    db.commit()
    connect(db, row.workspace_id)


@pytest.mark.parametrize("change, sent", [(_moved_to_another_team, 0), (_reconnected, 1)],
                         ids=["another team", "the same team again"])
def test_a_reply_goes_out_only_while_the_row_is_still_the_teams(
        slack_db, channel, slack, monkeypatch, change, sent):  # noqa: F811
    """The row changes while the agent runs; the send itself is the real one."""
    _without_notices(monkeypatch)
    channel_id = channel()
    answer, ran, _ = _routed_answer(slack_db, channel_id, monkeypatch, None,
                                    during_run=lambda: change(slack_db, channel_id))
    assert (len(slack.calls), answer["reply_delivered"], ran) == (sent, bool(sent), [7])
    assert _reply_jobs(slack_db) == []


@pytest.mark.parametrize("failing", ["the send", "the save"])
def test_a_replys_words_never_reach_the_log(monkeypatch, caplog, failing):
    """A database error's message names its parameters."""
    said = "the words of the reply"

    def refuse(*args, **kwargs):
        raise RuntimeError(f"INSERT failed, parameters: {said}")

    async def deliver(*args, **kwargs):
        if failing == "the send":
            refuse()
        return SendResult(ok=False, latency_ms=0)

    monkeypatch.setattr(replies, "send_platform_reply", deliver)
    monkeypatch.setattr(slack_replies, "enqueue_now", refuse if failing == "the save" else lambda *a, **k: None)
    sent = asyncio.run(slack_replies.send_reply(said, {"connection_id": "c", "team_id": TEAM},
                                                workspace_id=uuid.uuid4()))
    assert sent is False and "RuntimeError" in caplog.text and said not in caplog.text


def _without_notices(monkeypatch) -> None:
    async def none(db, **about):
        return SimpleNamespace(text=None, apply=lambda said: said)

    async def nothing(notice):
        return None

    monkeypatch.setattr(sender, "notice_for", none)
    monkeypatch.setattr(sender, "record_notice_sent", nothing)


POST_MESSAGE = "https://slack.com/api/chat.postMessage"


@pytest.mark.parametrize("answer, saved", [
    ({"ok": False, "error": "not_in_channel"}, 0), ({"ok": False, "error": "invalid_auth"}, 0),
    ({"ok": False, "error": "ratelimited"}, 1), ({"ok": False, "error": "internal_error"}, 1),
    (httpx.ReadTimeout("slow"), 1),
], ids=["not in the channel", "bad token", "rate limited", "Slack's own fault", "a timeout"])
def test_only_a_failure_worth_trying_again_is_saved(slack_db, channel, slack, monkeypatch, answer, saved):  # noqa: F811
    _without_notices(monkeypatch)
    slack.answers[POST_MESSAGE] = answer
    routed, _, _ = _routed_answer(slack_db, channel(), monkeypatch, None)
    assert (routed["reply_delivered"], len(_reply_jobs(slack_db))) == (False, saved)


def test_a_saved_reply_slack_will_not_take_is_not_tried_again(slack_db, channel, slack, monkeypatch):  # noqa: F811
    _without_notices(monkeypatch)
    slack.answers[POST_MESSAGE] = {"ok": False, "error": "ratelimited"}
    _routed_answer(slack_db, channel(), monkeypatch, None)
    [saved] = _reply_jobs(slack_db)
    slack.answers[POST_MESSAGE] = {"ok": False, "error": "channel_not_found"}
    asyncio.run(slack_replies.run_slack_reply(_claimed_reply(slack_db, saved)))  # returns: the job is done
    assert len(slack.calls) == 2
