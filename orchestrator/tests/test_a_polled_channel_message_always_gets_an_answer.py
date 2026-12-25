"""Every message a polling channel takes is answered, and its record says what happened.

* A message with no route is told so, and is not counted as one the channel dealt with.
* A run that fails tells the person so, without the reason, and the channel's record keeps the reason.
* A reply that never reached the person is recorded as a failure.

A message at the workspace's webhook address whose run fails is told the same, and its caller is never answered
"completed". No database, no model.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

import channels.ai_notice as ai_notice
import channels.base as base
from core.models.routing import RoutingDecision

WS = str(uuid.uuid4())
REASON = "Task execution failed after 3 attempts: the provider answered 500"
FAILED = {"status": "error", "error": REASON, "agent": {"id": 12, "name": "Front desk", "type": "custom"}}


class Till(base.BaseChannelAdapter):
    """A channel whose platform and record are lists."""

    def __init__(self, takes_replies):
        super().__init__("c-1", WS, {})
        self.sent, self.beats, self.takes_replies = [], [], takes_replies

    async def start(self): ...
    async def stop(self): ...
    async def test_connection(self): return {"ok": True, "detail": ""}

    async def send_message(self, _channel_id, text, **_kwargs):
        if self.takes_replies:
            self.sent.append(text)
        return self.takes_replies

    def _emit_channel_heartbeat(self, *, success, detail=""):
        self.beats.append((success, detail))

    def _to_envelope(self, _message):
        return NS(content="menu?", source="telegram", workspace_id=WS, metadata={})


@pytest.fixture
def till(monkeypatch):
    """One message through the channel: ``take(decision)`` answers what was sent back and what was recorded."""
    world = NS(result={"status": "success", "result": "We open at 8."}, ran=[], counted=[],
               db=MagicMock(), route=AsyncMock(), takes_replies=True)

    class Factory:
        def __init__(self, db_session=None): ...

        async def execute_with_prompt(self, *, agent, **_kwargs):
            world.ran.append(agent)
            if isinstance(world.result, Exception):
                raise world.result
            return world.result

    monkeypatch.setattr("modules.agents.factory.agent_factory.AgentFactory", Factory)
    monkeypatch.setattr("services.cli_ticket_lane.is_cli_agent", lambda *_a: False)
    monkeypatch.setattr("core.security.workspace_scope.agent_in_workspace", lambda *_a: True)
    monkeypatch.setattr("core.routing.engine.UniversalRouter.route", world.route)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: world.db)
    monkeypatch.setattr(ai_notice, "notice_for", AsyncMock(return_value=ai_notice.ChannelNotice(key="k", text=None)))
    monkeypatch.setattr(ai_notice, "record_notice_sent", AsyncMock())
    monkeypatch.setattr(base, "record_channel_activity", lambda _db, connection: world.counted.append(connection))

    def take(decision):
        world.route.return_value = decision
        adapter = Till(world.takes_replies)
        asyncio.run(adapter.handle_message({"channel_id": "till", "text": "menu?"}))
        return adapter.sent, adapter.beats

    world.take = take
    return world


ROUTED = RoutingDecision(route_type="agent", agent_id=12)


def test_a_message_with_no_route_is_told_so_and_not_counted(till):
    assert till.take(None) == ([base.NO_ROUTE_REPLY], [(True, "no_route_fallback")])
    assert (till.ran, till.counted) == ([], [])


@pytest.mark.parametrize("result", [FAILED, RuntimeError(REASON)], ids=["answered-an-error", "raised"])
def test_a_run_that_fails_is_told_without_the_reason_and_recorded_with_it(till, result):
    till.result = result

    sent, ((success, detail),) = till.take(ROUTED)

    assert sent == [base.FAILED_REPLY]
    assert success is False and REASON in detail
    assert till.counted == ["c-1"]


def test_a_reply_that_cannot_be_sent_keeps_the_reason_the_run_failed(till, monkeypatch):
    till.result = FAILED
    monkeypatch.setattr(ai_notice, "notice_for", AsyncMock(side_effect=RuntimeError("no notice")))

    sent, ((success, detail),) = till.take(ROUTED)

    assert sent == [] and success is False and REASON in detail


@pytest.mark.parametrize("result, recorded", [
    ({"status": "success", "result": "We open at 8."}, base.NOT_SENT),
    (FAILED, f"RunFailed: {REASON}"),
], ids=["an-answer", "a-failure"])
def test_a_reply_the_platform_refuses_is_recorded_as_a_failure(till, result, recorded):
    till.result, till.takes_replies = result, False

    assert till.take(ROUTED) == ([], [(False, recorded)])
    ai_notice.record_notice_sent.assert_not_awaited()


def test_an_empty_answer_is_not_recorded_as_a_reply(till):
    till.result = {"status": "success", "result": ""}

    assert till.take(ROUTED) == ([], [(False, base.NOT_SENT)])


def test_a_failed_webhook_run_is_told_in_words_never_as_its_result():
    from api.webhook_routing import FAILED_REPLY
    from api.webhooks import _extract_response_text

    assert _extract_response_text(FAILED) == FAILED_REPLY
    assert _extract_response_text({"status": "queued", "task_id": 3, "result": "Queued."}) == "Queued."


def test_a_failed_webhook_run_is_not_answered_as_completed():
    from api.webhook_routing import how_it_ended

    assert how_it_ended(FAILED) == {"status": "error", "error": REASON}
    assert how_it_ended({"status": "queued", "result": "Queued."}) == {"status": "completed"}
