"""A caller who stays quiet never makes Auto run their last request again.

Retell sends ``reminder_required`` when the caller has said nothing for a while.
Its transcript still ends with the caller's last words, so starting a turn from it
would save those words again and run Auto's tools on them a second time.

* After an answer, the reminder is closed with nothing said and no turn starts.
* While an answer is still on its way, it goes on once, under the reminder's
  response id: Retell no longer listens for the older one.
* A reminder on a call that is no longer live closes the socket, like a turn.

No Retell, no model, no database.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

import pytest

from config import config as app_config
from modules.voice import live_socket

CALL_ID = "call_quiet_caller"
REQUEST = [{"role": "user", "content": "create a ticket for the printer"}]


@pytest.fixture(autouse=True)
def no_slow_turn_ack(monkeypatch):
    monkeypatch.setattr(app_config, "VOICE_LIVE_FIRST_FRAME_ACK_SECONDS", 0)


class ScriptedSocket:
    """A Retell socket: each script step is a message, or a callable run between messages.
    The loop runs a few ticks before each step, so a turn that can finish has finished."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.sent: list[dict] = []
        self.close_code: Optional[int] = None

    async def close(self, code: int = 1000) -> None:
        self.close_code = code

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def receive_json(self) -> dict:
        from fastapi import WebSocketDisconnect

        while True:
            for _ in range(5):
                await asyncio.sleep(0)
            if not self.script:
                raise WebSocketDisconnect(1000)
            step = self.script.pop(0)
            if not callable(step):
                return step
            step()


def _message(kind: str, response_id: int) -> dict:
    return {"interaction_type": kind, "response_id": response_id, "transcript": REQUEST}


async def _first_socket(call_id: str) -> bool:
    return False


async def _run(script: list, stream_turn: Callable, statuses: Optional[list] = None) -> ScriptedSocket:
    left = list(statuses or [])
    ports = live_socket.SocketPorts(
        stream_turn=stream_turn,
        call_status=lambda call_id: left.pop(0) if left else "started",
        ai_greeting="Hi, this is Auto, an AI assistant.",
        ai_reminder="I'm an AI assistant.",
        socket_reconnected=_first_socket,
        clock=lambda: 0.0,
    )
    ws = ScriptedSocket(script)
    await live_socket.LiveCallSocket(ws, CALL_ID, ports).run()
    return ws


def _replies(ws: ScriptedSocket) -> list[tuple]:
    return [
        (m["response_id"], m["content"], m["content_complete"])
        for m in ws.sent if m["response_type"] == "response"
    ]


def test_a_reminder_after_the_answer_says_nothing_and_starts_no_turn():
    asked: list[str] = []

    async def answer(req: Any):
        asked.append(req.user_text)
        yield {"response_id": req.response_id, "content": "Done.", "content_complete": False}
        yield {"response_id": req.response_id, "content": "", "content_complete": True}

    ws = asyncio.run(_run([_message("response_required", 1), _message("reminder_required", 2)], answer))

    assert asked == ["create a ticket for the printer"], "the request ran once"
    assert _replies(ws) == [(1, "Done.", False), (1, "", True), (2, "", True)]
    assert ws.close_code is None


def test_a_reminder_while_the_answer_is_coming_lets_it_finish_under_the_new_id():
    started: list[int] = []

    async def scenario() -> ScriptedSocket:
        tool_done = asyncio.Event()

        async def slow_answer(req: Any):
            started.append(req.response_id)
            await tool_done.wait()
            yield {"response_id": req.response_id, "content": "Done.", "content_complete": False}
            yield {"response_id": req.response_id, "content": "", "content_complete": True}

        return await _run(
            [_message("response_required", 1), _message("reminder_required", 2), tool_done.set], slow_answer
        )

    ws = asyncio.run(scenario())

    assert started == [1], "one turn, never cancelled and started again"
    assert _replies(ws) == [(2, "Done.", False), (2, "", True)]


def test_a_reminder_after_the_closing_frame_is_closed_itself():
    """A turn can still be saving its reply after the frame that ends it: the reminder is owed its own end."""

    async def scenario() -> ScriptedSocket:
        saved = asyncio.Event()

        async def answer_then_save(req: Any):
            yield {"response_id": req.response_id, "content": "Done.", "content_complete": True}
            await saved.wait()

        return await _run(
            [_message("response_required", 1), _message("reminder_required", 2), saved.set], answer_then_save
        )

    assert _replies(asyncio.run(scenario())) == [(1, "Done.", True), (2, "", True)]


def test_a_reminder_on_a_call_that_is_no_longer_live_closes_the_socket():
    async def answer(req: Any):
        yield {"response_id": req.response_id, "content": "Done.", "content_complete": True}

    script = [_message("response_required", 1), _message("reminder_required", 2)]
    ws = asyncio.run(_run(script, answer, statuses=["started", "superseded"]))

    assert ws.close_code == live_socket.WS_CLOSE_NORMAL
    assert not any(m.get("response_id") == 2 for m in ws.sent)
