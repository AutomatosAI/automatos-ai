"""A text over a platform's limit arrives as several messages, in order, with nothing lost.

Telegram and WhatsApp refuse a message over 4096 characters whole and Discord one over 2000, so a long answer
used to reach nobody. Telegram's result names the last message, the one a person replies to. A failure after a
part has arrived is not tried again.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from channels.drivers import SendResult, discord, whatsapp
from channels.drivers.message_parts import send_in_parts, split_text
from channels.drivers.telegram import MAX_MESSAGE_CHARS, TelegramDriver


@pytest.mark.parametrize("text, limit, parts", [
    ("short", 10, ("short",)),
    ("exactly10!", 10, ("exactly10!",)),
    ("line one\nline two", 10, ("line one\n", "line two")),
    ("one two six ten", 10, ("one two ", "six ten")),
    ("x" * 25, 10, ("x" * 10, "x" * 10, "x" * 5)),
    ("x" * 10 + " " * 10 + "end", 10, ("x" * 10, "end")),
], ids=["short", "at-the-limit", "after-a-line", "after-a-word", "one-long-word", "no-empty-message"])
def test_a_text_is_split_after_a_line_or_a_word(text, limit, parts):
    assert split_text(text, limit) == parts


def _platform(monkeypatch, answers):
    """A platform answering each message with the next of ``answers``; the bodies it was sent."""
    client, bodies, left = httpx.AsyncClient, [], iter(answers)

    def answer(request):
        bodies.append(json.loads(request.content))
        status, body = next(left)
        return httpx.Response(status, json=body)

    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kwargs: client(transport=httpx.MockTransport(answer), **kwargs))
    return bodies


def _taken(message_id):
    return 200, {"ok": True, "result": {"message_id": message_id}}


def _send(text):
    return asyncio.run(TelegramDriver().send(
        workspace_id="w", config={"bot_token": "1:placeholder"}, target="42", text=text))


def test_a_long_telegram_answer_arrives_whole_and_names_its_last_message(monkeypatch):
    answer = "A line of the answer.\n" * 400
    sent = _platform(monkeypatch, [_taken(7), _taken(8), _taken(9)])

    result = _send(answer)

    texts = [body["text"] for body in sent]
    assert "".join(texts) == answer and len(texts) == 3
    assert all(len(text) <= MAX_MESSAGE_CHARS for text in texts)
    assert (result.ok, result.message_id, result.target) == (True, "9", "42")


DISCORD = (discord.DiscordDriver, {"bot_token": "placeholder"}, lambda body: body["content"])
WHATSAPP = (whatsapp.WhatsAppDriver, {"phone_number_id": "1", "access_token": "placeholder"},
            lambda body: body["text"]["body"])


@pytest.mark.parametrize("platform, target, limit, length", [
    (DISCORD, "42", 2000, 4500),
    (WHATSAPP, "+14155551234", 4096, 9000),
], ids=["discord", "whatsapp"])
def test_a_long_answer_arrives_whole_on_discord_and_whatsapp(monkeypatch, platform, target, limit, length):
    driver, config, text_of = platform
    sent = _platform(monkeypatch, [(200, {})] * 3)
    answer = "x" * length

    result = asyncio.run(driver().send(workspace_id="w", config=config, target=target, text=answer))

    texts = [text_of(body) for body in sent]
    assert result.ok and "".join(texts) == answer
    assert len(texts) == 3 and max(map(len, texts)) == limit


def test_a_failure_after_the_first_part_is_not_sent_again_from_the_start(monkeypatch):
    sent = _platform(monkeypatch, [_taken(7), (502, {"ok": False, "description": "Bad Gateway"})])

    result = _send("x" * (3 * MAX_MESSAGE_CHARS))

    assert len(sent) == 2, "nothing follows the part that failed"
    assert (result.ok, result.retryable) == (False, False)
    assert result.error == "message 2 of 3 was not sent: telegram: Bad Gateway"


def test_a_failure_of_the_first_part_can_be_tried_again(monkeypatch):
    _platform(monkeypatch, [(502, {"ok": False, "description": "Bad Gateway"})])

    result = _send("x" * (2 * MAX_MESSAGE_CHARS))

    assert (result.ok, result.retryable, result.error) == (False, True, "telegram: Bad Gateway")


def test_the_time_of_every_part_counts():
    async def post(_text):
        return SendResult(ok=True, latency_ms=20)

    assert asyncio.run(send_in_parts("x" * 25, 10, post)).latency_ms == 60
