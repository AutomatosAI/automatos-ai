"""An answer the provider could not stream is typed out, but nobody waits long for text that is ready.

The pauses added about a second for every 600 words, after the model had finished. They now stop at ``TYPING_SECONDS``
and the rest follows in one frame. The pauses are counted, not slept.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from consumers.chatbot import streaming
from consumers.chatbot.streaming import StreamingHandler


@pytest.fixture
def pauses(monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(streaming.asyncio, "sleep", sleep)
    return slept


def _typed(text):
    async def frames():
        return [json.loads(frame[2:]) async for frame in StreamingHandler().stream_text_aisdk(text)]

    return asyncio.run(frames())


def test_a_short_answer_is_typed_to_its_end(pauses):
    said = "Your invoice is ready. Shall I send it to the customer now, or wait until Monday morning?"
    assert _typed(said) == ["Your invoice is ready. ", "Shall I send it to the customer now, ", "or wait until Monday morning?"]
    assert pauses == [streaming.SENTENCE_PAUSE, streaming.PAUSE, streaming.SENTENCE_PAUSE]


def test_the_rest_of_a_long_answer_comes_at_once(pauses):
    said = "  One line.\n\nThen  many words follow here. " * 400
    frames = _typed(said)
    assert "".join(frames) == said
    assert sum(pauses) < streaming.TYPING_SECONDS + streaming.SENTENCE_PAUSE
    assert len(frames[-1]) > len(said) / 2


def test_nothing_to_say_sends_nothing(pauses):
    assert _typed("") == [] and pauses == []
