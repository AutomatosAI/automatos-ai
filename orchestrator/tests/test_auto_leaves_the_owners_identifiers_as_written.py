"""Auto's reply keeps the owner's own identifiers and links as they are.

Every snake_case word in backticks lost its underscores unless the owner had typed it in their last
message, and a platform parameter's name was changed inside links: "the `total_amount` column" was
shown and saved as "the total amount column", and "?task_id=3" as "?task id=3". The platform's own
names, and the ones Auto makes up, are still said in plain words.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from core.llm.clients.base import LLMResponse
from core.llm.owner_words_stream import OwnerWords, in_owner_words, in_plain_words
from core.llm.usage_context import LANE_CHAT, usage_scope

NAMES = {"platform_update_task", "update_task", "task_id", "agent_id"}


def _call(name, arguments):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _result(name, content):
    return {"role": "tool", "tool_call_id": "c1", "name": name, "content": content}


CONVERSATION = [
    {"role": "system", "content": "Never say internal_note."},
    {"role": "user", "content": "I keep my sales in order_items."},
    {"role": "assistant", "content": "I will look."},
    {"role": "user", "content": "Which column holds the total?"},
    _call("query_database", {"question": "columns", "made_up_filter": 1}),
    _result("query_database", 'SQL: SELECT total_amount FROM order_items\n[{"total_amount": 12}]\nmade_up_filter?'),
    _call("platform_update_task", {"params": json.dumps({"send_back_reason": "x"})}),
    _result("platform_update_task",
            '{"internal_field": 1, "title": "Fix brand_voice.md"} It takes no send_back_reason or task_id.'),
]


def _said(text, messages=CONVERSATION, owner="Which column holds the total?"):
    words = OwnerWords(NAMES, owner, messages)
    return in_plain_words(text, words.names, words.owners)


@pytest.mark.parametrize("identifier", ["total_amount", "order_items", "brand_voice"])
def test_what_a_tool_gave_back_or_was_said_before_is_left_as_written(identifier):
    assert _said(f"It is `{identifier}`.") == f"It is `{identifier}`."


@pytest.mark.parametrize("name", ["task_id", "send_back_reason", "made_up_filter", "internal_field", "internal_note",
                                  "never_seen"])
def test_the_platforms_names_and_autos_own_are_still_said_in_plain_words(name):
    """In turn: an action's parameter, two names Auto gave its calls, a field of a platform answer, a
    word of the system prompt, and one that stands nowhere."""
    assert _said(f"It needs `{name}`.") == f"It needs {name.replace('_', ' ')}."


def test_a_name_the_owner_typed_this_turn_is_theirs_even_when_it_is_the_platforms():
    assert _said("I set `task_id`.", owner="Use task_id 3.") == "I set `task_id`."


LINK = "Open https://app.example.com/board?agent_id=2&task_id=3 or /files/task_id/a.txt, not task_id."


def test_a_link_is_not_broken():
    assert _said(LINK) == LINK.replace("not task_id", "not task id")


@pytest.mark.parametrize("size", [1, 7, 34, 35, 44])
def test_a_link_split_across_deltas_is_not_broken(size):
    words = OwnerWords(NAMES, "Where is it?")
    shown = "".join(words.feed(LINK[at:at + size]) for at in range(0, len(LINK), size)) + words.flush()
    assert shown == LINK.replace("not task_id", "not task id")


def test_the_streamed_reply_and_the_saved_one_keep_them():
    said = "The `total_amount` column in `order_items`; no `task_id` there."
    heard = []

    async def stream(_messages, _tools, on_delta=None):
        for at in range(0, len(said), 9):
            await on_delta("text", said[at:at + 9])
        return LLMResponse(content=said, streamed=True)

    async def on_delta(_kind, text):
        heard.append(text)

    with usage_scope(request_type=LANE_CHAT, execution_id="chat:1"):
        saved = asyncio.run(in_owner_words(stream, CONVERSATION, None, on_delta)).content

    assert "".join(heard) == saved == "The `total_amount` column in `order_items`; no task id there."
