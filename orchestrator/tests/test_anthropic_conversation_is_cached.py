"""An Anthropic request with tools caches the conversation too, not only the system prompt.

A tool loop sends the whole conversation again on every round. With one marker, on the system
prompt, every earlier tool result was paid for in full each time. The second marker goes on the
last block of the last message, on a copy, and only when the caller sent tools.

A chat turn's changing text goes just before the person's last message, so what the second marker
caches is no use to the next turn. A third one goes on the last block before that text.

No database, no model, no SDK call and no socket.
"""
from __future__ import annotations

import asyncio
import copy

import pytest

from core.llm.clients.anthropic_cache import MAX_MARKERS, settled_messages, with_cached_conversation
from core.llm.clients.anthropic_client import _usage_dict
from core.llm.request_scope import headless_run
from tests.helpers_anthropic_stream import MESSAGES, TOOLS, FakeStream, provider_on, reply_message, text_of

MARK = {"type": "ephemeral"}
A_ROUND = [
    {"role": "assistant", "content": "Checking.", "tool_calls": [
        {"id": "toolu_1", "type": "function", "function": {"name": "platform_list_tasks", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "toolu_1", "name": "platform_list_tasks", "content": "three tasks"},
]


def _provider():
    reply = reply_message(text_of("ok"))
    return provider_on(FakeStream([text_of("ok")], reply), whole=reply)


def _sent(messages, tools):
    provider = _provider()
    asyncio.run(provider.generate_response(messages, tools))
    return provider.client.messages.create.call_args.kwargs


def _marked(request):
    """Where the markers are: the system blocks', then each message block's (message, block)."""
    system = [at for at, block in enumerate(request["system"]) if "cache_control" in block]
    return system, [(at, n) for at, message in enumerate(request["messages"]) if isinstance(message["content"], list)
                    for n, block in enumerate(message["content"]) if "cache_control" in block]


def test_a_tool_rounds_last_result_is_marked_and_the_callers_messages_are_not_changed():
    messages = [*MESSAGES, *A_ROUND]
    before = copy.deepcopy(messages)

    sent = _sent(messages, TOOLS)

    assert _marked(sent) == ([0], [(2, 0)])
    assert sent["messages"][-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "three tasks", "cache_control": MARK}]
    assert messages == before


def test_a_request_without_tools_is_not_marked():
    assert _marked(_sent(MESSAGES, None)) == ([0], [])


def test_a_headless_run_is_marked_for_its_own_tools_only():
    async def run(tools):
        provider = _provider()
        provider.client.beta.messages.create.return_value = reply_message(text_of("ok"))
        with headless_run():
            await provider.generate_response(MESSAGES, tools)
        return provider.client.beta.messages.create.call_args.kwargs

    assert _marked(asyncio.run(run(TOOLS))) == ([0], [(0, 0)])
    memory_tool_only = asyncio.run(run(None))
    assert memory_tool_only["tools"] and _marked(memory_tool_only) == ([0], [])


# --------------------------------------------------------------------------- where the history ends

LATE = {"role": "system", "content": "## What you remember\n- the shop closes at five"}
EARLIER = [{"role": "user", "content": "When do we close?"}, *A_ROUND, {"role": "assistant", "content": "At five."}]


def _streamed(messages, tools):
    provider = _provider()
    asyncio.run(provider._stream_response(messages, tools))
    return provider.client.messages.stream.call_args.kwargs


@pytest.mark.parametrize("send", [_sent, _streamed], ids=["whole", "streamed"])
@pytest.mark.parametrize("round_, marked", [([], [(3, 0), (5, 0)]), (A_ROUND, [(3, 0), (7, 0)])],
                         ids=["the first call", "a tool round"])
def test_the_history_before_the_changing_text_is_marked_too(send, round_, marked):
    messages = [MESSAGES[0], *EARLIER, LATE, MESSAGES[1], *round_]
    before = copy.deepcopy(messages)

    sent = send(messages, TOOLS)

    assert _marked(sent) == ([0], marked)
    assert sent["messages"][3]["content"] == [{"type": "text", "text": "At five.", "cache_control": MARK}]
    assert sent["messages"][4] == {"role": "user", "content": LATE["content"]}
    assert messages == before


def test_the_history_is_not_marked_without_tools():
    assert _marked(_sent([MESSAGES[0], *EARLIER, LATE, MESSAGES[1]], None)) == ([0], [])


@pytest.mark.parametrize("messages, settled", [
    ([MESSAGES[0], *EARLIER, LATE, MESSAGES[1]], 5),
    ([MESSAGES[0], *EARLIER, LATE, LATE, MESSAGES[1], LATE], 5),
    ([MESSAGES[0], *EARLIER, MESSAGES[1]], 0),
    ([MESSAGES[0], LATE, MESSAGES[1]], 0),
    (MESSAGES, 0),
    ([], 0),
], ids=["a history", "more system text beside it", "no changing text", "no history", "one message", "nothing"])
def test_the_messages_before_the_changing_text_are_counted(messages, settled):
    assert settled_messages(messages) == settled


def test_a_history_whose_last_block_takes_no_marker_is_marked_at_the_one_before():
    turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": [THINKING]},
             {"role": "user", "content": "changes"}, {"role": "user", "content": "b"}]

    sent = with_cached_conversation({"system": [], "messages": turns}, settled=2)

    assert _marked(sent) == ([], [(0, 0), (3, 0)])


def test_the_end_is_marked_first_when_there_is_room_for_one_marker():
    marked = {"type": "text", "text": "a", "cache_control": MARK}
    turns = [{"role": "user", "content": "a"}, {"role": "user", "content": "changes"}, {"role": "user", "content": "b"}]

    sent = with_cached_conversation({"system": [marked] * (MAX_MARKERS - 1), "messages": turns}, settled=1)

    assert _marked(sent) == ([0, 1, 2], [(2, 0)])


THINKING = {"type": "thinking", "thinking": "hm", "signature": "s"}


@pytest.mark.parametrize("content", [
    "  ", [], [THINKING], [{"type": "text", "text": " "}], [{"type": "text", "text": "a", "cache_control": MARK}],
], ids=["blank", "empty", "thinking", "a blank block", "marked already"])
def test_a_last_block_that_takes_no_marker_leaves_the_request_as_it_was(content):
    request = {"system": "s", "messages": [{"role": "user", "content": content}]}

    assert with_cached_conversation(request) is request


def test_a_request_never_carries_more_markers_than_the_api_takes():
    marked = {"type": "text", "text": "a", "cache_control": MARK}
    turn = {"role": "user", "content": "What is open?"}
    full = {"system": [marked, marked], "tools": [{"name": "t", "cache_control": MARK}],
            "messages": [{"role": "user", "content": [marked]}, turn]}
    one_free = {**full, "tools": []}

    assert MAX_MARKERS == 4
    assert with_cached_conversation(full) is full
    assert with_cached_conversation(one_free)["messages"][-1]["content"] == [
        {"type": "text", "text": "What is open?", "cache_control": MARK}]
    assert one_free["messages"][-1] is turn and turn["content"] == "What is open?"


def test_the_usage_adds_up_when_the_conversation_is_read_from_and_written_to_the_cache():
    class Usage:
        input_tokens, output_tokens = 12, 5
        cache_read_input_tokens, cache_creation_input_tokens = 8000, 700

    used = _usage_dict(Usage())

    assert used["prompt_tokens"] == 12 + 8000 + 700 and used["total_tokens"] == used["prompt_tokens"] + 5
    assert (used["cache_read_tokens"], used["cache_write_tokens"]) == (8000, 700)


# --------------------------------------------------------------------------- how long a call may take


def _timeouts(provider):
    async def run():
        await provider.generate_response(MESSAGES, TOOLS)
        provider.generate_response_sync(MESSAGES)
        await provider._stream_response(MESSAGES, TOOLS)

    asyncio.run(run())
    whole, sync = (call.kwargs.get("timeout") for call in provider.client.messages.create.call_args_list)
    return whole, sync, provider.client.messages.stream.call_args.kwargs.get("timeout")


def test_a_stream_has_a_silence_limit_and_a_whole_call_keeps_the_sdks():
    whole, sync, streamed = _timeouts(_provider())

    assert whole is None and sync is None
    assert (streamed.read, streamed.connect) == (180.0, 5.0)


def test_the_configured_timeout_reaches_every_call():
    provider = _provider()
    provider.config.timeout = 45

    assert [(limit.read, limit.connect) for limit in _timeouts(provider)] == [(45.0, 5.0)] * 3
