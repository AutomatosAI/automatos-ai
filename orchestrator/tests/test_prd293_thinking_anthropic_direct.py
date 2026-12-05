"""PRD-293 US-206: Auto's thinking level on Anthropic direct.

The request carries the model's thinking setting for the level, and leaves out the sampling
parameters the API refuses while thinking is on. A reply that thought keeps its blocks (never as
its text), and the next tool round sends them back unchanged and in their place. A stream hands
on only the answer's text. A 400 naming the setting is asked once more without it. With the level
off (``effort_for`` gives None) every request and every reply is handled as before the dial.

``effort_for`` is the contract the request side of the dial provides
(``core.llm.reasoning_request``); it is set here per test, at the client's import of it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import httpx
import pytest

from core.llm.clients.anthropic_client import AnthropicProvider
from core.llm import reasoning_retry
from core.llm.clients.base import LLMConfig, LLMProvider
from modules.tools.execution.tool_loop import ToolLoopExecutor
from tests.helpers_anthropic_stream import (FakeStream, FakeStreamManager, MESSAGES, listener, sdk_provider,
                                           text_of, usage_counts)

ADAPTIVE = "claude-haiku-5-5"
BUDGETED = "claude-sonnet-4-5"
MAX_TOKENS = 8000
TEMPERATURE = 0.7
TOOLS = [{"type": "function", "function": {"name": name, "description": name,
                                           "parameters": {"type": "object", "properties": {}}}}
         for name in ("platform_list_tasks", "platform_list_missions")]
QUESTION = [{"role": "user", "content": "What is open, and which missions run?"}]
RETRY_LOGGER = "core.llm.reasoning_retry"


@pytest.fixture(autouse=True)
def no_refusal_remembered():
    """A refusal is remembered in the process: each test starts with none."""
    reasoning_retry.forget_refusals()
    yield
    reasoning_retry.forget_refusals()


@pytest.fixture
def level(monkeypatch):
    """Set Auto's thinking level as ``effort_for`` gives it to the client."""

    def at(effort):
        monkeypatch.setattr("core.llm.clients.anthropic_client.effort_for", lambda config: effort)

    return at


def _provider(model, *replies):
    made = AnthropicProvider.__new__(AnthropicProvider)  # bypass _initialize_client
    made.config = LLMConfig(provider=LLMProvider.ANTHROPIC, model=model, max_tokens=MAX_TOKENS,
                            temperature=TEMPERATURE)
    made.client = MagicMock()
    made.client.messages.create.side_effect = list(replies)
    return made


def _with_level(provider, effort):
    """The provider with Auto's saved level on its config: a stream asks ``effort_for`` only then."""
    provider.config = dataclasses.replace(provider.config, reasoning_effort=effort)
    return provider


def _reply(*blocks, stop_reason="end_turn", model=ADAPTIVE):
    return NS(content=list(blocks), usage=usage_counts(), model=model, stop_reason=stop_reason)


def _thinking(signature, text=""):
    return NS(type="thinking", thinking=text, signature=signature)


def _redacted(data):
    return NS(type="redacted_thinking", data=data)


def _tool(call_id, name):
    return NS(type="tool_use", id=call_id, name=name, input={})


# Round one thinks, says a line, calls a tool, thinks again (redacted), calls a second tool.
ROUND_ONE = (_thinking("sig-a"), text_of("Checking both."), _tool("toolu_1", "platform_list_tasks"),
             _redacted("enc-b"), _tool("toolu_2", "platform_list_missions"))
ROUND_ONE_AS_SENT = [
    {"type": "thinking", "thinking": "", "signature": "sig-a"},
    {"type": "text", "text": "Checking both."},
    {"type": "tool_use", "id": "toolu_1", "name": "platform_list_tasks", "input": {}},
    {"type": "redacted_thinking", "data": "enc-b"},
    {"type": "tool_use", "id": "toolu_2", "name": "platform_list_missions", "input": {}},
]
ROUND_TWO = (_thinking("sig-c"), text_of("Three tasks are open and one mission runs."))
# A spare reply, for a nudge the loop may ask after round two; the rounds asserted come before it.
SPARE = (text_of("Three tasks are open and one mission runs."),)


def _sent(provider, call=0):
    return provider.client.messages.create.call_args_list[call].kwargs


# --------------------------------------------------------------------------- the request


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_an_adaptive_model_is_asked_to_think_at_the_level(level, effort):
    level(effort)
    provider = _provider(ADAPTIVE, _reply(text_of("ok")))

    asyncio.run(provider.generate_response(QUESTION))

    sent = _sent(provider)
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"] == {"effort": effort}
    assert sent["max_tokens"] == MAX_TOKENS          # the budget is never enlarged for thinking


@pytest.mark.parametrize("effort, budget", [("low", 1024), ("medium", 4096), ("high", MAX_TOKENS - 1024)])
def test_a_budget_model_gets_its_budget_and_no_temperature(level, effort, budget):
    level(effort)
    provider = _provider(BUDGETED, _reply(text_of("ok"), model=BUDGETED))

    asyncio.run(provider.generate_response(QUESTION))

    sent = _sent(provider)
    assert sent["thinking"] == {"type": "enabled", "budget_tokens": budget}
    assert "temperature" not in sent and "output_config" not in sent
    assert sent["max_tokens"] == MAX_TOKENS


def test_with_the_level_off_the_request_is_as_before(level):
    level(None)
    provider = _provider(BUDGETED, _reply(text_of("ok"), model=BUDGETED))

    asyncio.run(provider.generate_response(QUESTION))

    sent = _sent(provider)
    assert "thinking" not in sent and "output_config" not in sent
    assert sent["temperature"] == TEMPERATURE


def test_the_whole_synchronous_call_carries_the_setting_too(level):
    level("high")
    provider = _provider(ADAPTIVE, _reply(text_of("ok")))

    provider.generate_response_sync(QUESTION)

    assert _sent(provider)["output_config"] == {"effort": "high"}


# --------------------------------------------------------------------------- the reply


def test_a_reply_that_thought_keeps_its_blocks_and_its_text_is_only_the_answer(level):
    level("medium")
    provider = _provider(ADAPTIVE, _reply(_thinking("sig-x", "Plan: list them."), text_of("Two are open.")))

    answer = asyncio.run(provider.generate_response(QUESTION))

    assert answer.content == "Two are open."
    assert answer.reasoning_blocks == [{"type": "thinking", "thinking": "Plan: list them.", "signature": "sig-x"},
                                       {"type": "text", "text": "Two are open."}]


def test_with_the_level_off_a_reply_keeps_no_blocks(level):
    level(None)
    provider = _provider(ADAPTIVE, _reply(_thinking("sig-x"), text_of("Two are open.")))

    assert asyncio.run(provider.generate_response(QUESTION)).reasoning_blocks is None


# --------------------------------------------------------------------------- two tool rounds


class _Tools:
    async def __call__(self, name, args, call_id, workspace_id):
        return {"success": True, "items": [name]}


def _two_rounds(provider):
    """Round one, then the tool loop: its tools run and round two is asked."""
    messages = [dict(message) for message in QUESTION]
    first = asyncio.run(provider.generate_response(messages, TOOLS))
    executor = ToolLoopExecutor(llm_callback=lambda sent, tools: provider.generate_response(sent, tools),
                                tool_callback=_Tools(), max_iterations=3)
    return asyncio.run(executor.run(initial_response=first, messages=messages, tools=TOOLS, workspace_id="ws"))


def test_a_two_round_tool_turn_sends_round_ones_blocks_back_unchanged(level):
    level("high")
    provider = _provider(ADAPTIVE, _reply(*ROUND_ONE, stop_reason="tool_use"), _reply(*ROUND_TWO), _reply(*SPARE))

    _two_rounds(provider)

    first, second = _sent(provider, 0), _sent(provider, 1)
    assert first["thinking"] == second["thinking"] == {"type": "adaptive"}
    assert second["messages"][1] == {"role": "assistant", "content": ROUND_ONE_AS_SENT}
    results = second["messages"][2]["content"]
    assert [block["tool_use_id"] for block in results] == ["toolu_1", "toolu_2"]


def test_with_the_level_off_the_tool_round_is_as_before(level):
    level(None)
    provider = _provider(ADAPTIVE, _reply(*ROUND_ONE, stop_reason="tool_use"), _reply(*ROUND_TWO), _reply(*SPARE))

    _two_rounds(provider)

    second = _sent(provider, 1)
    assert "thinking" not in second
    assert [block["type"] for block in second["messages"][1]["content"]] == ["text", "tool_use", "tool_use"]


def test_a_message_whose_calls_changed_still_sends_its_thinking_first(level):
    level("high")
    provider = _provider(ADAPTIVE, _reply(text_of("ok")))
    only_the_first = {"role": "assistant", "content": "Checking both.", "reasoning_blocks": ROUND_ONE_AS_SENT,
                      "tool_calls": [{"id": "toolu_1", "type": "function",
                                      "function": {"name": "platform_list_tasks", "arguments": "{}"}}]}

    asyncio.run(provider.generate_response([*QUESTION, only_the_first,
                                            {"role": "tool", "tool_call_id": "toolu_1", "content": "[]"}], TOOLS))

    sent = _sent(provider)["messages"][1]["content"]
    assert [block["type"] for block in sent] == ["thinking", "redacted_thinking", "text", "tool_use"]


# --------------------------------------------------------------------------- the stream

_THINKS_THEN_ANSWERS = (
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_t", "type": "message", "role": "assistant", "model": ADAPTIVE, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "thinking_delta", "thinking": "List the open tasks."}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "signature_delta", "signature": "sig-stream"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("content_block_start", {"type": "content_block_start", "index": 1,
                             "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "text_delta", "text": "Two tasks "}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "text_delta", "text": "are open."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 30}}),
    ("message_stop", {"type": "message_stop"}),
)


def test_a_stream_that_thinks_hands_on_only_the_answers_text(level):
    level("high")
    provider = _with_level(sdk_provider(_THINKS_THEN_ANSWERS), "high")
    heard, on_delta = listener()

    answer = asyncio.run(provider._stream_response(MESSAGES, None, on_delta=on_delta))

    assert heard == [("text", "Two tasks "), ("text", "are open.")]
    assert answer.content == "Two tasks are open."
    assert answer.reasoning_blocks == [
        {"type": "thinking", "thinking": "List the open tasks.", "signature": "sig-stream"},
        {"type": "text", "text": "Two tasks are open."}]
    (asked,) = provider.requests
    assert asked["thinking"] == {"type": "adaptive"} and asked["output_config"] == {"effort": "high"}
    assert "temperature" not in asked


# --------------------------------------------------------------------------- asked once more


def _refusal(message):
    import anthropic

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body)
    return anthropic.BadRequestError(message, response=response, body=body)


def test_a_refused_setting_is_asked_once_more_without_it(level, caplog):
    caplog.set_level(logging.WARNING, logger=RETRY_LOGGER)
    level("high")
    provider = _provider(BUDGETED, _refusal("thinking: budget_tokens is not supported for this model"),
                         _reply(text_of("Two are open."), model=BUDGETED))

    answer = asyncio.run(provider.generate_response(QUESTION))

    assert answer.content == "Two are open."
    first, second = _sent(provider, 0), _sent(provider, 1)
    assert "thinking" in first and "thinking" not in second
    assert second["temperature"] == TEMPERATURE
    assert any("refused the thinking setting" in record.getMessage()
               for record in caplog.records if record.name == RETRY_LOGGER)


EARLIER = {"role": "assistant", "content": "Checking both.", "reasoning_blocks": ROUND_ONE_AS_SENT,
           "tool_calls": [{"id": f"toolu_{n}", "type": "function",
                           "function": {"name": name, "arguments": "{}"}}
                          for n, name in ((1, "platform_list_tasks"), (2, "platform_list_missions"))]}
RESULTS = [{"role": "tool", "tool_call_id": f"toolu_{n}", "content": "[]"} for n in (1, 2)]


def test_a_retry_leaves_the_replayed_thinking_out(level):
    level("high")
    provider = _provider(BUDGETED, _refusal("thinking: budget_tokens is not supported for this model"),
                         _reply(text_of("ok"), model=BUDGETED))

    asyncio.run(provider.generate_response([*QUESTION, EARLIER, *RESULTS], TOOLS))

    retried = _sent(provider, 1)["messages"][1]["content"]
    assert [block["type"] for block in retried] == ["text", "tool_use", "tool_use"]


def test_a_400_about_a_replayed_blocks_signature_is_no_refusal_and_is_raised(level):
    level("high")
    provider = _provider(ADAPTIVE, _refusal("messages.1.content.0: Invalid `signature` in `thinking` block"))

    with pytest.raises(Exception, match="signature"):
        asyncio.run(provider.generate_response([*QUESTION, EARLIER, *RESULTS], TOOLS))
    assert provider.client.messages.create.call_count == 1
    assert not reasoning_retry.refusal_remembered("anthropic", ADAPTIVE)


ENLARGED = 64_000


def _enlarged(model, *replies):
    """A provider whose config the level enlarged from MAX_TOKENS to ENLARGED."""
    made = _provider(model, *replies)
    made.config = dataclasses.replace(made.config, max_tokens=ENLARGED, max_tokens_level_off=MAX_TOKENS)
    return made


@pytest.mark.parametrize("call", ["async", "sync"])
def test_a_call_that_is_not_streamed_never_asks_for_more_than_the_sdk_sends(level, call):
    """On the real SDK client: past its ten-minute rule it raises ValueError before sending."""
    level("high")
    provider = sdk_provider()
    provider.config = dataclasses.replace(provider.config, reasoning_effort="high", max_tokens=ENLARGED,
                                          max_tokens_level_off=MAX_TOKENS)

    if call == "async":
        asyncio.run(provider.generate_response(QUESTION))
    else:
        provider.generate_response_sync(QUESTION)

    (asked,) = provider.requests
    assert MAX_TOKENS < asked["max_tokens"] < ENLARGED


def test_a_stream_asks_for_the_whole_enlarged_budget(level):
    level("high")
    provider = sdk_provider(_THINKS_THEN_ANSWERS)
    provider.config = dataclasses.replace(provider.config, reasoning_effort="high", max_tokens=ENLARGED,
                                          max_tokens_level_off=MAX_TOKENS)

    asyncio.run(provider._stream_response(MESSAGES, None, on_delta=listener()[1]))

    (asked,) = provider.requests
    assert asked["max_tokens"] == ENLARGED


def test_the_retry_without_the_level_asks_for_the_saved_budget(level):
    level("high")
    provider = _enlarged(BUDGETED, _refusal("thinking: budget_tokens is not supported for this model"),
                         _reply(text_of("ok"), model=BUDGETED))

    asyncio.run(provider.generate_response(QUESTION))

    assert _sent(provider, 0)["max_tokens"] > MAX_TOKENS
    assert _sent(provider, 1)["max_tokens"] == MAX_TOKENS


def test_with_the_level_off_an_enlarged_config_asks_for_the_saved_budget(level):
    level(None)
    provider = _enlarged(ADAPTIVE, _reply(text_of("ok")))

    asyncio.run(provider.generate_response(QUESTION))

    assert _sent(provider)["max_tokens"] == MAX_TOKENS


def test_another_400_fails_the_call_as_before(level):
    level("high")
    provider = _provider(ADAPTIVE, _refusal("prompt is too long"))

    with pytest.raises(Exception, match="prompt is too long"):
        asyncio.run(provider.generate_response(QUESTION))
    assert provider.client.messages.create.call_count == 1


def test_a_stream_refused_for_its_setting_is_opened_once_more_without_it(level):
    level("medium")
    provider = _with_level(_provider(ADAPTIVE), "medium")
    answered = FakeStream([text_of("Two are open.")], _reply(text_of("Two are open.")))
    provider.client.messages.stream.side_effect = [
        FakeStreamManager(None, refusal=_refusal("output_config.effort is not supported")),
        FakeStreamManager(answered)]
    heard, on_delta = listener()

    answer = asyncio.run(provider._stream_response(QUESTION, None, on_delta=on_delta))

    assert answer.content == "Two are open." and heard == [("text", "Two are open.")]
    first, second = (call.kwargs for call in provider.client.messages.stream.call_args_list)
    assert "output_config" in first and "output_config" not in second
