"""PRD-293 US-206: Auto's thinking level on Bedrock's Converse API.

The request asks for thinking through ``additionalModelRequestFields`` and leaves ``temperature``
out of ``inferenceConfig``; the answer's blocks are read back and replayed unchanged and in their
order on the next tool round, reasoning between tool calls included; a request refused for its
setting is asked once more without it, and without the replayed reasoning. With the level off the
request goes as before the dial.

These tests run botocore's real request pipeline and stop it just before it sends (the way
``tests/test_1170_bedrock_converse.py`` does), so each one sees the serialised Converse body.
A round is one ``BedrockProvider._converse`` call. ``effort_for`` is the contract the request side
of the dial provides; it is set per test.
"""
from __future__ import annotations

import dataclasses
import json
import logging

import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError

from core.llm import reasoning_retry
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.bedrock_client import BedrockProvider
from core.llm.clients.openai_compatible_client import DEFAULT_TIMEOUT_SECONDS
from modules.tools.execution.tool_loop import _build_assistant_tool_message

OPUS = "anthropic.claude-opus-5-5"
SONNET_4_5 = "anthropic.claude-sonnet-4-5-20250929-v1:0"
NOVA = "amazon.nova-pro-v1:0"
API_KEY = "ABSK-fake-long-term"   # a fake long-term Bedrock API key
MAX_TOKENS = 8000
TEMPERATURE = 0.4
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
QUESTION = [{"role": "user", "content": "Weather in Paris?"}]
RETRY_LOGGER = "core.llm.reasoning_retry"

ROUND_ONE = [
    {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig-a"}}},
    {"text": "Checking Paris."},
    {"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "Paris"}}},
]
# An answer that reasons again between its two tool calls.
INTERLEAVED = [
    {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig-a"}}},
    {"text": "Checking both."},
    {"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "Paris"}}},
    {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig-b"}}},
    {"toolUse": {"toolUseId": "t2", "name": "weather", "input": {"city": "Lyon"}}},
]


class _Raw:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


def _reply(content, stop="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": 20, "outputTokens": 12, "totalTokens": 32}}


@pytest.fixture(autouse=True)
def _no_ambient_aws(monkeypatch, tmp_path):
    """No credentials, profile or bearer token from the machine running the tests."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                 "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))


@pytest.fixture(autouse=True)
def no_refusal_remembered():
    """A refusal is remembered in the process: each test starts with none."""
    reasoning_retry.forget_refusals()
    yield
    reasoning_retry.forget_refusals()


@pytest.fixture
def level(monkeypatch):
    """Set Auto's thinking level as ``effort_for`` gives it."""

    def at(effort):
        monkeypatch.setattr("core.llm.reasoning_bedrock.effort_for", lambda config: effort)

    return at


def _bedrock(model, *answers):
    """A provider whose requests are caught before they leave, each answered in turn: a dict is a
    200 reply, a (status, error type, message) tuple an error. Returns it and the bodies sent."""
    provider = BedrockProvider(LLMConfig(provider=LLMProvider.AWS_BEDROCK, model=model, api_key=API_KEY,
                                         base_url="eu-west-1", max_tokens=MAX_TOKENS, temperature=TEMPERATURE))
    queue, bodies = list(answers), []

    def send(request, **_kwargs):
        bodies.append(json.loads(request.body))
        reply = queue.pop(0)
        if isinstance(reply, tuple):
            status, error_type, message = reply
            return AWSResponse(request.url, status, {"content-type": "application/json", "x-amzn-ErrorType": error_type},
                               _Raw(json.dumps({"message": message}).encode()))
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, _Raw(json.dumps(reply).encode()))

    provider.client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    return provider, bodies


def _round(provider, messages, tools=TOOLS):
    """One round, as the provider sends it."""
    return provider._converse(messages, tools)


def _tool_turn(provider, messages):
    """Round one's answer and its tool results added to ``messages``, as the tool loop adds them."""
    first = _round(provider, messages)
    results = [{"role": "tool", "tool_call_id": call["id"], "name": "weather", "content": "18C, sunny"}
               for call in first.tool_calls]
    return [*messages, _build_assistant_tool_message(first.tool_calls, first.content, first.reasoning_blocks),
            *results]


# --------------------------------------------------------------------------- the request


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_an_adaptive_claude_is_asked_to_think_at_the_level(level, effort):
    level(effort)
    provider, bodies = _bedrock(OPUS, _reply([{"text": "18C"}]))

    _round(provider, QUESTION)

    assert bodies[0]["additionalModelRequestFields"] == {"thinking": {"type": "adaptive"},
                                                         "output_config": {"effort": effort}}
    assert bodies[0]["inferenceConfig"] == {"maxTokens": MAX_TOKENS}


@pytest.mark.parametrize("effort, budget", [("low", 1024), ("medium", 4096), ("high", MAX_TOKENS - 1024)])
def test_a_budget_claude_gets_its_budget_and_no_temperature(level, effort, budget):
    level(effort)
    provider, bodies = _bedrock(SONNET_4_5, _reply([{"text": "18C"}]))

    _round(provider, QUESTION)

    assert bodies[0]["additionalModelRequestFields"] == {"thinking": {"type": "enabled", "budget_tokens": budget}}
    assert bodies[0]["inferenceConfig"] == {"maxTokens": MAX_TOKENS}


@pytest.mark.parametrize("model, effort", [(SONNET_4_5, None), (NOVA, "high")],
                         ids=["the level is off", "a model that takes no setting"])
def test_otherwise_the_request_goes_as_before(level, model, effort):
    level(effort)
    provider, bodies = _bedrock(model, _reply([{"text": "18C"}]))

    _round(provider, QUESTION)

    assert "additionalModelRequestFields" not in bodies[0]
    assert bodies[0]["inferenceConfig"] == {"maxTokens": MAX_TOKENS, "temperature": TEMPERATURE}


# --------------------------------------------------------------------------- two tool rounds


def test_a_two_round_tool_turn_replays_round_ones_reasoning_unchanged(level):
    level("high")
    provider, bodies = _bedrock(OPUS, _reply(ROUND_ONE, stop="tool_use"), _reply([{"text": "18C and sunny."}]))

    second = _round(provider, _tool_turn(provider, QUESTION))

    assert second.content == "18C and sunny."
    assert [body["additionalModelRequestFields"]["thinking"] for body in bodies] == [{"type": "adaptive"}] * 2
    assert bodies[1]["messages"][1] == {"role": "assistant", "content": ROUND_ONE}


def test_reasoning_between_tool_calls_is_replayed_where_it_came(level):
    level("high")
    provider, bodies = _bedrock(OPUS, _reply(INTERLEAVED, stop="tool_use"), _reply([{"text": "Both 18C."}]))

    second = _round(provider, _tool_turn(provider, QUESTION))

    assert second.content == "Both 18C."
    assert bodies[1]["messages"][1] == {"role": "assistant", "content": INTERLEAVED}
    assert [block["toolResult"]["toolUseId"] for block in bodies[1]["messages"][2]["content"]] == ["t1", "t2"]


def test_an_answer_whose_tool_calls_were_changed_sends_its_reasoning_first(level):
    level("high")
    provider, bodies = _bedrock(OPUS, _reply([{"text": "Done."}]))
    kept = _reply(INTERLEAVED)["output"]["message"]["content"]
    only_t1 = {"role": "assistant", "content": "Checking both.", "reasoning_blocks": kept,
               "tool_calls": [{"id": "t1", "type": "function",
                               "function": {"name": "weather", "arguments": json.dumps({"city": "Paris"})}}]}

    _round(provider, [*QUESTION, only_t1, {"role": "tool", "tool_call_id": "t1", "content": "18C"}])

    assert bodies[0]["messages"][1]["content"] == [INTERLEAVED[0], INTERLEAVED[3], {"text": "Checking both."},
                                                   INTERLEAVED[2]]


# --------------------------------------------------------------------------- asked once more


def test_a_refused_setting_is_asked_once_more_without_it_or_the_replayed_reasoning(level, caplog):
    caplog.set_level(logging.WARNING, logger=RETRY_LOGGER)
    level("high")
    provider, bodies = _bedrock(SONNET_4_5, (400, "ValidationException", "thinking.type.enabled is not supported"),
                                _reply([{"text": "18C and sunny."}]))
    earlier = {"role": "assistant", "content": "Checking Paris.", "reasoning_blocks": [ROUND_ONE[0]],
               "tool_calls": [{"id": "t1", "type": "function",
                               "function": {"name": "weather", "arguments": json.dumps({"city": "Paris"})}}]}
    messages = [*QUESTION, earlier, {"role": "tool", "tool_call_id": "t1", "content": "18C, sunny"}]

    answered = _round(provider, messages)

    assert answered.content == "18C and sunny."
    assert "additionalModelRequestFields" in bodies[0] and "additionalModelRequestFields" not in bodies[1]
    assert bodies[1]["inferenceConfig"]["temperature"] == TEMPERATURE
    assert [list(block) for block in bodies[1]["messages"][1]["content"]] == [["text"], ["toolUse"]]
    assert any("refused the thinking setting" in record.getMessage()
               for record in caplog.records if record.name == RETRY_LOGGER)


def test_another_validation_error_fails_the_call_as_before(level):
    level("high")
    provider, bodies = _bedrock(OPUS, (400, "ValidationException", "Malformed input request, please reformat."))

    with pytest.raises(ClientError, match="Malformed input request"):
        _round(provider, QUESTION)
    assert len(bodies) == 1


def test_a_second_call_after_a_refusal_goes_without_the_level_and_without_a_failed_call(monkeypatch, caplog):
    """The real ``effort_for``, over a catalogue that marks the model: the refusal is remembered."""
    from core.llm import reasoning_request

    caplog.set_level(logging.WARNING, logger=RETRY_LOGGER)
    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", lambda slug, model, owner: True)
    provider, bodies = _bedrock(SONNET_4_5, (400, "ValidationException", "thinking.type.enabled is not supported"),
                                _reply([{"text": "18C"}]), _reply([{"text": "19C"}]))
    provider.config = dataclasses.replace(provider.config, reasoning_effort="high")

    _round(provider, QUESTION)
    _round(provider, QUESTION)
    reasoning_request.forget()

    assert ["additionalModelRequestFields" in body for body in bodies] == [True, False, False]
    assert sum("refused the thinking setting" in record.getMessage() for record in caplog.records) == 1


# --------------------------------------------------------------------------- a level with no thinking fields

EARLIER = {"role": "assistant", "content": "Checking Paris.", "reasoning_blocks": [ROUND_ONE[0]],
           "tool_calls": [{"id": "t1", "type": "function",
                           "function": {"name": "weather", "arguments": json.dumps({"city": "Paris"})}}]}
REPLAYED = [*QUESTION, EARLIER, {"role": "tool", "tool_call_id": "t1", "content": "18C, sunny"}]


@pytest.mark.parametrize("model, effort, max_tokens", [
    (NOVA, None, MAX_TOKENS),          # the model takes no level (switched from a Claude mid-turn)
    (SONNET_4_5, "high", 1024),        # a budget Claude whose maxTokens leaves no room for a budget
], ids=["no setting for the model", "no room for a budget"])
def test_a_level_the_call_cannot_carry_sends_no_replayed_reasoning(level, model, effort, max_tokens):
    level(effort)
    provider, bodies = _bedrock(model, _reply([{"text": "18C and sunny."}]))
    provider.config = dataclasses.replace(provider.config, reasoning_effort="high", max_tokens=max_tokens)

    _round(provider, REPLAYED)

    assert "additionalModelRequestFields" not in bodies[0]
    assert not any("reasoningContent" in block for turn in bodies[0]["messages"] for block in turn["content"])


# --------------------------------------------------------------------------- how long a call may take


@pytest.mark.parametrize("timeout, waits", [(None, DEFAULT_TIMEOUT_SECONDS), (600, 600.0)],
                         ids=["the default", "the config's own"])
def test_a_call_waits_as_long_as_the_other_clients_model_calls_not_botocores_60s(timeout, waits):
    provider = BedrockProvider(LLMConfig(provider=LLMProvider.AWS_BEDROCK, model=OPUS, api_key=API_KEY,
                                         base_url="eu-west-1", timeout=timeout))

    assert provider.client.meta.config.read_timeout == waits > 60


# --------------------------------------------------------------------------- the enlarged budget

ENLARGED = 24_000


def test_the_retry_without_the_level_asks_for_the_saved_budget(level):
    level("high")
    provider, bodies = _bedrock(SONNET_4_5, (400, "ValidationException", "thinking.type.enabled is not supported"),
                                _reply([{"text": "18C"}]))
    provider.config = dataclasses.replace(provider.config, max_tokens=ENLARGED, max_tokens_level_off=MAX_TOKENS)

    _round(provider, QUESTION)

    assert [body["inferenceConfig"]["maxTokens"] for body in bodies] == [ENLARGED, MAX_TOKENS]
