"""PRD-293 US-206: Auto's thinking level as Claude's thinking setting, on both routes to Claude.

Claude 4.6 and later take adaptive thinking with the level as ``output_config.effort``; the
models that take only a fixed budget get ``budget_tokens`` taken from inside ``max_tokens``. Any
other model gets nothing, and so does a level that is off. A provider that refuses the setting
with a 400 naming it is asked once more without it; any other error is the caller's.
"""
from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from core.llm.reasoning_claude import (ANSWER_ROOM_TOKENS, MIN_THINKING_BUDGET, THINKING_BUDGETS,
                                       thinking_fields)
from core.llm import reasoning_retry
from core.llm.reasoning_retry import at_level, at_level_async, refuses_thinking

ADAPTIVE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-4-6",
                   "claude-sonnet-4-6", "claude-opus-4-8", "claude-fable-5-2", "anthropic.claude-opus-5-5",
                   "global.anthropic.claude-opus-5-5", "anthropic.claude-opus-4-6-v1"]
BUDGETED_MODELS = ["claude-sonnet-4-5-20250929", "claude-haiku-4-5", "claude-opus-4-1-20250805",
                   "claude-sonnet-4-20250514", "anthropic.claude-sonnet-4-5-20250929-v1:0",
                   "us.anthropic.claude-haiku-4-5-20251001-v1:0", "anthropic.claude-opus-4-5-20251101-v1:0"]
NO_SETTING_MODELS = ["claude-3-haiku-20240307", "anthropic.claude-3-5-sonnet-20241022-v2:0",
                     "amazon.nova-pro-v1:0", "", None]
LEVELS = ["low", "medium", "high"]
ROOMY = 32000
LOGGER = "core.llm.reasoning_retry"


@pytest.fixture(autouse=True)
def no_refusal_remembered():
    """A refusal is remembered in the process: each test starts with none."""
    reasoning_retry.forget_refusals()
    yield
    reasoning_retry.forget_refusals()


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("model", ADAPTIVE_MODELS)
def test_claude_4_6_and_later_think_adaptively_at_the_level(model, level):
    assert thinking_fields(model, level, ROOMY) == {"thinking": {"type": "adaptive"},
                                                    "output_config": {"effort": level}}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("model", BUDGETED_MODELS)
def test_the_budget_only_models_get_the_levels_budget(model, level):
    assert thinking_fields(model, level, ROOMY) == {"thinking": {"type": "enabled",
                                                                 "budget_tokens": THINKING_BUDGETS[level]}}


def test_a_budget_never_reaches_past_what_max_tokens_allows():
    max_tokens = 8000
    fields = thinking_fields("claude-sonnet-4-5", "high", max_tokens)

    assert fields["thinking"]["budget_tokens"] == max_tokens - ANSWER_ROOM_TOKENS
    assert MIN_THINKING_BUDGET <= fields["thinking"]["budget_tokens"] < max_tokens


def test_no_budget_is_asked_when_max_tokens_leaves_no_room_for_one():
    assert thinking_fields("claude-haiku-4-5", "low", MIN_THINKING_BUDGET + ANSWER_ROOM_TOKENS - 1) is None


@pytest.mark.parametrize("model", NO_SETTING_MODELS)
def test_a_model_that_takes_no_setting_gets_nothing(model):
    assert thinking_fields(model, "high", ROOMY) is None


@pytest.mark.parametrize("effort", [None, "", "off", "minimal", "max"])
def test_a_level_that_is_off_or_unknown_sends_nothing(effort):
    assert thinking_fields("claude-opus-5-5", effort, ROOMY) is None


def _anthropic_400(message):
    import anthropic

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body)
    return anthropic.BadRequestError(message, response=response, body=body)


def _bedrock_error(status, message):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": "ValidationException", "Message": message},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, "Converse")


@pytest.mark.parametrize("error", [
    _anthropic_400("thinking.type.enabled: not supported for this model"),
    _anthropic_400("`budget_tokens` must be less than `max_tokens`"),
    _bedrock_error(400, "output_config.effort 'high' is not supported for this model"),
], ids=["anthropic thinking", "anthropic budget", "bedrock effort"])
def test_a_400_naming_the_thinking_setting_is_a_refusal_of_it(error):
    assert refuses_thinking(error) is True


@pytest.mark.parametrize("error", [
    _anthropic_400("prompt is too long: 210000 tokens > 200000 maximum"),
    _bedrock_error(403, "You don't have access to the model with the reasoning feature"),
    RuntimeError("thinking went wrong"),
], ids=["another 400", "a 403", "no status"])
def test_any_other_error_is_not(error):
    assert refuses_thinking(error) is False


class _Calls:
    """A call that raises its scripted errors in turn, then answers with the level it was asked at."""

    def __init__(self, *errors):
        self.errors, self.asked = list(errors), []

    def __call__(self, effort):
        self.asked.append(effort)
        if self.errors:
            raise self.errors.pop(0)
        return f"answered at {effort}"


def test_a_refused_setting_is_asked_once_more_without_it_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    call = _Calls(_anthropic_400("thinking.type.adaptive: not supported for this model"))

    assert at_level(call, "medium", route="anthropic", model="claude-x") == "answered at None"
    assert call.asked == ["medium", None]
    (line,) = [record.getMessage() for record in caplog.records if record.name == LOGGER]
    assert "route=anthropic model=claude-x refused the thinking setting" in line


def test_a_second_refusal_is_the_callers():
    refusal = _anthropic_400("thinking is not supported")
    call = _Calls(refusal, refusal)

    with pytest.raises(type(refusal)):
        at_level(call, "high", route="anthropic", model="claude-x")
    assert call.asked == ["high", None]


def test_any_other_error_is_raised_without_a_second_ask():
    call = _Calls(_anthropic_400("prompt is too long"))

    with pytest.raises(Exception, match="prompt is too long"):
        at_level(call, "high", route="anthropic", model="claude-x")
    assert call.asked == ["high"]


def test_with_no_level_the_call_is_asked_once_without_it():
    call = _Calls()

    assert at_level(call, None, route="anthropic", model="claude-x") == "answered at None"
    assert call.asked == [None]


def test_an_awaited_call_is_asked_once_more_the_same_way():
    call = _Calls(_bedrock_error(400, "thinking.type.enabled is not supported"))

    async def awaited(effort):
        return call(effort)

    assert asyncio.run(at_level_async(awaited, "low", route="bedrock", model="m")) == "answered at None"
    assert call.asked == ["low", None]


# --------------------------------------------------------------------------- the rule reads parameter names


@pytest.mark.parametrize("error", [
    _anthropic_400("model x-reasoning-large is overloaded, retry later"),
    _anthropic_400("deepthinking-7b: context length exceeded"),
    _anthropic_400("messages.1.content.0.thinking: Invalid `signature` in `thinking` block"),
    _anthropic_400("Invalid `signature` in `thinking` block"),
    _bedrock_error(400, "messages.1.content.0.redacted_thinking.data: invalid"),
], ids=["a model id", "inside a word", "a replayed block's path", "a replayed block's signature",
        "a replayed redacted block"])
def test_a_400_that_names_no_thinking_parameter_is_no_refusal(error):
    assert refuses_thinking(error) is False


@pytest.mark.parametrize("message", [
    "Unsupported parameter: 'reasoning_effort'", "reasoning is not supported", "`budget_tokens` too small",
    "output_config: extra inputs are not permitted", "thinking: unknown field"])
def test_each_thinking_parameter_named_is_a_refusal(message):
    assert refuses_thinking(_anthropic_400(message)) is True


def test_a_replayed_blocks_signature_400_is_raised_after_one_call():
    call = _Calls(_anthropic_400("Invalid `signature` in `thinking` block"))

    with pytest.raises(Exception, match="signature"):
        at_level(call, "high", route="anthropic", model="claude-x")
    assert call.asked == ["high"]


# --------------------------------------------------------------------------- a refusal is remembered


def test_a_refusal_is_remembered_logged_once_and_forgotten_after_its_time(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    clock = [5000.0]
    monkeypatch.setattr(reasoning_retry, "_now", lambda: clock[0])
    refusal = _anthropic_400("thinking is not supported")

    at_level(_Calls(refusal), "high", route="anthropic", model="claude-x")
    at_level(_Calls(refusal), "high", route="anthropic", model="claude-x")

    assert reasoning_retry.refusal_remembered("anthropic", "claude-x")
    assert not reasoning_retry.refusal_remembered("anthropic", "claude-y")
    assert not reasoning_retry.refusal_remembered("bedrock", "claude-x")
    assert len([record for record in caplog.records if record.name == LOGGER]) == 1
    clock[0] += reasoning_retry.REFUSAL_MEMORY_SECONDS + 1
    assert not reasoning_retry.refusal_remembered("anthropic", "claude-x")
