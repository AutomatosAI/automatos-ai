"""PRD-293 US-206: one rule for a refused thinking level, on every route and every retry path.

``reasoning_retry.refuses_thinking`` says whether an error refuses the level: a 400 whose answer
names the setting. The Anthropic and Bedrock calls (``at_level``) and the Chat Completions calls
(``reasoning_request.create_without_refused``) both read it. A route that first refuses the tools
and then the level is asked without each in turn: the level never fails the call.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from core.llm import reasoning_request
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.reasoning_retry import refuses_thinking

MARKED = "thinker-1"
MESSAGES = [{"role": "user", "content": "Plan the week."}]
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
LOGGER = "core.llm.reasoning_request"


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    """The catalogue marks MARKED as reasoning."""
    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", lambda slug, model, owner: model == MARKED)
    yield
    reasoning_request.forget()


def _openai_400(message):
    body = {"error": {"message": message, "type": "invalid_request_error"}}
    response = httpx.Response(400, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
                              json=body)
    return openai.BadRequestError(message, response=response, body=body)


class _Completions:
    """A stub SDK: answers each call in turn from ``answers`` (an exception is raised), keeps ``sent``."""

    def __init__(self, *answers):
        self.sent, self.answers = [], list(answers)

    def create(self, **kwargs):
        self.sent.append(kwargs)
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        message = NS(content="ok", tool_calls=None, model_dump=lambda: {"content": "ok"})
        return NS(choices=[NS(message=message, finish_reason="stop")], model="m", usage=None, id="gen-1")


def _openrouter(*answers):
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider

    made = OpenAICompatibleProvider(LLMConfig(provider=LLMProvider.OPENROUTER, model=MARKED, max_tokens=4000,
                                              api_key="k", reasoning_effort="high"))
    made.client = NS(chat=NS(completions=_Completions(*answers)))
    return made


@pytest.mark.parametrize("message", [
    "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
    "thinking.type.enabled: not supported for this model",
    "output_config.effort is not supported for this model",
], ids=["reasoning_effort", "thinking", "effort"])
def test_a_chat_completions_400_naming_the_setting_is_a_refusal(message):
    assert refuses_thinking(_openai_400(message)) is True


def test_a_chat_completions_400_about_anything_else_is_not():
    assert refuses_thinking(_openai_400("This model's maximum context length is 8192 tokens.")) is False


def test_a_chat_completions_call_refused_for_thinking_is_asked_once_more_without_it():
    create = _Completions(_openai_400("thinking is not supported for this model"))

    config = LLMConfig(provider=LLMProvider.OPENAI, model=MARKED, api_key="k", reasoning_effort="high")
    reasoning_request.create_without_refused(create.create, {"model": MARKED, "reasoning_effort": "high"}, config,
                                             reasoning_request.without_reasoning)

    assert [("reasoning_effort" in sent) for sent in create.sent] == [True, False]


def test_a_route_that_refuses_the_tools_then_the_level_is_asked_without_each_in_turn(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    provider = _openrouter(RuntimeError("This endpoint does not support tool use"),
                           _openai_400("Reasoning is not supported for this model"))

    answer = asyncio.run(provider.generate_response(MESSAGES, tools=TOOLS))

    first, second, third = provider.client.chat.completions.sent
    assert answer.content == "ok"
    assert "tools" in first and "tools" not in second and "tools" not in third
    assert first["extra_body"]["reasoning"] == second["extra_body"]["reasoning"] == {"effort": "high"}
    assert "reasoning" not in third.get("extra_body", {})
    assert "refused the thinking level" in caplog.text
