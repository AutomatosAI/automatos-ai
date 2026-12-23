"""Issue #2110: OpenRouter explicit thinking_level='off' sends reasoning.effort='none'.

Think-by-default OpenRouter models (e.g. qwen/qwen3.7-flash, qwen/qwen4-35b-a3b,
deepseek/deepseek-v4.1-flash-1214) keep reasoning enabled when the ``reasoning`` field is omitted.
When an agent or caller explicitly configures ``thinking_level='off'`` on OpenRouter for a model
marked ``supports_reasoning=True``, Automatos sends ``extra_body.reasoning = {"effort": "none"}``.
Models with mandatory reasoning (e.g. google/gemini-helium, google/gemini-3.5-flash-lite) refuse
``effort: "none"`` with HTTP 400; Automatos retries once without ``reasoning`` and remembers the
refusal in a separate ``scope="off"`` slot so ``low``/``medium``/``high`` calls are unaffected.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from core.llm import budget_snapshot, reasoning_request, reasoning_retry
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_chat_request import chat_kwargs
from core.llm.reasoning_retry import REFUSAL_SCOPE_OFF, REFUSAL_SCOPE_ON

MARKED = "qwen/qwen4-35b-a3b"
NOT_MARKED = "qwen/qwen3-235b-a22b-2507"
MESSAGES = [{"role": "user", "content": "Say OK in one word."}]
WS = uuid.UUID("a3f07d11-1c45-4c8d-9e8e-202612220001")
DETAILS = [{"type": "reasoning.text", "text": "hidden", "id": "r1", "index": 0}]
CALL = NS(id="c1", type="function", function=NS(name="weather", arguments='{"city": "Paris"}'))
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
LOGGER = "core.llm.reasoning_request"


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    reads = []

    def read(slug, model, owner):
        reads.append((slug, model, owner))
        return model == MARKED

    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", read)
    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: budget_snapshot.NOT_THINKING)
    yield reads
    reasoning_request.forget()


def _config(provider=LLMProvider.OPENROUTER, model=MARKED, level="off", max_tokens=4000, **extra) -> LLMConfig:
    return LLMConfig(provider=provider, model=model, max_tokens=max_tokens, api_key="k",
                     reasoning_effort=level, **extra)


class _Refused(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code
        self.body = {"error": {"message": message, "code": status_code}}


class _Completions:
    def __init__(self, *answers):
        self.sent, self.answers = [], list(answers)

    def create(self, **kwargs):
        self.sent.append(kwargs)
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, list):
            return iter(answer)
        raw = {"content": "ok"}
        message = NS(content="ok", tool_calls=None, model_dump=lambda: raw)
        return NS(choices=[NS(message=message, finish_reason="stop")], model=MARKED, usage=None, id="gen-1")


def _openrouter(*answers, level="off", model=MARKED):
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider

    made = OpenAICompatibleProvider(_config(model=model, level=level))
    made.client = NS(chat=NS(completions=_Completions(*answers)))
    return made


# ── fragment & request shape ────────────────────────────────────────────────


@pytest.mark.parametrize("level", ["off", "  OFF "])
def test_openrouter_explicit_off_sends_effort_none_for_reasoning_model(level):
    cfg = _config(level=level)
    fragment = reasoning_request.request_fragment(cfg)
    assert fragment == {"extra_body": {"reasoning": {"effort": "none"}}}
    assert reasoning_request.effort_for(cfg) is None
    assert reasoning_request.asks_thinking(fragment) is False
    assert reasoning_request.replays_reasoning(cfg, fragment) is False
    assert reasoning_request.asks_reasoning_model(cfg, fragment) is False


def test_openrouter_unset_sends_nothing_and_does_not_read_catalogue(catalogue):
    for level in (None, "", "unknown"):
        assert reasoning_request.request_fragment(_config(level=level)) == {}
    assert catalogue == []


def test_openrouter_explicit_off_sends_nothing_for_non_reasoning_model():
    assert reasoning_request.request_fragment(_config(model=NOT_MARKED, level="off")) == {}


@pytest.mark.parametrize("provider", [
    LLMProvider.OPENAI, LLMProvider.AZURE, LLMProvider.OWN_SERVER,
    LLMProvider.ANTHROPIC, LLMProvider.AWS_BEDROCK, LLMProvider.GOOGLE,
    LLMProvider.GROK, LLMProvider.HUGGINGFACE, LLMProvider.DEEPSEEK, LLMProvider.NVIDIA,
])
def test_other_routes_send_nothing_for_explicit_off_and_never_read_catalogue(provider, catalogue):
    assert reasoning_request.request_fragment(_config(provider=provider, level="off")) == {}
    assert catalogue == []


def test_openrouter_explicit_off_merges_with_usage_and_keeps_level_off_budget():
    provider = _openrouter(level="off")
    asyncio.run(provider.generate_response(MESSAGES))
    (sent,) = provider.client.chat.completions.sent
    assert sent["extra_body"] == {"usage": {"include": True}, "reasoning": {"effort": "none"}}
    assert sent["max_tokens"] == 4000
    assert sent["temperature"] == 0.7


def test_openrouter_explicit_off_does_not_replay_reasoning_details_or_use_enlarged_budget():
    earlier = {"role": "assistant", "content": "Checking.", "reasoning_blocks": DETAILS}
    cfg = _config(level="off", max_tokens=20_000, max_tokens_level_off=4000)
    sent = chat_kwargs(cfg, [*MESSAGES, earlier], sampling=True, completion_tokens=False)
    assert sent["extra_body"] == {"reasoning": {"effort": "none"}}
    assert sent["max_tokens"] == 4000
    assert sent["messages"][1] == {"role": "assistant", "content": "Checking."}


# ── activation & failover ───────────────────────────────────────────────────


def test_with_thinking_level_off_preserves_off_without_budget_enlargement_or_db_read(catalogue):
    base = _config(level=None)
    off_cfg = reasoning_request.with_thinking_level(base, "off")
    assert off_cfg.reasoning_effort == "off"
    assert off_cfg.max_tokens == 4000 and off_cfg.max_tokens_level_off is None
    assert catalogue == []
    assert reasoning_request.with_thinking_level(off_cfg, "high") == off_cfg  # idempotent


def test_with_thinking_level_async_off_preserves_off_without_db_read(catalogue):
    base = _config(level=None)
    off_cfg = asyncio.run(reasoning_request.with_thinking_level_async(base, "off"))
    assert off_cfg.reasoning_effort == "off"
    assert off_cfg.max_tokens == 4000 and off_cfg.max_tokens_level_off is None
    assert catalogue == []


def test_failover_clone_keeps_explicit_off_without_enlarging_budget(catalogue):
    off_cfg = reasoning_request.with_thinking_level(_config(model=NOT_MARKED, level=None), "off")
    moved = dataclasses.replace(off_cfg, model=MARKED)
    rederived = asyncio.run(reasoning_request.for_its_model(moved))
    assert rederived.reasoning_effort == "off"
    assert rederived.max_tokens == 4000 and rederived.max_tokens_level_off is None
    assert catalogue == []
    assert reasoning_request.request_fragment(rederived) == {"extra_body": {"reasoning": {"effort": "none"}}}


def test_auto_activation_with_off_reaches_openrouter_request_as_effort_none(monkeypatch):
    from core.llm.key_resolver import ResolvedKey
    from modules.agents.factory.agent_factory import AgentFactory

    factory = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(factory, "_tier_llm_config",
                        lambda *a, **k: {"provider": "openrouter", "model": MARKED, "max_tokens": 4000})
    monkeypatch.setattr(factory, "_seat_policy_config", lambda agent, agent_id, built: built)
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)

    async def resolve(*a, **k):
        return ResolvedKey(api_key="sk-or-test", source="platform", is_byok=False, provider="openrouter")

    monkeypatch.setattr(factory, "_resolve_api_key", resolve)
    auto = NS(name="Auto", is_system_agent=True, slug=f"auto-{WS}", workspace_id=WS,
              configuration={"thinking_level": "off"})
    built = factory._activation_llm_config(auto, 1, False, None, workspace_id=WS)
    manager, _, _ = asyncio.run(factory._activation_llm_manager(built, auto, 1, WS))

    assert manager.config.reasoning_effort == "off"
    assert manager.config.max_tokens == 4000
    sent = chat_kwargs(manager.config, MESSAGES, sampling=True, completion_tokens=False)
    assert sent["extra_body"] == {"reasoning": {"effort": "none"}}


# ── mandatory-reasoning refusal & scope isolation ───────────────────────────


MANDATORY_400 = "Reasoning is mandatory for this endpoint and cannot be disabled."


def test_mandatory_reasoning_400_retries_without_reasoning_and_remembers_only_off_scope(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    provider_off = _openrouter(_Refused(MANDATORY_400), level="off")

    answer = asyncio.run(provider_off.generate_response(MESSAGES, tools=TOOLS))
    assert answer.content == "ok"
    first, second = provider_off.client.chat.completions.sent
    assert first["extra_body"] == {"usage": {"include": True}, "reasoning": {"effort": "none"}}
    assert second["extra_body"] == {"usage": {"include": True}}
    assert second["tools"] == first["tools"]
    assert caplog.text.count("refused disabling reasoning") == 1
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_OFF) is True
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_ON) is False

    # Second call with level="off" omits reasoning directly without hitting 400 again.
    asyncio.run(provider_off.generate_response(MESSAGES))
    third = provider_off.client.chat.completions.sent[2]
    assert third["extra_body"] == {"usage": {"include": True}}
    assert caplog.text.count("refused disabling reasoning") == 1

    # Scope isolation: an explicit high-thinking call on the SAME mandatory-reasoning model still sends effort="high".
    provider_high = _openrouter(level="high")
    asyncio.run(provider_high.generate_response(MESSAGES))
    (sent_high,) = provider_high.client.chat.completions.sent
    assert sent_high["extra_body"] == {"usage": {"include": True}, "reasoning": {"effort": "high"}}


def test_refusing_high_level_does_not_suppress_explicit_off_and_forget_clears_both():
    reasoning_retry.remember_refusal("openrouter", MARKED, scope=REFUSAL_SCOPE_ON)
    assert reasoning_request.effort_for(_config(level="high")) is None
    assert reasoning_request.request_fragment(_config(level="off")) == {
        "extra_body": {"reasoning": {"effort": "none"}}
    }

    reasoning_retry.remember_refusal("openrouter", MARKED, scope=REFUSAL_SCOPE_OFF)
    assert reasoning_request.request_fragment(_config(level="off")) == {}

    reasoning_request.forget()
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_ON) is False
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_OFF) is False
    assert reasoning_request.request_fragment(_config(level="off")) == {
        "extra_body": {"reasoning": {"effort": "none"}}
    }


def test_stream_response_retries_without_reasoning_on_mandatory_400():
    chunk = NS(model=MARKED, usage=None, choices=[NS(finish_reason="stop",
               delta=NS(content="ok", tool_calls=None, model_dump=lambda: {"content": "ok"}))])
    provider = _openrouter(_Refused(MANDATORY_400), [chunk], level="off")

    answer = asyncio.run(provider.stream_response(MESSAGES))
    assert answer.content == "ok"
    first, second = provider.client.chat.completions.sent
    assert first["extra_body"] == {"usage": {"include": True}, "reasoning": {"effort": "none"}}
    assert second["extra_body"] == {"usage": {"include": True}}
    assert second["stream"] is True


def test_effort_none_refusal_wording_and_non_sampling_retry_stay_clean(monkeypatch):
    monkeypatch.setattr(reasoning_request, "_read_mark", lambda slug, model, owner: True)
    msg = "Invalid value for 'reasoning.effort': 'none' is not supported"
    assert reasoning_retry.refuses_thinking(_Refused(msg)) is True

    provider = _openrouter(_Refused(msg), level="off", model="anthropic/claude-haiku-5.5")
    answer = asyncio.run(provider.generate_response(MESSAGES))
    assert answer.content == "ok"
    first, second = provider.client.chat.completions.sent
    assert "temperature" not in first and "temperature" not in second
    assert first["extra_body"]["reasoning"] == {"effort": "none"}
    assert "reasoning" not in second["extra_body"]


def test_for_its_model_restores_saved_budget_when_off_has_max_tokens_level_off():
    cfg = _config(level="off", max_tokens=20_000, max_tokens_level_off=4000)
    rederived = asyncio.run(reasoning_request.for_its_model(cfg))
    assert rederived.reasoning_effort == "off"
    assert rederived.max_tokens == 4000 and rederived.max_tokens_level_off is None


def test_anthropic_stream_skips_effort_for_when_level_is_off(monkeypatch):
    from core.llm.clients import anthropic_client
    from core.llm.clients.base import LLMResponse

    called = []
    monkeypatch.setattr(anthropic_client, "effort_for", lambda cfg: called.append(cfg) or "high")
    monkeypatch.setattr(anthropic_client.AnthropicProvider, "_initialize_client", lambda self: None)
    provider = anthropic_client.AnthropicProvider(
        _config(provider=LLMProvider.ANTHROPIC, model="claude-haiku-5-5", level="off"))
    provider.client = object()

    async def fake_read_live(messages, tools, heard, effort=None):
        assert effort is None
        return LLMResponse(content="ok", usage={}, model="claude-haiku-5-5", provider="anthropic",
                           tool_calls=None, finish_reason="stop", streamed=False)

    monkeypatch.setattr(provider, "_read_live", fake_read_live)
    answer = asyncio.run(provider._stream_response(MESSAGES))
    assert answer.content == "ok" and called == []


MASKED_OR_400 = "Model call failed: invalid request (400)"


def test_openrouter_masked_400_retries_and_remembers_only_when_retry_succeeds(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    provider = _openrouter(_Refused(MASKED_OR_400), level="off")

    answer = asyncio.run(provider.generate_response(MESSAGES))
    assert answer.content == "ok"
    first, second = provider.client.chat.completions.sent
    assert first["extra_body"]["reasoning"] == {"effort": "none"}
    assert "reasoning" not in second["extra_body"]
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_OFF) is True
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_ON) is False
    assert caplog.text.count("refused disabling reasoning") == 1


def test_openrouter_masked_400_does_not_poison_refusal_memory_when_retry_also_fails():
    provider = _openrouter(_Refused(MASKED_OR_400), _Refused(MASKED_OR_400), level="off")

    with pytest.raises(_Refused):
        asyncio.run(provider.generate_response(MESSAGES))
    assert len(provider.client.chat.completions.sent) == 2
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_OFF) is False
    assert reasoning_retry.refusal_remembered("openrouter", MARKED, scope=REFUSAL_SCOPE_ON) is False


def test_masked_400_does_not_retry_on_non_openrouter_routes():
    create = _Completions(_Refused(MASKED_OR_400))
    with pytest.raises(_Refused):
        reasoning_request.create_without_refused(
            create.create, {"model": MARKED, "reasoning_effort": "high"},
            _config(provider=LLMProvider.OPENAI, level="high"), reasoning_request.without_reasoning)
    assert len(create.sent) == 1
