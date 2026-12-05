"""PRD-293: Auto's thinking level, the fixes to the request side.

* The budget a level enlarges is the route's own: a Claude that takes a fixed budget gets its level's
  budget on top of the saved one; an Anthropic call never asks for more than the SDK sends without a
  stream; the saved budget is kept for a request that goes without the level.
* Only a route and model the level reaches are enlarged; the dial is locked by the same rule, read
  from the catalogue's answer (``takes_thinking_level``).
* OpenRouter: an answer's ``reasoning_details`` go back on the next tool round, unchanged and in order.
* A refusal is remembered for its route and model, and logged once.
* A catalogue sync forgets what the process held; a failed read is kept a few seconds, logged once.
* A spoken turn is Off with the agent's saved budget; a failover clone re-derives its budget.
* Grok and HuggingFace send no message's ``reasoning_blocks``.

No database: the catalogue read is replaced (it marks every model; only the route rule decides), and
each SDK client is a stub that keeps what it was sent.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from config import config
from core.llm import budget_snapshot, reasoning_request, reasoning_retry
from core.llm.clients.anthropic_limits import NONSTREAMING_MAX_TOKENS, nonstreaming_max_tokens
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.reasoning_claude import THINKING_BUDGETS

MARKED = "thinker-1"
SAVED = 4000
QUESTION = [{"role": "user", "content": "Weather in Paris?"}]
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
REQUEST_LOGGER = "core.llm.reasoning_request"
REAL_READ = reasoning_request._read_mark


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    """The catalogue marks every model as reasoning; the reads it answered are kept."""
    reads = []

    def read(slug, model, owner):
        reads.append((slug, model, owner))
        return True

    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", read)
    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: budget_snapshot.NOT_THINKING)
    yield reads
    reasoning_request.forget()


def _config(provider, model=MARKED, level=None, max_tokens=SAVED, **extra) -> LLMConfig:
    return LLMConfig(provider=provider, model=model, max_tokens=max_tokens, api_key="k", reasoning_effort=level,
                     **extra)


class _Refused(Exception):
    """A provider's 400, as the OpenAI SDK raises it (``status_code``, ``body``)."""

    def __init__(self, message: str):
        super().__init__(message)
        self.status_code = 400
        self.body = {"message": message}


def _message(content="ok", tool_calls=None, details=None):
    raw = {"content": content, **({"reasoning_details": details} if details else {})}
    return NS(content=content, tool_calls=tool_calls, model_dump=lambda: raw)


class _Completions:
    """A stub SDK: answers each call in turn (an exception is raised, a message is the answer)."""

    def __init__(self, *answers):
        self.sent, self.answers = [], list(answers)

    def create(self, **kwargs):
        self.sent.append(kwargs)
        answer = self.answers.pop(0) if self.answers else _message()
        if isinstance(answer, Exception):
            raise answer
        return NS(choices=[NS(message=answer, finish_reason="stop")], model="m", usage=None, id="gen-1")


def _openrouter(*answers, level="high"):
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider

    made = OpenAICompatibleProvider(_config(LLMProvider.OPENROUTER, level=level))
    made.client = NS(chat=NS(completions=_Completions(*answers)))
    return made


# ── 1. the enlarged budget, per route ───────────────────────────────────────


@pytest.mark.parametrize("provider, model", [
    (LLMProvider.ANTHROPIC, "claude-sonnet-4-5-20250929"),
    (LLMProvider.AWS_BEDROCK, "anthropic.claude-sonnet-4-5-20250929-v1:0"),
])
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_a_claude_that_takes_a_fixed_budget_gets_its_levels_budget_on_top(provider, model, effort):
    leveled = reasoning_request.with_thinking_level(_config(provider, model), effort)

    expected = SAVED + THINKING_BUDGETS[effort]
    if provider == LLMProvider.ANTHROPIC:
        expected = min(expected, nonstreaming_max_tokens(model))
    assert (leveled.max_tokens, leveled.max_tokens_level_off) == (expected, SAVED)


def test_an_anthropic_budget_never_reaches_past_what_a_call_without_a_stream_takes():
    model = "claude-opus-5-5"
    leveled = reasoning_request.with_thinking_level(_config(LLMProvider.ANTHROPIC, model, max_tokens=16_000), "high")

    assert leveled.max_tokens == nonstreaming_max_tokens(model) <= NONSTREAMING_MAX_TOKENS


def test_a_saved_budget_is_never_lowered_by_the_level():
    leveled = reasoning_request.with_thinking_level(
        _config(LLMProvider.ANTHROPIC, "claude-opus-5-5", max_tokens=NONSTREAMING_MAX_TOKENS + 5000), "high")

    assert leveled.max_tokens == NONSTREAMING_MAX_TOKENS + 5000


def test_the_openai_retry_without_the_level_is_the_request_with_the_level_off():
    from core.llm.clients.openai_client import OpenAIProvider

    provider = OpenAIProvider(_config(LLMProvider.OPENAI, "gpt-4.1", level="high", max_tokens=20_000,
                                      max_tokens_level_off=SAVED))
    provider.client = NS(chat=NS(completions=_Completions(_Refused("Unsupported parameter: 'reasoning_effort'"))))

    asyncio.run(provider.generate_response(QUESTION))

    first, second = provider.client.chat.completions.sent
    assert first["max_completion_tokens"] == 20_000 and "temperature" not in first
    assert "reasoning_effort" not in second and "max_completion_tokens" not in second
    assert second["max_tokens"] == SAVED and second["temperature"] == provider.config.temperature


# ── 2. only a route and model the level reaches ─────────────────────────────


@pytest.mark.parametrize("provider, model", [
    (LLMProvider.GOOGLE, MARKED), (LLMProvider.GROK, MARKED), (LLMProvider.HUGGINGFACE, MARKED),
    (LLMProvider.DEEPSEEK, MARKED), (LLMProvider.NVIDIA, MARKED),
    (LLMProvider.AWS_BEDROCK, "amazon.nova-pro-v1:0"), (LLMProvider.AWS_BEDROCK, "meta.llama3-70b-instruct-v1:0"),
    (LLMProvider.ANTHROPIC, "claude-3-haiku-20240307"), (LLMProvider.ANTHROPIC, "claude-unknown-9"),
], ids=["google", "grok", "huggingface", "deepseek", "nvidia", "bedrock nova", "bedrock llama",
        "an old claude", "an unknown claude"])
def test_a_route_the_level_does_not_reach_is_never_enlarged(catalogue, provider, model):
    leveled = reasoning_request.with_thinking_level(_config(provider, model), "high")

    assert (leveled.max_tokens, leveled.max_tokens_level_off) == (SAVED, None)
    assert reasoning_request.takes_level(leveled) is False
    assert reasoning_request.effort_for(leveled) is None
    assert catalogue == []                         # the rule says no before the catalogue is asked


def _row(**kw):
    base = dict(
        id=1, provider="anthropic", serving_provider="anthropic", model_id="claude-opus-5-5",
        display_name="A model", model_family="f", description="d", context_window=200_000,
        max_output_tokens=64_000, input_cost_per_1k_tokens=0.001, output_cost_per_1k_tokens=0.002,
        capabilities={}, recommended_for=[], supports_functions=True, supports_vision=False,
        supports_streaming=True, status="active", sourcing="direct", category=None, tags=[],
        is_featured=False, is_default=False, is_suggested=False, requires_plan=None, install_count=0,
        supports_reasoning=True,
    )
    return NS(**{**base, **kw})


@pytest.mark.parametrize("row, takes", [
    (_row(), True),
    (_row(serving_provider="openrouter", model_id="vendor/thinker"), True),
    (_row(serving_provider="openrouter", model_id="vendor/plain", supports_reasoning=False), False),
    (_row(serving_provider="google", model_id="gemini-3-pro"), False),
    (_row(serving_provider="bedrock", model_id="amazon.nova-pro-v1:0"), False),
    (_row(model_id="claude-3-haiku-20240307"), False),
], ids=["a marked claude", "a marked openrouter model", "an unmarked model", "google", "bedrock nova",
        "an old claude"])
def test_the_catalogues_answer_says_whether_the_model_takes_a_level(row, takes):
    from api.llm_marketplace import _model_to_out

    assert _model_to_out(row).takes_thinking_level is takes


# ── 3. OpenRouter's reasoning_details ───────────────────────────────────────

DETAILS = [
    {"type": "reasoning.text", "text": "Check the weather first.", "signature": "sig-1", "id": "r1",
     "format": "anthropic-claude-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "enc-2", "id": "r2", "format": "anthropic-claude-v1", "index": 1},
]
CALL = NS(id="c1", type="function", function=NS(name="weather", arguments='{"city": "Paris"}'))


def _assistant(sent):
    (message,) = [message for message in sent["messages"] if message.get("role") == "assistant"]
    return message


def _second_round(provider):
    from modules.tools.execution.tool_loop import _build_assistant_tool_message

    first = asyncio.run(provider.generate_response(QUESTION, TOOLS))
    assistant = _build_assistant_tool_message(first.tool_calls, first.content, first.reasoning_blocks)
    asyncio.run(provider.generate_response(
        [*QUESTION, assistant, {"role": "tool", "tool_call_id": "c1", "content": "18C"}], TOOLS))
    return first, provider.client.chat.completions.sent[1]


def test_openrouter_sends_an_answers_reasoning_details_back_unchanged_and_in_order():
    provider = _openrouter(_message("", [CALL], DETAILS), _message("18C and sunny."))

    first, second = _second_round(provider)

    assert first.reasoning_blocks == DETAILS
    assert _assistant(second)["reasoning_details"] == DETAILS
    assert not any("reasoning_blocks" in message for message in second["messages"])


def test_with_the_level_off_openrouter_sends_no_reasoning_details():
    provider = _openrouter(_message("", [CALL], DETAILS), _message("18C and sunny."), level=None)

    _, second = _second_round(provider)

    assert "reasoning_details" not in _assistant(second) and "reasoning_blocks" not in _assistant(second)


def test_another_route_with_the_level_sends_no_reasoning_details():
    from core.llm.clients.openai_chat_request import chat_kwargs

    earlier = {"role": "assistant", "content": "x", "reasoning_blocks": DETAILS}
    sent = chat_kwargs(_config(LLMProvider.OPENAI, level="high"), [*QUESTION, earlier], sampling=True,
                       completion_tokens=False)

    assert sent["messages"][1] == {"role": "assistant", "content": "x"}


def _chunk(pieces):
    raw = {"content": None, "reasoning_details": pieces}
    return NS(model="m", usage=None, choices=[NS(finish_reason=None, delta=NS(model_dump=lambda: raw))])


def test_a_streams_reasoning_details_are_joined_by_block_in_order():
    from core.llm.clients.openai_compatible_client import OPENROUTER, _StreamAssembler

    assembler = _StreamAssembler()
    for pieces in ([{"type": "reasoning.text", "text": "Check ", "index": 0, "format": "f"}],
                   [{"type": "reasoning.text", "text": "the weather.", "index": 0}],
                   [{"type": "reasoning.text", "text": "", "signature": "sig-1", "index": 0}],
                   [{"type": "reasoning.encrypted", "data": "enc-2", "index": 1}]):
        assembler.feed(_chunk(pieces))

    assert assembler.response(OPENROUTER, streamed=True).reasoning_blocks == [
        {"type": "reasoning.text", "text": "Check the weather.", "index": 0, "format": "f", "signature": "sig-1"},
        {"type": "reasoning.encrypted", "data": "enc-2", "index": 1}]
    assert assembler.response("deepseek", streamed=True).reasoning_blocks is None


# ── 4. a refusal is remembered ──────────────────────────────────────────────


def test_after_a_refusal_the_next_call_goes_without_the_level_and_it_is_logged_once(caplog):
    caplog.set_level(logging.WARNING, logger=REQUEST_LOGGER)
    provider = _openrouter(_Refused("Reasoning is not supported for this model"))

    asyncio.run(provider.generate_response(QUESTION))
    asyncio.run(provider.generate_response(QUESTION))

    sent = provider.client.chat.completions.sent
    assert ["reasoning" in (body.get("extra_body") or {}) for body in sent] == [True, False, False]
    assert caplog.text.count("refused the thinking level") == 1
    assert reasoning_retry.refusal_remembered("openrouter", MARKED)


# ── 5. a catalogue sync forgets ─────────────────────────────────────────────


def test_a_catalogue_sync_forgets_the_marks_and_the_refusals_it_held(catalogue, monkeypatch):
    from core.services import provider_catalog_sync as sync_module

    leveled = _config(LLMProvider.OPENROUTER, level="high")
    reasoning_request.catalogue_marks_reasoning(leveled)
    reasoning_retry.remember_refusal("openrouter", MARKED)
    monkeypatch.setattr(sync_module.ProviderCatalogSync, "_refresh", lambda self, *a, **k: {"status": "completed"})
    monkeypatch.setattr(sync_module, "suggest_after_refresh", lambda *a, **k: None)
    monkeypatch.setattr(sync_module, "tell_models_retired", lambda *a, **k: None)

    sync_module.ProviderCatalogSync(db=MagicMock()).sync("openrouter")

    assert not reasoning_retry.refusal_remembered("openrouter", MARKED)
    reasoning_request.catalogue_marks_reasoning(leveled)
    assert len(catalogue) == 2                     # read again after the sync


# ── 8. a failed read is kept ────────────────────────────────────────────────


class _BrokenSession:
    def query(self, *args):
        raise RuntimeError("the database is down")

    def close(self):
        pass


def test_a_failed_read_is_kept_and_logged_once(monkeypatch, caplog):
    caplog.set_level(logging.ERROR, logger=REQUEST_LOGGER)
    monkeypatch.setattr(reasoning_request, "_read_mark", REAL_READ)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: _BrokenSession())
    leveled = _config(LLMProvider.OPENROUTER, level="high")

    assert [reasoning_request.catalogue_marks_reasoning(leveled) for _ in range(3)] == [False] * 3
    assert len([record for record in caplog.records if record.name == REQUEST_LOGGER]) == 1


# ── 7. spoken and failover ──────────────────────────────────────────────────

OPUS, HAIKU, SONNET_4_5 = "claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-4-5-20250929"
ENLARGED = 20_000
WS = "6a0f3c1e-2b4d-4e8f-9a1b-5b0e40000001"


def _auto_runtime():
    """Auto on Opus with its level on: the budget the level enlarged, the saved one kept."""
    from core.llm.manager import LLMManager
    from modules.agents.factory.agent_factory import AgentLifecycle, AgentMetadata, AgentRuntime

    leveled = _config(LLMProvider.ANTHROPIC, OPUS, level="high", max_tokens=ENLARGED, max_tokens_level_off=SAVED)
    manager = LLMManager(config=leveled, workspace_id=WS, agent_id=1, is_byok=False)
    return AgentRuntime(agent_id=1, metadata=AgentMetadata(name="Auto", agent_type="orchestrator", persona="Auto"),
                        llm_manager=manager, lifecycle_state=AgentLifecycle.ACTIVE, created_at=datetime.now(),
                        tools=[], is_byok=False, resolved_provider="anthropic")


def _turn_factory(monkeypatch):
    from core.llm.key_resolver import ResolvedKey
    from modules.agents.factory.agent_factory import AgentFactory

    factory = AgentFactory(db_session=MagicMock())
    key = ResolvedKey(api_key="platform-key", source="env", is_byok=False, provider="anthropic")

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return key

    monkeypatch.setattr(factory, "_platform_unfunded", lambda ws: None)
    monkeypatch.setattr(factory, "_resolve_api_key", resolve)
    monkeypatch.setattr(factory, "_model_ceiling", lambda model_id, *_route: 64_000)
    monkeypatch.setattr("core.llm.model_policy.check_model_for_agent",
                        lambda db, ws, model_id, *, orchestrator_seat, provider=None: (True, "allowed"))
    return factory


def test_a_spoken_turn_is_off_with_the_agents_saved_budget(monkeypatch):
    from consumers.chatbot import spoken_model as sm

    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", HAIKU)
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", "anthropic")

    spoken = asyncio.run(sm.spoken_turn_runtime(_turn_factory(monkeypatch), _auto_runtime(), WS))

    made = spoken.llm_manager.config
    assert (made.model, made.reasoning_effort) == (HAIKU, None)
    assert (made.max_tokens, made.max_tokens_level_off) == (SAVED, None)


def test_a_requested_model_keeps_the_level_its_budget_derived_for_that_model(monkeypatch):
    from consumers.chatbot import spoken_model as sm

    wanted = sm.SpokenModel(provider="anthropic", model=SONNET_4_5)
    moved = asyncio.run(sm.runtime_on(_turn_factory(monkeypatch), _auto_runtime(), WS, wanted,
                                      orchestrator_seat=False, label="requested"))

    made = moved.llm_manager.config
    assert made.reasoning_effort == "high"
    expected = min(SAVED + THINKING_BUDGETS["high"], nonstreaming_max_tokens(SONNET_4_5))
    assert (made.max_tokens, made.max_tokens_level_off) == (expected, SAVED)


class _Sibling:
    """A stand-in manager: keeps the config the failover built it with."""

    made = []

    def __init__(self, config, service_name=None, **_ctx):
        self.config = config
        _Sibling.made.append(config)

    async def generate_response(self, messages, tools):
        return "answered"


@pytest.mark.parametrize("start, target, budget", [
    (_config(LLMProvider.OPENROUTER, level="high", max_tokens=ENLARGED, max_tokens_level_off=SAVED),
     "vendor/plain", SAVED),
    (_config(LLMProvider.OPENROUTER, "vendor/plain", level="high"), MARKED,
     SAVED + int(SAVED * config.LLM_THINKING_ALLOWANCE_RATIO)),
], ids=["onto a model the level does not reach", "onto one it reaches"])
def test_a_failover_clone_derives_its_budget_for_the_model_it_lands_on(monkeypatch, catalogue, start, target, budget):
    from core.llm import failover

    monkeypatch.setattr(reasoning_request, "_read_mark", lambda slug, model, owner: model == MARKED)
    monkeypatch.setattr("core.llm.manager.LLMManager", _Sibling)
    _Sibling.made = []
    manager = NS(config=start, service_name="chat", _tracking_ctx={})

    asyncio.run(failover.answer_on_failover(manager, target, QUESTION, None))

    (made,) = _Sibling.made
    assert (made.model, made.max_tokens, made.reasoning_effort) == (target, budget, "high")


# ── a stored credential keeps every field ───────────────────────────────────


def test_a_level_on_a_config_keyed_from_the_credential_store_reaches_the_request(monkeypatch):
    from core.llm import manager as llm_manager
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider

    monkeypatch.setattr(llm_manager, "get_credential_data",
                        lambda provider, environment=None, service_name="orchestrator": {"api_key": "stored-key"})
    given = LLMConfig(provider=LLMProvider.OPENROUTER, model=MARKED, max_tokens=ENLARGED, api_key=None,
                      reasoning_effort="high", max_tokens_level_off=SAVED, top_p=0.9, timeout=240)

    keyed = llm_manager.LLMManager(config=given, workspace_id=WS).config

    assert keyed == dataclasses.replace(given, api_key="stored-key")       # only the key changed
    client = OpenAICompatibleProvider(keyed)
    client.client = NS(chat=NS(completions=_Completions()))
    asyncio.run(client.generate_response(QUESTION))
    (sent,) = client.client.chat.completions.sent
    assert sent["extra_body"]["reasoning"] == {"effort": "high"} and sent["max_tokens"] == ENLARGED


# ── 10. no reasoning_blocks on a client that passes messages on raw ─────────

EARLIER = {"role": "assistant", "content": "Checking Paris.", "reasoning_blocks": DETAILS}


def test_grok_sends_no_reasoning_blocks():
    from core.llm.clients.grok_client import GrokProvider

    provider = GrokProvider(_config(LLMProvider.GROK, "grok-4"))
    provider.client = NS(chat=NS(completions=_Completions()))

    asyncio.run(provider.generate_response([*QUESTION, EARLIER]))
    provider.generate_response_sync([*QUESTION, EARLIER])

    for sent in provider.client.chat.completions.sent:
        assert sent["messages"][1] == {"role": "assistant", "content": "Checking Paris."}


def test_huggingface_sends_no_reasoning_blocks(monkeypatch):
    from core.llm.clients import huggingface_client
    from core.llm.clients.huggingface_client import HuggingFaceProvider

    sent = []

    def post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        return NS(raise_for_status=lambda: None,
                  json=lambda: {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(huggingface_client.requests, "post", post)
    provider = HuggingFaceProvider(_config(LLMProvider.HUGGINGFACE, "org/model"))

    provider.generate_response_sync([*QUESTION, EARLIER])

    assert sent[0]["messages"][1] == {"role": "assistant", "content": "Checking Paris."}
