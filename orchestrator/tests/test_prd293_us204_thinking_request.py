"""PRD-293 US-204: Auto's thinking level reaches the model, in the shape each route asks for.

* ``effort_for``: off or unset sends nothing; ``minimal`` is read as ``low``; a model the catalogue
  does not mark ``supports_reasoning`` gets nothing at any level; the catalogue is asked only for a
  level that is on, once per route while its answer is cached, and a failed read is kept for
  ``FAILED_READ_SECONDS``, then asked again.
* The request: OpenRouter carries ``reasoning.effort`` in its body, OpenAI, Azure and your own model
  server carry ``reasoning_effort``; OpenAI and Azure then send a reasoning model's request (no
  sampling, ``max_completion_tokens``). Google, Grok, HuggingFace, DeepSeek and NVIDIA get nothing,
  and a config with no level sends the request it sent before.
* A 400 that names the parameter is asked once more without it, with a warning; any other error is
  raised as it was.
* The output budget is enlarged once: by the catalogue's own allowance for a model it already treats
  as thinking, never a second time.
* A failover clone keeps the level, and the rule is asked again for the model it calls.
* Every agent's own level reaches activation, Auto's and any other's, on the orchestrator seat or off
  it (D26 as the owner amended it on 18 Dec 2026); an agent with no level stored gets none.

No database: the catalogue read is replaced, and each provider's SDK client is a stub that keeps what
it was sent.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from config import config
from core.llm import budget_snapshot, output_budget, reasoning_request
from core.llm.budget_snapshot import ModelFacts
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_chat_request import chat_kwargs

MARKED = "thinker-1"
NOT_MARKED = "plain-1"
MESSAGES = [{"role": "user", "content": "Plan the week."}]
WS = uuid.UUID("dacae30f-7840-40c1-8d03-25c3910affd0")


@pytest.fixture(autouse=True)
def catalogue(monkeypatch):
    """The catalogue marks MARKED (on every provider) as reasoning; the reads it answered are kept."""
    reads = []

    def read(slug, model, owner):
        reads.append((slug, model, owner))
        return model == MARKED

    reasoning_request.forget()
    monkeypatch.setattr(reasoning_request, "_read_mark", read)
    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: budget_snapshot.NOT_THINKING)
    yield reads
    reasoning_request.forget()


def _config(provider=LLMProvider.OPENROUTER, model=MARKED, level="high", **extra) -> LLMConfig:
    return LLMConfig(provider=provider, model=model, max_tokens=4000, api_key="k", reasoning_effort=level, **extra)


class _Refused(Exception):
    """A provider's 400, as the OpenAI SDK raises it (``status_code``, ``body``)."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code
        self.body = {"message": message}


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


# ── the level ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("level", "effort"), [
    ("off", None), (None, None), ("", None), ("max", None),
    ("minimal", "low"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("  High ", "high"),
])
def test_each_level_asks_for_its_effort(level, effort):
    assert reasoning_request.effort_for(_config(level=level)) == effort


def test_a_model_the_catalogue_does_not_mark_gets_nothing_at_any_level():
    for level in ("minimal", "low", "medium", "high"):
        assert reasoning_request.effort_for(_config(model=NOT_MARKED, level=level)) is None


def test_the_catalogue_is_asked_only_for_a_level_that_is_on_and_once_while_cached(catalogue):
    reasoning_request.effort_for(_config(level="off"))
    assert catalogue == []
    reasoning_request.effort_for(_config(level="high"))
    reasoning_request.effort_for(_config(level="low"))
    assert catalogue == [("openrouter", MARKED, None)]


def test_a_read_that_failed_answers_no_is_kept_a_few_seconds_then_asked_again(monkeypatch):
    reads, clock = [], [1000.0]
    monkeypatch.setattr(reasoning_request, "_now", lambda: clock[0])
    monkeypatch.setattr(reasoning_request, "_read_mark", lambda *key: reads.append(key))  # None: failed
    assert reasoning_request.effort_for(_config()) is None
    assert reasoning_request.effort_for(_config()) is None
    assert len(reads) == 1                                   # kept: no second read while it is kept
    clock[0] += reasoning_request.FAILED_READ_SECONDS + 1
    assert reasoning_request.effort_for(_config()) is None
    assert len(reads) == 2


BEDROCK_CLAUDE = "anthropic.claude-opus-5-5"


def test_bedrock_is_read_by_its_catalogue_name_and_a_workspaces_address_by_its_owner(catalogue):
    reasoning_request.effort_for(_config(provider=LLMProvider.AWS_BEDROCK, model=BEDROCK_CLAUDE))
    reasoning_request.effort_for(_config(provider=LLMProvider.OWN_SERVER, endpoint_owner=str(WS)))
    assert catalogue == [("bedrock", BEDROCK_CLAUDE, None), ("own_server", MARKED, WS)]


# ── the request ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("provider", "fragment"), [
    (LLMProvider.OPENROUTER, {"extra_body": {"reasoning": {"effort": "high"}}}),
    (LLMProvider.OPENAI, {"reasoning_effort": "high"}),
    (LLMProvider.AZURE, {"reasoning_effort": "high"}),
    (LLMProvider.OWN_SERVER, {"reasoning_effort": "high"}),
])
def test_each_route_gets_its_own_shape(provider, fragment):
    assert reasoning_request.request_fragment(_config(provider=provider)) == fragment


@pytest.mark.parametrize("provider", [
    LLMProvider.GOOGLE, LLMProvider.GROK, LLMProvider.HUGGINGFACE, LLMProvider.DEEPSEEK, LLMProvider.NVIDIA,
    LLMProvider.ANTHROPIC, LLMProvider.AWS_BEDROCK,  # these two build their own request from effort_for
])
def test_the_other_routes_get_nothing_and_never_ask_the_catalogue(provider, catalogue):
    assert reasoning_request.request_fragment(_config(provider=provider)) == {}
    assert catalogue == []


def test_openai_sends_a_reasoning_models_request_with_the_level():
    sent = chat_kwargs(_config(provider=LLMProvider.OPENAI, model=MARKED), MESSAGES,
                       sampling=True, completion_tokens=False)
    assert sent["reasoning_effort"] == "high" and sent["max_completion_tokens"] == 4000
    assert "temperature" not in sent and "max_tokens" not in sent


def test_your_own_model_server_keeps_its_sampling_beside_the_level():
    sent = chat_kwargs(_config(provider=LLMProvider.OWN_SERVER), MESSAGES, sampling=True, completion_tokens=False)
    assert (sent["reasoning_effort"], sent["temperature"], sent["max_tokens"]) == ("high", 0.7, 4000)


def test_a_config_with_no_level_sends_the_request_it_sent_before():
    for provider in (LLMProvider.OPENAI, LLMProvider.OPENROUTER, LLMProvider.OWN_SERVER):
        sent = chat_kwargs(_config(provider=provider, level=None), MESSAGES, sampling=True, completion_tokens=False)
        assert set(sent) == {"model", "messages", "max_tokens", "temperature"}


def test_explicit_off_sends_effort_none_only_on_openrouter_reasoning_models():
    for provider in (LLMProvider.OPENAI, LLMProvider.OWN_SERVER):
        sent = chat_kwargs(_config(provider=provider, level="off"), MESSAGES, sampling=True, completion_tokens=False)
        assert set(sent) == {"model", "messages", "max_tokens", "temperature"}
    unmarked = chat_kwargs(_config(provider=LLMProvider.OPENROUTER, model=NOT_MARKED, level="off"),
                           MESSAGES, sampling=True, completion_tokens=False)
    assert set(unmarked) == {"model", "messages", "max_tokens", "temperature"}
    marked = chat_kwargs(_config(provider=LLMProvider.OPENROUTER, model=MARKED, level="off"),
                         MESSAGES, sampling=True, completion_tokens=False)
    assert marked["extra_body"] == {"reasoning": {"effort": "none"}}
    assert marked["max_tokens"] == 4000 and marked["temperature"] == 0.7


def _openrouter(*answers):
    from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider

    made = OpenAICompatibleProvider(_config())
    made.client = NS(chat=NS(completions=_Completions(*answers)))
    return made


def test_openrouter_carries_the_level_beside_its_cost_report():
    provider = _openrouter()
    asyncio.run(provider.generate_response(MESSAGES))
    (sent,) = provider.client.chat.completions.sent
    assert sent["extra_body"] == {"usage": {"include": True}, "reasoning": {"effort": "high"}}


# ── a refusal ────────────────────────────────────────────────────────────────


def test_a_400_naming_the_parameter_is_asked_once_more_without_it(caplog):
    provider = _openrouter(_Refused("Reasoning is not supported for this model"))
    caplog.set_level(logging.WARNING, logger="core.llm.reasoning_request")

    answer = asyncio.run(provider.generate_response(MESSAGES))

    first, second = provider.client.chat.completions.sent
    assert first["extra_body"]["reasoning"] == {"effort": "high"}
    assert second["extra_body"] == {"usage": {"include": True}}
    assert answer.content == "ok"
    assert "refused the thinking level" in caplog.text


def test_openai_drops_reasoning_effort_once_when_refused():
    from core.llm.clients.openai_client import OpenAIProvider

    provider = OpenAIProvider(_config(provider=LLMProvider.OPENAI))
    provider.client = NS(chat=NS(completions=_Completions(
        _Refused("Unsupported parameter: 'reasoning_effort' is not supported with this model."))))

    asyncio.run(provider.generate_response(MESSAGES))

    first, second = provider.client.chat.completions.sent
    assert first["reasoning_effort"] == "high" and "reasoning_effort" not in second


def test_azure_drops_reasoning_effort_once_when_refused():
    from core.llm.clients.azure_client import AzureProvider

    provider = AzureProvider(_config(provider=LLMProvider.AZURE, base_url="https://res.openai.azure.com"))
    provider.client = NS(chat=NS(completions=_Completions(
        _Refused("Function tools with reasoning_effort are not supported for this deployment."))))

    asyncio.run(provider.generate_response(MESSAGES))

    first, second = provider.client.chat.completions.sent
    assert first["reasoning_effort"] == "high" and "reasoning_effort" not in second


@pytest.mark.parametrize("error", [
    _Refused("context length exceeded"),                        # a 400 that names something else
    _Refused("reasoning is not supported", status_code=500),     # not a 400
])
def test_any_other_error_is_raised_as_it_was_after_one_call(error):
    create = _Completions(error)
    with pytest.raises(_Refused):
        reasoning_request.create_without_refused(create.create, {"reasoning_effort": "high"}, _config(),
                                                 reasoning_request.without_reasoning)
    assert len(create.sent) == 1


def test_a_refusal_of_a_request_that_never_carried_it_is_raised():
    create = _Completions(_Refused("reasoning is not supported"))
    with pytest.raises(_Refused):
        reasoning_request.create_without_refused(create.create, {"model": MARKED}, _config(),
                                                 reasoning_request.without_reasoning)
    assert len(create.sent) == 1


# ── the budget, failover ─────────────────────────────────────────────────────


def test_the_budget_is_enlarged_once_by_the_allowance_capped_by_the_models_maximum():
    leveled = reasoning_request.with_thinking_level(_config(level=None, output_ceiling=12000), "high")
    expected = min(4000 + int(4000 * config.LLM_THINKING_ALLOWANCE_RATIO), 12000)
    assert (leveled.reasoning_effort, leveled.max_tokens) == ("high", expected)
    assert reasoning_request.with_thinking_level(leveled, "high") == leveled   # never a second time


def test_a_model_the_catalogue_treats_as_thinking_gets_its_own_allowance_once(monkeypatch):
    facts = ModelFacts(thinks=True, ceiling=30000)
    monkeypatch.setattr(budget_snapshot, "model_facts", lambda model: facts)
    leveled = reasoning_request.with_thinking_level(_config(level=None), "medium")
    assert leveled.max_tokens == output_budget.with_thinking(4000, MARKED)


@pytest.mark.parametrize(("model", "level"), [(NOT_MARKED, "high"), (MARKED, "off"), (MARKED, None)])
def test_no_level_or_a_model_not_marked_keeps_the_budget(model, level):
    leveled = reasoning_request.with_thinking_level(_config(model=model, level=None), level)
    assert leveled.max_tokens == 4000


def test_a_failover_clone_keeps_the_level_and_asks_again_for_its_model():
    leveled = reasoning_request.with_thinking_level(_config(level=None), "high")
    assert reasoning_request.effort_for(dataclasses.replace(leveled, model=NOT_MARKED)) is None
    assert reasoning_request.effort_for(dataclasses.replace(leveled, model=MARKED)) == "high"


# ── every agent ──────────────────────────────────────────────────────────────


def _agent(*, auto: bool, level="high", name="Auto"):
    slug = f"auto-{WS}" if auto else "planner"
    return NS(name=name, is_system_agent=auto, slug=slug, workspace_id=WS, configuration={"thinking_level": level})


@pytest.fixture
def factory(monkeypatch):
    from modules.agents.factory.agent_factory import AgentFactory

    made = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(made, "_tier_llm_config", lambda *a, **k: {"provider": "openrouter", "model": MARKED,
                                                                      "max_tokens": 4000})
    monkeypatch.setattr(made, "_seat_policy_config", lambda agent, agent_id, built: built)
    return made


def test_a_workspaces_own_auto_carries_its_level(factory):
    built = factory._activation_llm_config(_agent(auto=True), 1, False, None, workspace_id=WS)
    assert built["thinking_level"] == "high"


@pytest.mark.parametrize("seat", [{"use_orchestrator_llm": True}, {"force_llm_tier": "orchestrator_llm"}, {}])
def test_every_other_agent_carries_its_own_level_on_the_seat_or_off_it(factory, seat):
    other = _agent(auto=False, name="Planner", level="low")
    built = factory._activation_llm_config(other, 2, seat.get("use_orchestrator_llm", False),
                                           seat.get("force_llm_tier"), workspace_id=WS)
    assert built["thinking_level"] == "low"


@pytest.mark.parametrize("configuration", [{}, None, {"thinking_level": None}])
def test_an_agent_with_no_level_stored_carries_none(factory, configuration):
    other = NS(name="Planner", is_system_agent=False, slug="planner", workspace_id=WS, configuration=configuration)
    assert factory._activation_llm_config(other, 2, False, None, workspace_id=WS)["thinking_level"] is None


def test_activation_puts_each_agents_level_on_its_managers_config(factory, monkeypatch):
    from core.llm.key_resolver import ResolvedKey

    key = ResolvedKey(api_key="sk-or-test", source="platform", is_byok=False, provider="openrouter")
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return key

    monkeypatch.setattr(factory, "_resolve_api_key", resolve)
    built = factory._activation_llm_config(_agent(auto=True), 1, False, None, workspace_id=WS)
    manager, _, _ = asyncio.run(factory._activation_llm_manager(built, _agent(auto=True), 1, WS))
    assert manager.config.reasoning_effort == "high" and manager.config.max_tokens > 4000

    planner = _agent(auto=False, name="Planner", level="medium")
    other = factory._activation_llm_config(planner, 2, False, None, workspace_id=WS)
    manager, _, _ = asyncio.run(factory._activation_llm_manager(other, planner, 2, WS))
    assert manager.config.reasoning_effort == "medium" and manager.config.max_tokens > 4000

    plain = _agent(auto=False, name="Scribe", level=None)
    unset = factory._activation_llm_config(plain, 3, False, None, workspace_id=WS)
    manager, _, _ = asyncio.run(factory._activation_llm_manager(unset, plain, 3, WS))
    assert manager.config.reasoning_effort is None and manager.config.max_tokens == 4000


def _on_the_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_activation_reads_the_catalogue_off_the_event_loop(factory, monkeypatch):
    from core.llm.key_resolver import ResolvedKey

    where = []

    def read(slug, model, owner):
        where.append(_on_the_loop())
        return True

    monkeypatch.setattr(reasoning_request, "_read_mark", read)
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)

    async def resolve(provider, agent_name="", workspace_id=None, own_keys_only=False):
        return ResolvedKey(api_key="sk-or-test", source="platform", is_byok=False, provider="openrouter")

    monkeypatch.setattr(factory, "_resolve_api_key", resolve)
    built = factory._activation_llm_config(_agent(auto=True), 1, False, None, workspace_id=WS)
    asyncio.run(factory._activation_llm_manager(built, _agent(auto=True), 1, WS))

    assert where and not any(where)              # read, and never on the running loop
