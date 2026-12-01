"""PRD-285 US-104 (§5.5 rule 3, B16): on a small window the prompt leaves room for its tools, answer and margin.

``ContextService._get_budget`` scaled the 128K reservations down on a small window: the answer to
1,024 tokens on a 32K model, the tool definitions not at all. Sections filled the rest, so the prompt,
its tools and the answer the call really asks for passed the window. Now, under 128K, the call's own
output budget (the manager passed as ``llm_manager``), ``CONTEXT_FIT_MARGIN`` of the window, the tool
definitions (``count_tool_tokens``) and the prompt's own joins and AI rule are set aside before the
sections get their share, and ``TokenBudgetManager.allocate`` drops the lower-priority sections.

Pinned here, with a 32,767-token model, an answer of 4,096 and about 12,000 tokens of tools:
sections + tools + output + margin <= 32,767 in chat and in task mode. At 128K and 200K the budget is
today's, and so is another provider's at 32,767 and 8,192 (the size rules are your own server's). The
conversation reserves at most half of what the answer, margin and set-asides leave. The sections are stand-ins of known size (one priority 1, one priority 2, sixty droppable),
so the numbers do not depend on the platform's own prompts; the measurement of those is
``test_prd285_w1_what_a_turn_needs.py``.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from config import config
from core.context_guard import count_tokens, count_tool_tokens, truncate_to_token_budget
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_size import route_of
from core.llm.providers import NO_KEY_PLACEHOLDER
from modules.context.budget import DEFAULT_BUDGETS, TokenBudget
from modules.context.modes import MODE_CONFIGS, ContextMode
from modules.context.sections.base import BaseSection
from modules.context.sections.tools import ToolsSection
from modules.context.service import ContextService
from modules.context.window_fit import prompt_allowance, small_window_budget

MODEL = "qwen3-32b"
SMALL = 32_767
OUTPUT = 4_096
MARGIN = int(SMALL * 0.05)
SECTION_TOKENS = 500
DROPPABLE = 60
TOOL_TOKENS = 12_000


class _Filler(BaseSection):
    """A section of a known size."""

    def __init__(self, name: str, priority: int, tokens: int) -> None:
        self.name, self.priority, self.max_tokens = name, priority, None
        self._content = f"## {name}\n" + truncate_to_token_budget("filler words " * (tokens * 2), tokens, suffix="")

    async def render(self, ctx) -> str:
        return self._content


def _sections():
    return [_Filler("identity_stand_in", 1, SECTION_TOKENS), _Filler("rules_stand_in", 2, SECTION_TOKENS),
            *(_Filler(f"droppable_{i}", 5, SECTION_TOKENS) for i in range(DROPPABLE))]


def _tools(target: int) -> list:
    def tool(i: int) -> dict:
        return {"type": "function", "function": {"name": f"tool_{i}", "description": "does a thing " * 60,
                                                   "parameters": {"type": "object", "properties": {}}}}
    each = count_tool_tokens([tool(0)])
    tools = [tool(i) for i in range(max(1, target // each))]
    assert target * 0.9 <= count_tool_tokens(tools) <= target * 1.1, count_tool_tokens(tools)
    return tools


@pytest.fixture
def surface(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    monkeypatch.setattr(ContextService, "_instantiate_sections", staticmethod(lambda _config: _sections()))
    tools = _tools(TOOL_TOKENS)
    monkeypatch.setattr(ToolsSection, "load_tools", AsyncMock(return_value=(tools, "auto")))
    return tools


def _window(monkeypatch, window: int) -> None:
    monkeypatch.setattr("modules.context.service.get_context_window", lambda *_a, **_k: window)


def _manager() -> LLMManager:
    return LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=8_000, output_ceiling=OUTPUT))


def _build(mode: ContextMode, manager: LLMManager):
    model = MODEL if mode == ContextMode.CHATBOT else None  # task mode names no model (the agent row has none)
    agent = SimpleNamespace(id=7, name="Researcher", agent_type="custom", description="", skills=[],
                            persona=None, use_custom_persona=False, custom_persona_prompt=None)
    return asyncio.run(ContextService(None).build_context(
        mode=mode, agent=agent, workspace_id="ws-fit", task_description="Summarise the week", model_id=model,
        llm_manager=manager))


@pytest.mark.parametrize("mode", [ContextMode.CHATBOT, ContextMode.TASK_EXECUTION])
def test_a_32767_models_sections_tools_output_and_margin_fit_its_window(surface, monkeypatch, mode):
    _window(monkeypatch, SMALL)
    result = _build(mode, _manager())

    prompt, tools = count_tokens(result.system_prompt), count_tool_tokens(result.tools)
    assert prompt + tools + OUTPUT + MARGIN <= SMALL, (
        f"{mode.value}: prompt {prompt} + tools {tools} + output {OUTPUT} + margin {MARGIN} "
        f"= {prompt + tools + OUTPUT + MARGIN} > {SMALL}")
    assert {"identity_stand_in", "rules_stand_in"} <= set(result.sections_included)  # never dropped
    assert any(name.startswith("droppable_") for name in result.sections_trimmed)


@pytest.mark.parametrize("mode", [ContextMode.CHATBOT, ContextMode.TASK_EXECUTION])
def test_a_small_window_reserves_the_calls_own_answer_not_a_scaled_one(surface, monkeypatch, mode):
    _window(monkeypatch, SMALL)
    budget = ContextService._get_budget(mode, MODE_CONFIGS[mode], MODEL, None, route=route_of(_manager()))
    assert budget.total == SMALL
    assert budget.reserved_for_response == OUTPUT     # was max(512, 4,096 x 32,767 / 128,000) = 1,048
    assert budget.reserved_for_fit >= MARGIN


@pytest.mark.parametrize("mode", [ContextMode.CHATBOT, ContextMode.TASK_EXECUTION])
@pytest.mark.parametrize("window", [128_000, 200_000])
def test_a_large_window_is_budgeted_as_today(surface, monkeypatch, mode, window):
    _window(monkeypatch, window)
    base = DEFAULT_BUDGETS[mode]
    # Task mode names no model and has always been sized at the 128K default; chat at its model's window.
    today_total = window if mode == ContextMode.CHATBOT else base.total
    today = TokenBudget(total=today_total, reserved_for_response=base.reserved_for_response,
                        reserved_for_messages=base.reserved_for_messages)
    model = MODEL if mode == ContextMode.CHATBOT else None

    assert ContextService._get_budget(mode, MODE_CONFIGS[mode], model, None, route=route_of(_manager())) == today
    result = _build(mode, _manager())
    assert (result.budget_total, result.token_budget) == (today.total, today.available_for_sections)


# ── another provider's small window: today's scaled budget (the size rules are your own server's) ──


def _another_providers_manager() -> LLMManager:
    return LLMManager(config=LLMConfig(provider=LLMProvider.OPENROUTER, model=MODEL, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=8_000, output_ceiling=OUTPUT))


@pytest.mark.parametrize("mode", [ContextMode.CHATBOT, ContextMode.TASK_EXECUTION])
@pytest.mark.parametrize("window", [32_767, 8_192])
def test_another_providers_small_window_is_budgeted_as_today(surface, monkeypatch, mode, window):
    _window(monkeypatch, window)
    base, scale = DEFAULT_BUDGETS[mode], window / DEFAULT_BUDGETS[mode].total
    today = TokenBudget(total=window, reserved_for_response=max(512, int(base.reserved_for_response * scale)),
                        reserved_for_messages=int(base.reserved_for_messages * scale))
    manager = _another_providers_manager()
    model = MODEL if mode == ContextMode.CHATBOT else None

    assert ContextService._get_budget(mode, MODE_CONFIGS[mode], model, None, route=route_of(manager)) == today
    result = _build(mode, manager)
    assert (result.budget_total, result.token_budget) == (today.total, today.available_for_sections)


# ── the conversation leaves the optional sections their share ──────────────


def test_the_conversation_keeps_at_most_half_of_what_a_small_window_leaves(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    base = DEFAULT_BUDGETS[ContextMode.CHATBOT]
    set_aside = TOOL_TOKENS + prompt_allowance(DROPPABLE + 2)
    left = SMALL - OUTPUT - MARGIN - set_aside
    scaled_conversation = int(base.reserved_for_messages * SMALL / base.total)
    assert scaled_conversation > left // 2  # today's share alone would leave the sections almost nothing

    budget = small_window_budget(base, SMALL, OUTPUT, set_aside)

    assert budget.reserved_for_fit == MARGIN + set_aside
    assert budget.reserved_for_messages == left // 2
    assert budget.available_for_sections >= left - left // 2
