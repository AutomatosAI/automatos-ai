"""PRD-285 US-104 (§5.5, E): what a turn on a 32,767-token model needs, measured from the platform's own prompts.

``test_prd285_w1_prompt_fit.py`` pins the budget with stand-in sections. This file builds a standard
agent's real prompt, chat and task mode, with the platform's real tool surface, on a model whose
window is 32,767 tokens and whose answer is 4,096 (the row's ``max_output_tokens`` caps the 8,000
the call asks), and measures three numbers in each mode:

- the guaranteed sections: priority 1 and 2, which the budget never drops. A capped section counts
  at its cap (the most the prompt can hold of it), an uncapped one at what it rendered;
- the whole system prompt the builder returned;
- the tool definitions sent with it (``count_tool_tokens``).

The six numbers reach the CI log on a passing run as a warning in pytest's warnings summary. The
tests assert what the PRD rests on: the guaranteed sections and the tools fit the default of
``OWN_MODEL_MIN_INPUT_TOKENS`` (``config.OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT``), and the prompt, the
tools, the answer and the margin fit the window.

Measured on 1 Dec 2026 (CI): chat 4,783 guaranteed + 15,193 tools = 19,976, whole prompt 3,066; task
1,660 + 15,201 = 16,861, whole prompt 4,298. The first default, 16,000, was too low; it is now 24,000.

What this cannot measure: the tool surface is the unnarrowed one (no query, no embeddings), the
most a turn can send, not what a real chat turn sends after narrowing; the sections that read the
database or the Knowledge Graph (the owner's standing rules, the workspace's helpers, onboarding)
count at their caps, not at a real workspace's content; Composio's action list, a playbook's own
tools and the spoken style, added after the build, are not in it; the conversation is empty.
"""
from __future__ import annotations

import asyncio
import time
import warnings
from types import SimpleNamespace

import pytest

from config import OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT, config
from core.context_guard import count_tokens, count_tool_tokens
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER
from modules.context.modes import MODE_CONFIGS, ContextMode
from modules.context.sections import SECTION_REGISTRY
from modules.context.sections.graph_context import GraphSection
from modules.context.sections.memory import StandingRulesSection
from modules.context.service import ContextService

MODEL = "qwen3-32b"
WINDOW = 32_767
ASKED = 8_000
OUTPUT = 4_096
SHARE = 0.05
MARGIN = int(WINDOW * SHARE)
SMALLEST_TURN = OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT
GUARANTEED = 2  # priorities 1 and 2: never dropped by the budget
MODES = (ContextMode.CHATBOT, ContextMode.TASK_EXECUTION)
WORKSPACE = "prd285-measured-turn"  # not a workspace id: no workspace row is read


async def _nothing(_self, _ctx) -> str:
    return ""


@pytest.fixture(scope="module")
def platform_tools() -> list:
    """The platform's tool surface for a workspace admin, unnarrowed: the most a turn can send."""
    from modules.tools.tool_router import _get_tools_for_agent_core

    tools = _get_tools_for_agent_core(
        agent_id=None, session_used=None, workspace_id=None, is_admin=True, is_super_admin=False, query=None,
        narrowing=(None, "measured unnarrowed", False), trace_id="prd285-e", start_time=time.time())
    names = {tool.get("function", {}).get("name") for tool in tools}
    assert tools and "platform_execute" in names, sorted(n for n in names if n)
    return tools


@pytest.fixture
def small_model(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", SHARE)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", SMALLEST_TURN)
    monkeypatch.setattr("modules.context.service.get_context_window", lambda *_a, **_k: WINDOW)
    # Database and Knowledge Graph reads: these count at their caps below.
    monkeypatch.setattr(StandingRulesSection, "render", _nothing)
    monkeypatch.setattr(GraphSection, "render", _nothing)


def _manager() -> LLMManager:
    return LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=ASKED, output_ceiling=OUTPUT))


def _build(mode: ContextMode, tools: list):
    agent = SimpleNamespace(id=None, name="Researcher", agent_type="custom", skills=[], persona=None,
                            description="Researches a question and writes up what it found.",
                            use_custom_persona=False, custom_persona_prompt=None)
    return asyncio.run(ContextService(None).build_context(
        mode=mode, agent=agent, workspace_id=WORKSPACE, task_description="Summarise this week's sales calls",
        model_id=MODEL if mode == ContextMode.CHATBOT else None, llm_manager=_manager(),
        prebuilt_tools=tools, skip_memory=True))


def _caps(mode: ContextMode) -> dict:
    return {name: SECTION_REGISTRY[name]().max_tokens for name in MODE_CONFIGS[mode].sections if name in SECTION_REGISTRY}


def _guaranteed_tokens(mode: ContextMode, result) -> int:
    """Priority 1 and 2 sections: a capped one at its cap, an uncapped one at what it rendered."""
    caps = _caps(mode)
    kept = [s for s in result.sections if s["priority"] <= GUARANTEED]
    assert any(s["name"] == "identity" for s in kept), [s["name"] for s in result.sections]
    return sum(caps.get(s["name"]) or s["token_estimate"] for s in kept)


def _measure(mode: ContextMode, tools: list) -> dict:
    result = _build(mode, tools)
    assert result.tools, f"{mode.value}: the build sent no tools"
    return {"sections": _guaranteed_tokens(mode, result), "prompt": count_tokens(result.system_prompt),
            "tools": count_tool_tokens(result.tools)}


@pytest.fixture
def measured(small_model, platform_tools) -> dict:
    numbers = {mode: _measure(mode, platform_tools) for mode in MODES}
    warnings.warn("PRD-285 E, a turn on a 32,767-token model (answer 4,096, margin 1,638): " + "; ".join(
        f"{mode.value}: guaranteed sections {n['sections']}, whole prompt {n['prompt']}, tools {n['tools']}"
        for mode, n in numbers.items()), UserWarning, stacklevel=1)
    return numbers


@pytest.mark.parametrize("mode", MODES)
def test_the_guaranteed_sections_and_the_tools_fit_the_smallest_turn(measured, mode):
    n = measured[mode]
    assert n["sections"] + n["tools"] <= SMALLEST_TURN, (
        f"{mode.value}: guaranteed sections {n['sections']} + tools {n['tools']} "
        f"= {n['sections'] + n['tools']} > OWN_MODEL_MIN_INPUT_TOKENS {SMALLEST_TURN}")


@pytest.mark.parametrize("mode", MODES)
def test_the_prompt_tools_answer_and_margin_fit_the_window(measured, mode):
    n = measured[mode]
    total = n["prompt"] + n["tools"] + OUTPUT + MARGIN
    assert total <= WINDOW, (
        f"{mode.value}: prompt {n['prompt']} + tools {n['tools']} + output {OUTPUT} + margin {MARGIN} "
        f"= {total} > {WINDOW}")
