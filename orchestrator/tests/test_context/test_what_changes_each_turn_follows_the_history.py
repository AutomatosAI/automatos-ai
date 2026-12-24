"""What changes from turn to turn is sent after a chat's history, so the history stays cached.

A provider reads a request from its cache up to the first byte that differs. The action list, the
memories and the document counts change with each message; sent in the system prompt, ahead of the
history, they made the provider read the whole history again on every turn.

They now go word for word into a system message just before the person's last message. A server of
your own, a build that names no model, a first message and the Auto CTO keep one system message, and
so does a route that would fold the later one back into the system prompt.
"""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.providers import NO_KEY_PLACEHOLDER
from consumers.chatbot.integration import apply_orchestration_to_messages
from modules.context.modes import ContextMode
from modules.context.sections.base import BaseSection
from modules.context.sections.tools import ToolsSection
from modules.context.service import ContextService
from services.agent_org_chart import GLOBAL_CTO_SLUG
from tests.helpers_anthropic_stream import TOOLS, provider_on, reply_message, text_of

MODEL = "openai/gpt-4o"
IDENTITY = "You are the bakery's assistant."
MEMORY = "## What you remember\n- the shop closes at five"
FIRST = [{"role": "user", "content": "When do we close?"}]
LATER = [*FIRST, {"role": "assistant", "content": "At five."}, {"role": "user", "content": "And on Sunday?"}]


class _Says(BaseSection):
    """A section that says ``content``."""

    def __init__(self, name: str, priority: int, content: str) -> None:
        self.name, self.priority, self.max_tokens, self._content = name, priority, None, content

    async def render(self, ctx) -> str:
        return self._content


def _manager(provider=LLMProvider.OPENROUTER, model=MODEL):
    return LLMManager(config=LLMConfig(provider=provider, model=model, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=1_000, output_ceiling=1_000))


def _no_manager():
    return None


def _own_server():
    return _manager(LLMProvider.OWN_SERVER)


@pytest.fixture
def build(monkeypatch):
    """A chat turn's context, whose action list is ``actions``."""
    monkeypatch.setattr("modules.context.service.get_context_window", lambda *_a, **_k: 128_000)
    monkeypatch.setattr(ToolsSection, "load_tools", AsyncMock(return_value=([], "auto")))

    def _build(actions, messages, manager=_manager, slug="baker"):
        sections = [_Says("identity", 1, IDENTITY), _Says("platform_actions", 2, actions), _Says("memory", 3, MEMORY)]
        monkeypatch.setattr(ContextService, "_instantiate_sections", staticmethod(lambda _config: sections))
        agent = SimpleNamespace(id=7, slug=slug, name="Baker", skills=[], llm_config={})
        return asyncio.run(ContextService(None).build_context(
            mode=ContextMode.CHATBOT, agent=agent, workspace_id="ws-1", messages=messages,
            model_id=MODEL, llm_manager=manager()))

    return _build


def _roles(result):
    return [message["role"] for message in result.messages]


def test_the_system_prompt_and_the_history_are_the_same_when_the_action_list_changes(build):
    one, other = build("## Actions\n- list the orders", LATER), build("## Actions\n- write a report", LATER)

    assert one.system_prompt == other.system_prompt
    assert one.messages[:2] == other.messages[:2]
    assert one.messages != other.messages


def test_the_changing_blocks_are_sent_word_for_word_before_the_last_message(build):
    actions = "## Actions\n- list the orders"
    result = build(actions, LATER)

    assert _roles(result) == ["user", "assistant", "system", "user"]
    assert result.messages[2]["content"] == f"{actions}\n\n{MEMORY}"
    assert result.messages[3]["content"] == "And on Sunday?"
    assert result.system_prompt.startswith(IDENTITY)
    assert MEMORY not in result.system_prompt and actions not in result.system_prompt


def test_nothing_is_lost_and_what_follows_every_block_stays_in_the_system_prompt(build):
    """The one-message shape is the system prompt with the moved text put back in its place."""
    actions = "## Actions\n- list the orders"
    moved, whole = build(actions, LATER), build(actions, LATER, manager=_no_manager)

    after_every_block = moved.system_prompt.removeprefix(IDENTITY)
    assert whole.system_prompt == f"{IDENTITY}\n\n{moved.messages[2]['content']}{after_every_block}"
    assert after_every_block.strip()
    assert moved.token_estimate == whole.token_estimate


@pytest.mark.parametrize("kept", [
    {"manager": _own_server}, {"manager": _no_manager}, {"slug": GLOBAL_CTO_SLUG}, {"messages": FIRST},
], ids=["your own server", "no model named", "the Auto CTO", "a first message"])
def test_these_turns_keep_one_system_message(build, kept):
    actions = "## Actions\n- list the orders"
    result = build(actions, **{"messages": LATER, **kept})

    assert "system" not in _roles(result)
    assert result.system_prompt.startswith(f"{IDENTITY}\n\n{actions}\n\n{MEMORY}")


@pytest.mark.parametrize("provider, model", [
    (LLMProvider.GOOGLE, "gemini-2.5-flash"),
    (LLMProvider.OPENROUTER, "google/gemini-2.5-flash"),
    (LLMProvider.OPENROUTER, "anthropic/claude-sonnet-4.5"),
    (LLMProvider.OPENROUTER, "openrouter/auto"),
])
def test_a_route_with_one_place_for_system_text_keeps_one_system_message(build, provider, model):
    """Folded back, the blocks would be sent after the platform's AI rule, which closes the prompt."""
    actions = "## Actions\n- list the orders"
    result = build(actions, LATER, manager=lambda: _manager(provider, model))

    assert "system" not in _roles(result)
    assert result.system_prompt == build(actions, LATER, manager=_no_manager).system_prompt


def test_claude_called_directly_takes_the_blocks_after_the_history(build):
    result = build("## Actions\n- list the orders", LATER,
                   manager=lambda: _manager(LLMProvider.ANTHROPIC, "claude-sonnet-4-5"))
    assert _roles(result) == ["user", "assistant", "system", "user"]


def _claudes_request(result):
    """What the Anthropic client sends for the turn's own message list."""
    provider = provider_on(whole=reply_message(text_of("ok")))
    asyncio.run(provider.generate_response(apply_orchestration_to_messages(result), TOOLS))
    return provider.client.messages.create.call_args.kwargs


def _said(turn):
    """A turn's text, whether it is a string or, with a cache marker, a block."""
    content = turn["content"]
    return turn["role"], content if isinstance(content, str) else content[0]["text"]


def _marked_turns(request):
    return [at for at, turn in enumerate(request["messages"])
            if isinstance(turn["content"], list) and "cache_control" in turn["content"][-1]]


def test_claude_finds_the_last_turns_history_in_its_cache(build):
    """The marker before the changing blocks ends a prefix the next turn sends again unchanged."""
    def claude():
        return _manager(LLMProvider.ANTHROPIC, "claude-sonnet-4-5")

    after = [*LATER, {"role": "assistant", "content": "Closed."}, {"role": "user", "content": "And on Monday?"}]
    one = _claudes_request(build("## Actions\n- list the orders", LATER, manager=claude))
    following = _claudes_request(build("## Actions\n- write a report", after, manager=claude))

    assert _marked_turns(one) == [1, 3] and _marked_turns(following) == [3, 5]
    assert one["system"] == following["system"]
    assert [_said(turn) for turn in one["messages"][:2]] == [_said(turn) for turn in following["messages"][:2]]
    assert _said(one["messages"][2]) != _said(following["messages"][4])


def test_the_callers_messages_are_left_as_they_were(build):
    given = copy.deepcopy(LATER)
    build("## Actions\n- list the orders", given)
    assert given == LATER
