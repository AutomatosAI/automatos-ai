"""PRD-294 Wave 1 (US-109, rows 11 and 16): the identity section sends the stored prompts' live text.

* "agent-identity" (an agent outside chat: Tasks, heartbeats, Playbook steps): a saved live version
  is the text the section builds, with the agent's name, role, workspace, description and persona
  filled in, and a JSON example's braces sent as written.
* "auto-execution-policy" (chat): a saved live version is the last block of the chat identity.
* With no live version, or with the store down, each is the text the code sent before: the filled
  default.
* The store is read in a worker thread, never on the event loop.
* The AI-identity rule is still the last block of the assembled prompt, after either saved text.

PURE: the store read is replaced (the seam of test_prd294_w1_prompt_registry.py); no database.
"""
from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.exc import OperationalError

from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import fill_prompt, get_contract
from core.services.prompt_registry import PromptRegistry
from modules.context.ai_identity_rule import AI_IDENTITY_RULE_HEADING, ai_identity_rule
from modules.context.modes import ContextMode
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from tests.helpers_prd294_store import replace_store_read
from tests.test_prd264_euai11a_agents_say_they_are_ai import (  # its helpers; none of its tests
    CUSTOM_PERSONA_AGENT,
    HUMAN_CUSTOM_PROMPT,
    WORKSPACE,
    WORKSPACE_ID,
    _build,
    _db,
)

SAVED_IDENTITY = ('Agent {agent_name}, role {agent_type}, for {workspace_name}.{description_block}'
                  '{persona_block}\nReport as {"done": true}.')
SAVED_POLICY = '\n## How to act\nRead before you write; send {"step": 1} first.'
JIM = SimpleNamespace(name="Jim", agent_type="writer", description="Writes posts",
                      use_custom_persona=True, custom_persona_prompt="Be brief.", persona=None)


@pytest.fixture
def store(monkeypatch):
    """The store: a slug in the returned dict has that text live as version 7; any other has none.
    Each read of this section's two slugs records the thread it ran on."""
    texts, threads = {}, []

    def _load(slug):
        if slug in ("agent-identity", "auto-execution-policy"):
            threads.append(threading.get_ident())
        return (texts[slug], 7) if slug in texts else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    replace_store_read(monkeypatch, _load)
    return SimpleNamespace(texts=texts, threads=threads)


@pytest.fixture
def store_down(monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    replace_store_read(monkeypatch, _down)


def _identity(agent=JIM, **kwargs) -> str:
    ctx = SectionContext(agent=agent, workspace_id="ws-1", workspace_name="Café", kwargs=kwargs)
    return asyncio.run(IdentitySection().render(ctx))


def _chat_identity() -> str:
    return _identity(personality=True, orchestrator_settings={"tone": "warm"})


def _jim_default() -> str:
    """The text the section sent for Jim before it read the store: the filled default."""
    return fill_prompt(
        "agent-identity", get_contract("agent-identity").default, agent_name="Jim", agent_type="writer",
        workspace_name="Café", description_block="\n\nWrites posts",
        persona_block="\n\n## Persona & Communication Style\nBe brief.",
    )


@contextmanager
def _quiet_sections():
    """The sections that reach memory, the action registry and tool loading answer canned text."""
    from modules.context.sections.memory import MemorySection
    from modules.context.sections.platform_actions import PlatformActionsSection
    from modules.context.sections.tools import ToolsSection

    async def _memory(self, ctx):
        return "## What You Know About This User\n- prefers short answers"

    with patch.object(PlatformActionsSection, "_build", return_value="## Available Platform Actions\n- none"), \
            patch.object(MemorySection, "render", _memory), \
            patch.object(ToolsSection, "load_tools", AsyncMock(return_value=([], "auto"))):
        yield


# ── row 16: agent-identity ─────────────────────────────────────────────────

def test_a_saved_agent_identity_is_the_text_the_section_builds(store):
    store.texts["agent-identity"] = SAVED_IDENTITY

    assert _identity() == ('Agent Jim, role writer, for Café.\n\nWrites posts\n\n## Persona & Communication Style\n'
                           'Be brief.\nReport as {"done": true}.')


def test_with_no_live_agent_identity_the_section_builds_the_filled_default(store):
    built = _identity()

    assert built == _jim_default()
    assert built.startswith("You are Jim, an AI agent on the Automatos platform.\nYour role: writer\n")


def test_with_the_store_down_the_section_builds_the_filled_default(store_down):
    assert _identity() == _jim_default()


# ── row 11: auto-execution-policy ──────────────────────────────────────────

def test_a_saved_execution_policy_ends_the_chat_identity(store):
    store.texts["auto-execution-policy"] = SAVED_POLICY

    built = _chat_identity()

    assert built.endswith(SAVED_POLICY)
    assert get_contract("auto-execution-policy").default not in built


def test_with_the_store_down_the_chat_identity_ends_with_the_default_policy(store_down):
    assert _chat_identity().endswith(get_contract("auto-execution-policy").default)


def test_the_store_is_read_in_a_worker_thread(store):
    _identity()
    _chat_identity()

    assert len(store.threads) == 2 and threading.get_ident() not in store.threads


# ── the AI-identity rule still follows both ───────────────────────────────

def _assert_the_rule_follows(prompt: str, text: str) -> None:
    assert text in prompt
    assert prompt.endswith(ai_identity_rule(WORKSPACE)), prompt[-400:]
    assert prompt.count(AI_IDENTITY_RULE_HEADING) == 1
    assert prompt.index(text) < prompt.index(AI_IDENTITY_RULE_HEADING)


def test_the_ai_identity_rule_follows_a_saved_execution_policy(store):
    store.texts["auto-execution-policy"] = SAVED_POLICY

    with _quiet_sections():
        result = _build(_db(workspace=WORKSPACE), CUSTOM_PERSONA_AGENT)

    _assert_the_rule_follows(result.system_prompt, SAVED_POLICY)


def test_the_ai_identity_rule_follows_a_saved_agent_identity(store):
    store.texts["agent-identity"] = SAVED_IDENTITY

    with _quiet_sections():
        result = _build(_db(workspace=WORKSPACE), CUSTOM_PERSONA_AGENT, mode=ContextMode.TASK_EXECUTION,
                        task_description="Answer the visitor")

    sent = (f"Agent Front Desk, role assistant, for {WORKSPACE_ID}.\n\n## Persona & Communication Style\n"
            f'{HUMAN_CUSTOM_PROMPT}\nReport as {{"done": true}}.')
    _assert_the_rule_follows(result.system_prompt, sent)
