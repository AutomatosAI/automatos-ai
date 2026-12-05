"""PRD-294 §4.5 (US-204, rows 1-13): a section of Auto's prompt is tested inside the prompt it belongs to.

* Each section, rendered with a draft: the draft is in Auto's system prompt (plan mode: in its own second system
  message), the live text of that section is nowhere, and every other section is there as it is live.
* The case's message is the person's turn, last; the chat's tools go with the call, asked for with no query (no
  ranking by a model); plan mode sends none. The full path's build searches no memory.
* A preset is sent with no soul and its own personality, even when Auto has a soul; another section keeps it.
* The brand kit's rules end the system prompt, as on the owner's every turn.
* One byte: with the live text given, the identity section, the short-reply prompt and plan mode's message are
  exactly what they are with nothing given; a short-reply render is exactly the chat's own ATOM path.

PURE: the store, the session and the workspace's reads are replaced (``tests/helpers_prd294_renderers.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import atom_prompt
from consumers.chatbot import service as service_module
from consumers.chatbot.plan_mode import with_plan_mode
from core.services.prompt_contracts.case_input import AUTO_SECTION_SLUGS
from core.services.prompt_registry import given_prompt_text
from core.services.prompt_renderers import render_case
from core.services.prompt_renderers.auto_chat import PERSONALITY_MODES
from modules.agents.factory.agent_factory import AgentFactory
from modules.context.modes import ContextMode
from tests.helpers_prd294_renderers import (  # noqa: F401 - fixtures used by name
    FACTS,
    TODAY,
    TOOL,
    WORKSPACE,
    auto_row,
    chatbot_context,
    content,
    draft_text,
    live_text,
    offline,
    store,
)

MESSAGE = "Can you check the flour stock before Friday?"
FULL_PATH = sorted(AUTO_SECTION_SLUGS - {"auto-short-reply", "auto-plan-mode"})
SOUL = "SOUL: steady, warm and brief."


def _render(slug: str, text: str):
    return asyncio.run(render_case(slug, text, {"message": MESSAGE}, workspace_id=WORKSPACE))


@pytest.mark.parametrize("slug", sorted(AUTO_SECTION_SLUGS))
def test_the_draft_is_sent_in_autos_prompt_and_the_live_section_is_not(slug, offline):  # noqa: F811
    rendered = _render(slug, draft_text(slug))

    messages = rendered.messages
    holder = messages[1] if slug == "auto-plan-mode" else messages[0]
    assert holder["role"] == "system" and f"DRAFT[{slug}]" in holder["content"]
    assert f"LIVE[{slug}]" not in content(messages)
    assert messages[-1] == {"role": "user", "content": MESSAGE}
    assert all(session.ended == ["rollback", "close"] for session in offline.sessions)


@pytest.mark.parametrize("slug", FULL_PATH)
def test_every_other_section_is_sent_as_it_is_live(slug, offline):  # noqa: F811
    system = _render(slug, draft_text(slug)).messages[0]["content"]

    others = {"auto-base", "auto-tools", "auto-platform-skill", "auto-memory-rules", "auto-what-i-avoid",
              "auto-owner-rules", "auto-how-i-respond", "auto-execution-policy"} - {slug}
    assert all(f"LIVE[{other}]" in system for other in others), "Auto's prompt is built around the section"


@pytest.mark.parametrize("slug", sorted(AUTO_SECTION_SLUGS))
def test_the_chats_tools_go_with_the_call_asked_for_with_no_query(slug, offline):  # noqa: F811
    rendered = _render(slug, draft_text(slug))

    assert offline.tools_asked == [{"agent_id": offline.row.id, "query": None}]
    assert rendered.tools == (() if slug == "auto-plan-mode" else (TOOL,))


@pytest.mark.parametrize("slug", FULL_PATH + ["auto-plan-mode"])
def test_the_full_path_searches_no_memory_and_is_built_for_auto(slug, offline):  # noqa: F811
    _render(slug, draft_text(slug))

    [call] = offline.context_calls
    assert call["mode"] == ContextMode.CHATBOT and call["skip_memory"] is True
    assert call["agent_id"] == offline.row.id and call["workspace_id"] == str(WORKSPACE)
    assert call["messages"] == [{"role": "user", "content": MESSAGE}]
    assert "query" not in call


@pytest.mark.parametrize("slug", sorted(PERSONALITY_MODES))
def test_a_preset_is_sent_with_no_soul_and_its_own_personality(slug, offline):  # noqa: F811
    offline.row = auto_row(soul=SOUL)

    system = _render(slug, draft_text(slug)).messages[0]["content"]

    assert f"DRAFT[{slug}]" in system and SOUL not in system
    [call] = offline.context_calls
    assert call["orchestrator_settings"]["personality_mode"] == PERSONALITY_MODES[slug]


def test_another_section_keeps_autos_soul(offline):  # noqa: F811
    offline.row = auto_row(soul=SOUL)

    system = _render("auto-base", draft_text("auto-base")).messages[0]["content"]

    assert SOUL in system and "LIVE[chatbot-" not in system


def test_a_workspace_without_auto_is_refused(offline):  # noqa: F811
    from core.services.prompt_renderers import RenderError

    offline.row = None

    with pytest.raises(RenderError):
        _render("auto-base", draft_text("auto-base"))


@pytest.mark.parametrize("slug", ["auto-base", "auto-short-reply", "auto-plan-mode"])
def test_the_brand_kits_rules_end_the_system_prompt(slug, offline, monkeypatch):  # noqa: F811
    kit = {"voice": {"tone": ["plain"]}}
    seen: list = []

    def _with_rules(messages, given_kit):
        seen.append(given_kit)
        return [{**messages[0], "content": messages[0]["content"] + "\n\nKIT RULES"}, *messages[1:]]

    offline.kit = kit
    monkeypatch.setattr("consumers.chatbot.brand_turn.system_prompt_with_rules", _with_rules)

    rendered = _render(slug, draft_text(slug))

    assert seen == [kit]
    assert rendered.messages[0]["content"].endswith("\n\nKIT RULES")


# ── one byte: the given live text changes nothing ────────────────────────────

def _identity(slug: str) -> str:
    agent = auto_row()
    settings = {"orchestrator_settings": {"personality_mode": PERSONALITY_MODES.get(slug, "friendly"),
                                          "communication_style": "balanced"}}
    built = asyncio.run(chatbot_context(agent, str(WORKSPACE), {"agent_name": "Auto", **settings}))
    return built.system_prompt


@pytest.mark.parametrize("slug", FULL_PATH)
def test_with_the_live_text_given_the_identity_section_is_unchanged(slug, offline):  # noqa: F811
    as_live = _identity(slug)

    with given_prompt_text(slug, live_text(slug)):
        given = _identity(slug)

    assert given == as_live and f"LIVE[{slug}]" in as_live


def _short_reply() -> str:
    metadata = NS(name="Auto", description="", persona=None)
    return atom_prompt.atom_system_prompt(metadata, identity="", memory_block="", facts=FACTS, today=TODAY)


@pytest.mark.parametrize("slug", ["auto-short-reply", "auto-owner-rules"])
def test_with_the_live_text_given_the_short_reply_prompt_is_unchanged(slug, offline):  # noqa: F811
    as_live = _short_reply()

    with given_prompt_text(slug, live_text(slug)):
        given = _short_reply()

    assert given == as_live and f"LIVE[{slug}]" in as_live


def test_with_the_live_text_given_plan_modes_message_is_unchanged(offline):  # noqa: F811
    turn = [{"role": "system", "content": "Auto."}, {"role": "user", "content": MESSAGE}]
    as_live = asyncio.run(with_plan_mode(turn))

    with given_prompt_text("auto-plan-mode", live_text("auto-plan-mode")):
        given = asyncio.run(with_plan_mode(turn))

    assert given == as_live and "LIVE[auto-plan-mode]" in as_live[1]["content"]


def test_a_short_reply_render_with_the_live_text_is_the_chats_own_atom_path(offline):  # noqa: F811
    row = offline.row
    chat = service_module.StreamingChatService(object(), workspace_id=WORKSPACE)
    runtime = NS(agent_id=row.id, metadata=AgentFactory._activation_metadata(row), llm_manager=None)
    smart_chat = NS(get_user_name=lambda: None, orchestrator=None)
    sent, tools, _ = asyncio.run(chat._prepare_atom_path(
        [{"role": "user", "content": MESSAGE}], runtime, smart_chat, atom_tools=[TOOL]))

    rendered = _render("auto-short-reply", live_text("auto-short-reply"))

    assert list(rendered.messages) == sent
    assert rendered.tools == tuple(tools)
