"""PRD-294 Wave 1 (US-107): Auto's chat prompt is built from the stored prompts' live versions.

The nine stored prompts ``consumers/chatbot/personality.py`` builds from (§4.2 rows 1 to 8 and 10):

* a saved live version of each is the text in Auto's built system prompt, its names filled in, and the
  code's default for it is gone; braces in a saved version that are not a declared name are sent as written;
* each is read when the prompt is built: a version made live after one turn is the text of the next;
* with the store unreadable, each is its contract's default, and a warning names the slug;
* with no stored version, the whole built prompt is byte for byte the prompt built from the contracts'
  defaults by the reference builder below (the builder as it was before the store was read), in the
  order of its sections, with tools and without.

PURE: the store read is replaced (``replace_store_read``) and the process registry is a fresh one.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import OperationalError

from consumers.chatbot import personality
from consumers.chatbot.owner_is_you import owner_is_you
from consumers.chatbot.personality import AutomatosPersonality
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import fill_prompt, get_contract
from core.services.prompt_registry import PromptRegistry
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from tests.helpers_prd294_store import replace_store_read

SLUGS = (
    "chatbot-friendly", "chatbot-professional", "chatbot-technical", "auto-base", "auto-tools",
    "auto-platform-skill", "auto-memory-rules", "auto-what-i-avoid", "auto-how-i-respond",
)
MODE_OF = {"chatbot-professional": "professional", "chatbot-technical": "technical"}
JSON_EXAMPLE = '{"reply": "Done.", "items": [{"id": 1}]} and {{ "k": 2 }}'
SAVED = {
    "chatbot-friendly": f"**My personality:** a saved friendly voice {JSON_EXAMPLE}",
    "chatbot-professional": f"**My personality:** a saved professional voice {JSON_EXAMPLE}",
    "chatbot-technical": f"**My personality:** a saved technical voice {JSON_EXAMPLE}",
    "auto-base": (f"Saved base: I am {{assistant_name}}, {{greeting}}\n"
                  f"{{personality_block}}{{comm_suffix}}\n{JSON_EXAMPLE}"),
    "auto-tools": f"\n## Saved tools section\n{JSON_EXAMPLE}\n",
    "auto-platform-skill": f"\n## Saved platform skill\n{JSON_EXAMPLE}\n",
    "auto-memory-rules": f"\n## Saved memory rules\n{JSON_EXAMPLE}\n",
    "auto-what-i-avoid": f"\n## Saved avoid list\n{{owner_rules}}\n{JSON_EXAMPLE}\n",
    "auto-how-i-respond": f"\n## Saved reply style\n{JSON_EXAMPLE}\n",
}

# ── the reference: the builder as it was before the store was read, from the contracts' defaults ──

_SUFFIX_BEFORE = {
    "concise": "\n\n**Communication style:** Keep responses short and direct. Skip preambles.",
    "balanced": "",
    "detailed": "\n\n**Communication style:** Provide thorough explanations with examples and context.",
}
_PRESET_BEFORE = {"friendly": "chatbot-friendly", "professional": "chatbot-professional",
                  "technical": "chatbot-technical"}
_NO_TOOLS_BEFORE = """
## Tools

I'm in conversation mode — no special tools attached. I can still help with explanations, brainstorming, and general questions!
"""


def _default(slug: str) -> str:
    return get_contract(slug).default


def _base_before(user_name, agent_name, settings, soul) -> str:
    settings = settings or {"personality_mode": "friendly", "communication_style": "balanced"}
    mode = settings.get("personality_mode", "friendly")
    greeting = f"talking to {user_name}. {owner_is_you(user_name)}" if user_name else "ready to help."
    block = (soul or "").strip() or _default(_PRESET_BEFORE.get(mode, "chatbot-friendly"))
    return fill_prompt("auto-base", _default("auto-base"), assistant_name=agent_name or "Automatos",
                       greeting=greeting, personality_block=block,
                       comm_suffix=_SUFFIX_BEFORE.get(settings.get("communication_style", "balanced"), ""))


def _prompt_before(has_tools: bool, **turn) -> str:
    """Auto's sections in the identity section's order, as built before the store was read."""
    return "\n".join([
        _base_before(**turn),
        _default("auto-platform-skill"),
        _default("auto-tools") if has_tools else _NO_TOOLS_BEFORE,
        _default("auto-how-i-respond"),
        fill_prompt("auto-what-i-avoid", _default("auto-what-i-avoid"), owner_rules=_default("auto-owner-rules")),
        _default("auto-memory-rules"),
    ])


def _prompt_now(has_tools: bool, *, user_name, agent_name, settings, soul) -> str:
    """The same sections, built now, in the identity section's order."""
    return "\n".join([
        AutomatosPersonality.get_base_system_prompt(user_name=user_name, agent_name=agent_name,
                                                    orchestrator_settings=settings, soul=soul),
        AutomatosPersonality.get_platform_skill(),
        AutomatosPersonality.get_tool_guidance_prompt(has_tools=has_tools),
        AutomatosPersonality.get_action_response_style(),
        AutomatosPersonality.get_anti_patterns(),
        AutomatosPersonality.get_self_learning_instruction(),
    ])


def _chat_identity(mode: str = "friendly", user_name: str = "Sam") -> str:
    """Auto's identity block as a chat turn builds it (a row with no soul, so the preset speaks)."""
    agent = SimpleNamespace(id=9, name="Auto", slug="auto-other", is_system_agent=False, workspace_id="ws-1",
                            use_custom_persona=False, custom_persona_prompt=None, persona=None, description=None)
    ctx = SectionContext(agent=agent, workspace_id="ws-1", workspace_name="Galway Roasters",
                         kwargs={"personality": True, "agent_name": "Auto", "user_name": user_name,
                                 "orchestrator_settings": {"personality_mode": mode,
                                                           "communication_style": "balanced"}})
    return asyncio.run(IdentitySection().render(ctx))


# ── the store ───────────────────────────────────────────────────────────────

def _use_store(monkeypatch, load) -> PromptRegistry:
    registry = PromptRegistry()
    replace_store_read(monkeypatch, load)
    monkeypatch.setattr(registry_module, "prompt_registry", registry)
    return registry


@pytest.fixture
def store(monkeypatch):
    """The store: ``saved`` maps a slug to its live text (version 2); any other slug has no live version."""
    saved: dict = {}
    _use_store(monkeypatch, lambda slug: (saved[slug], 2) if slug in saved else None)
    return saved


def _down(slug):
    raise OperationalError("SELECT 1", {}, Exception("connection refused"))


def _expected_saved(slug: str) -> str:
    """The saved version of ``slug`` as the built prompt carries it, its names filled in."""
    if slug == "auto-base":
        return fill_prompt(slug, SAVED[slug], assistant_name="Auto",
                           greeting=f"talking to Sam. {owner_is_you('Sam')}",
                           personality_block=_default("chatbot-friendly"), comm_suffix="")
    if slug == "auto-what-i-avoid":
        return fill_prompt(slug, SAVED[slug], owner_rules=_default("auto-owner-rules"))
    return SAVED[slug]


# ── a saved live version is what Auto is sent ───────────────────────────────

@pytest.mark.parametrize("slug", SLUGS)
def test_a_saved_live_version_is_the_text_in_autos_built_prompt(store, slug):
    store[slug] = SAVED[slug]

    prompt = _chat_identity(mode=MODE_OF.get(slug, "friendly"))

    assert _expected_saved(slug) in prompt
    assert JSON_EXAMPLE in prompt, "braces that are not a declared name are sent as written"
    default_marker = {"auto-base": "## Who You Are", "auto-what-i-avoid": "## What I Avoid"}.get(slug)
    assert (default_marker or _default(slug)) not in prompt


def test_a_version_made_live_after_a_turn_is_the_text_of_the_next(monkeypatch):
    saved = {"auto-tools": "\n## Tools, first version\n"}
    registry = _use_store(monkeypatch, lambda slug: (saved[slug], 2) if slug in saved else None)
    assert "Tools, first version" in _chat_identity()

    saved["auto-tools"] = "\n## Tools, second version\n"
    registry.clear_cache("auto-tools")
    prompt = _chat_identity()

    assert "Tools, second version" in prompt and "Tools, first version" not in prompt


def test_a_turn_without_tools_is_told_it_has_none_whatever_is_stored(store):
    store["auto-tools"] = SAVED["auto-tools"]

    assert AutomatosPersonality.get_tool_guidance_prompt(has_tools=False) == _NO_TOOLS_BEFORE


def test_the_module_keeps_no_copy_of_a_stored_text():
    """A module constant would be sent after a version went live; the text is read at each build."""
    defaults = {_default(slug) for slug in SLUGS}

    held = [name for name, value in vars(personality).items() if isinstance(value, str) and value in defaults]

    assert held == []


# ── with the store unreadable, the default ──────────────────────────────────

@pytest.mark.parametrize("slug", SLUGS)
def test_an_unreadable_store_sends_each_default_and_names_the_slug(monkeypatch, caplog, slug):
    _use_store(monkeypatch, _down)
    mode = MODE_OF.get(slug, "friendly")
    turn = dict(user_name="Sam", agent_name="Auto", soul=None,
                settings={"personality_mode": mode, "communication_style": "balanced"})

    with caplog.at_level(logging.WARNING, logger=registry_module.logger.name):
        built = _prompt_now(True, **turn)

    assert built == _prompt_before(True, **turn)
    assert any(r.levelno == logging.WARNING and slug in r.getMessage() for r in caplog.records)


# ── with no stored version, byte for byte what was built before ─────────────

TURNS = [
    dict(user_name="Sam", agent_name="Auto", soul=None,
         settings={"personality_mode": "friendly", "communication_style": "balanced"}),
    dict(user_name=None, agent_name=None, soul=None, settings=None),
    dict(user_name="Ana", agent_name="Auto", soul=None,
         settings={"personality_mode": "technical", "communication_style": "concise"}),
    dict(user_name="Sam", agent_name="Auto", soul="I'm Auto. I answer straight.",
         settings={"personality_mode": "professional", "communication_style": "detailed"}),
    dict(user_name="Sam", agent_name="Auto", soul="  ",
         settings={"personality_mode": "custom", "communication_style": "balanced"}),
]


@pytest.mark.parametrize("has_tools", [True, False])
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("unreadable", [False, True])
def test_with_no_stored_version_the_whole_prompt_is_what_it_was(monkeypatch, has_tools, turn, unreadable):
    _use_store(monkeypatch, _down if unreadable else (lambda slug: None))

    assert _prompt_now(has_tools, **turn) == _prompt_before(has_tools, **turn)


def test_the_chat_identity_leads_with_the_sections_as_they_were_in_their_order(store):
    prompt = _chat_identity()

    before = _prompt_before(True, user_name="Sam", agent_name="Auto", soul=None,
                            settings={"personality_mode": "friendly", "communication_style": "balanced"})
    assert prompt.startswith(before)
    headings = ["## Who You Are", "## Memory & Context", "## Platform Skill", "## Tools — How I Use Them",
                "## How I Respond", "## What I Avoid", "## Memory — What to Remember"]
    positions = [prompt.index(heading) for heading in headings]
    assert positions == sorted(positions)
