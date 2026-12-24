"""PRD-294 Wave 1: the text each call site sent before the store held it is the text it sends now.

The other ``test_prd294_*`` tests build the "text sent before" from the new code (a contract's ``default``,
``fill_prompt``, a renderer). A mistyped default would change both sides together. These tests compare with the
old literals instead, copied from the base commit (``git show 7adede751:orchestrator/<path>``) into
``helpers_prd294_texts_before_auto.py`` and ``helpers_prd294_texts_before_other.py``:

* each contract's default, with what the code now places after it, is the old text, character for character
  (this pins the input of every test that builds its expectation on ``get_contract(slug).default``);
* with no live version, and with the store unreadable, Auto's chat prompt, the short reply and an agent's
  identity are the old text built the old way, never through ``fill_prompt`` or a default.

PURE: the store read is replaced; no database, no model.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import OperationalError

from consumers.chatbot import atom_prompt
from consumers.chatbot.auto import _ASSESSMENT_OUTPUT
from consumers.chatbot.owner_is_you import owner_is_you
from consumers.chatbot.personality import AutomatosPersonality
from consumers.chatbot.smart_memory import DISTILL_ANSWER_FORMAT, DISTILL_CUE
from core.routing.engine import _ROUTING_ANSWER_FORMAT
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import PromptRegistry
from modules.context.ai_identity_rule import with_ai_identity_rule
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from modules.memory.thread_checkpoint import CHECKPOINT_ANSWER_FORMAT
from services.calibration import prompt as calibration
from services.watch_decider import _TWEAK_ANSWER_FORMAT
from tests.helpers_prd294_store import replace_store_read
from tests.helpers_prd294_texts_before_auto import OLD_AUTO_TEXTS
from tests.helpers_prd294_texts_before_other import OLD_OTHER_TEXTS

OLD_TEXTS = {**OLD_AUTO_TEXTS, **OLD_OTHER_TEXTS}
CHECKPOINT_TAIL = "\n\nTranscript:\n{transcript}\n\nCheckpoint (JSON object):"
DISTILL_EXCHANGE = "\n\nUser: {user_message}\nAssistant: {assistant_response}\n\n"


def _default(slug: str) -> str:
    return get_contract(slug).default


# What the code places after (or into) a contract's default, so that the whole is the old text.
WHOLE = {
    "routing-classifier": lambda: _default("routing-classifier") + _ROUTING_ANSWER_FORMAT,
    "complexity-analyzer": lambda: _default("complexity-analyzer") + _ASSESSMENT_OUTPUT,
    "watch-tweak": lambda: _default("watch-tweak") + _TWEAK_ANSWER_FORMAT,
    "calibration": lambda: _default("calibration") + calibration._ANSWER_FORMAT,
    "thread-checkpoint": lambda: (_default("thread-checkpoint").replace("{answer_format}", CHECKPOINT_ANSWER_FORMAT)
                                  + CHECKPOINT_TAIL),
    "memory-distill": lambda: (_default("memory-distill").replace("{memory_profile}", "") + "\n\n"
                               + DISTILL_ANSWER_FORMAT + DISTILL_EXCHANGE + DISTILL_CUE),
}


@pytest.mark.parametrize("slug", sorted(OLD_TEXTS))
def test_the_default_with_what_the_code_places_around_it_is_the_old_text(slug):
    whole = WHOLE.get(slug, lambda: _default(slug))()

    assert whole == OLD_TEXTS[slug]


def test_every_contract_but_agent_identity_and_the_one_added_since_has_an_old_text():
    """HARNESS's own prompt (PRD-294 §4.7) was written for the store: no code held a text for it before."""
    from core.services.prompt_contracts import CONTRACTS
    from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG

    assert set(CONTRACTS) - set(OLD_TEXTS) == {"agent-identity", HARNESS_DRAFT_SLUG}
    assert not set(OLD_TEXTS) - set(CONTRACTS)


# ── the store: no live version, or unreadable ───────────────────────────────

def _down(_slug):
    raise OperationalError("SELECT 1", {}, Exception("connection refused"))


@pytest.fixture(params=["no-live-version", "store-unreadable"])
def empty_store(request, monkeypatch):
    """A fresh process registry over a store that holds nothing, or cannot be read."""
    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    replace_store_read(monkeypatch, _down if request.param == "store-unreadable" else (lambda _slug: None))


# ── Auto's chat prompt, built from the old texts the old way ────────────────

OLD_COMM_SUFFIX = {
    "concise": "\n\n**Communication style:** Keep responses short and direct. Skip preambles.",
    "balanced": "",
    "detailed": "\n\n**Communication style:** Provide thorough explanations with examples and context.",
}
OLD_NO_TOOLS = """
## Tools

I'm in conversation mode — no special tools attached. I can still help with explanations, brainstorming, and general questions!
"""


def _old_base(user_name, agent_name, mode, style, soul) -> str:
    """get_base_system_prompt as it was: the f-string with its four values in."""
    greeting = f"talking to {user_name}. {owner_is_you(user_name)}" if user_name else "ready to help."
    block = (soul or "").strip() or OLD_AUTO_TEXTS[{"professional": "chatbot-professional",
                                                     "technical": "chatbot-technical"}.get(mode, "chatbot-friendly")]
    text = OLD_AUTO_TEXTS["auto-base"].replace("{personality_block}", block).replace("{comm_suffix}", OLD_COMM_SUFFIX[style])
    return text.replace("{assistant_name}", agent_name or "Automatos").replace("{greeting}", greeting)


AUTO_TURNS = [
    ("Sam", "Auto", "friendly", "balanced", None),
    (None, None, "friendly", "balanced", None),
    ("Ana", "Auto", "technical", "concise", None),
    ("Sam", "Auto", "professional", "detailed", "I'm Auto. I answer straight."),
    ("Sam", "Auto", "custom", "balanced", "  "),
]


@pytest.mark.parametrize("turn", AUTO_TURNS)
@pytest.mark.parametrize("has_tools", [True, False])
def test_autos_chat_prompt_is_the_old_texts_in_the_old_order(empty_store, turn, has_tools):
    user_name, agent_name, mode, style, soul = turn
    settings = None if (mode, style) == ("friendly", "balanced") and user_name is None else {
        "personality_mode": mode, "communication_style": style}
    built = "\n".join([
        AutomatosPersonality.get_base_system_prompt(user_name=user_name, agent_name=agent_name,
                                                    orchestrator_settings=settings, soul=soul),
        AutomatosPersonality.get_platform_skill(),
        AutomatosPersonality.get_tool_guidance_prompt(has_tools=has_tools),
        AutomatosPersonality.get_action_response_style(),
        AutomatosPersonality.get_anti_patterns(),
        AutomatosPersonality.get_self_learning_instruction(),
    ])

    assert built == "\n".join([
        _old_base(user_name, agent_name, mode, style, soul),
        OLD_AUTO_TEXTS["auto-platform-skill"],
        OLD_AUTO_TEXTS["auto-tools"] if has_tools else OLD_NO_TOOLS,
        OLD_AUTO_TEXTS["auto-how-i-respond"],
        OLD_AUTO_TEXTS["auto-what-i-avoid"].replace("{owner_rules}", OLD_AUTO_TEXTS["auto-owner-rules"]),
        OLD_AUTO_TEXTS["auto-memory-rules"],
    ])


def test_autos_execution_policy_ends_the_chat_identity_as_it_did(empty_store):
    agent = SimpleNamespace(id=9, name="Auto", slug="auto-other", is_system_agent=False, workspace_id="ws-1",
                            use_custom_persona=False, custom_persona_prompt=None, persona=None, description=None)
    ctx = SectionContext(agent=agent, workspace_id="ws-1", workspace_name="Galway Roasters",
                         kwargs={"personality": True, "agent_name": "Auto", "user_name": "Sam",
                                 "orchestrator_settings": {"personality_mode": "friendly",
                                                           "communication_style": "balanced"}})

    built = asyncio.run(IdentitySection().render(ctx))

    assert built.endswith("\n" + OLD_AUTO_TEXTS["auto-execution-policy"])


# ── the short reply ─────────────────────────────────────────────────────────

SHORT_REPLY_VALUES = {
    "{name}": "Auto", "{greeting}": "Good morning", "{today}": "Today is Saturday 5 December 2026. ",
    "{identity}": " You're talking to Sam.", "{description_block}": "", "{persona_block}": "",
    "{facts_block}": "\n\n## Automatos itself\nLocal edition.\n",
    "{owner_block}": "\n\n## What I Avoid\n" + OLD_AUTO_TEXTS["auto-owner-rules"] + "\n", "{memory_block}": "",
}


def test_the_short_reply_is_the_old_text_with_the_identity_rule_last(empty_store, monkeypatch):
    monkeypatch.setattr(atom_prompt, "time_of_day", lambda: "Good morning")
    old = OLD_AUTO_TEXTS["auto-short-reply"]
    for name, value in SHORT_REPLY_VALUES.items():
        old = old.replace(name, value)

    built = atom_prompt.atom_system_prompt(
        SimpleNamespace(name="Auto", description="", persona=None), identity=SHORT_REPLY_VALUES["{identity}"],
        memory_block="", facts="## Automatos itself\nLocal edition.", today=SHORT_REPLY_VALUES["{today}"])

    assert built == with_ai_identity_rule(old, None)


# ── an agent's identity outside chat ────────────────────────────────────────

OLD_RESPONSE_FORMATTING = (
    "\n## Response Formatting\n"
    "When you receive API/tool results:\n"
    "- Synthesize data into clear, human-friendly prose — do NOT dump raw JSON\n"
    "- Use bullet points or short paragraphs for a non-technical reader"
)


def _old_agent_identity(name, role, workspace, description, persona) -> str:
    """IdentitySection._build as it was: its parts joined by a newline."""
    parts = [f"You are {name}, an AI agent on the Automatos platform.", f"Your role: {role}", f"Workspace: {workspace}"]
    if description:
        parts.append(f"\n{description}")
    if persona:
        parts.append(f"\n## Persona & Communication Style\n{persona}")
    parts.append(OLD_RESPONSE_FORMATTING)
    return "\n".join(parts)


def _agent(description, persona) -> SimpleNamespace:
    return SimpleNamespace(name="Jim", agent_type="writer", description=description, use_custom_persona=bool(persona),
                           custom_persona_prompt=persona, persona=None)


@pytest.mark.parametrize("description, persona", [("Writes posts", "Be brief."), ("Writes posts", None),
                                                  (None, "Be brief."), (None, None)])
def test_an_agents_identity_is_the_old_text(empty_store, description, persona):
    ctx = SectionContext(agent=_agent(description, persona), workspace_id="ws-1", workspace_name="Café", kwargs={})

    built = asyncio.run(IdentitySection().render(ctx))

    assert built == _old_agent_identity("Jim", "writer", "Café", description, persona)
