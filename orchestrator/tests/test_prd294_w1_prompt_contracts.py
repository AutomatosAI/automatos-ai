"""PRD-294 Wave 1 (US-104): every stored prompt has a contract, and a prompt is filled in safely.

* The contracts are exactly the 33 prompts of PRD-294 §4.2 and HARNESS's own (§4.7), each naming the
  placeholders its call site fills in, and each contract's placeholders are exactly the ``{name}`` tokens of its default.
* ``fill_prompt`` replaces only the contract's declared names: a JSON example, ``{{`` and an undeclared
  ``{name}`` are sent exactly as written, a filled-in value is never read again for names, and a call
  that gives a name the contract does not declare, or leaves one out, is refused.
* A default moved from a ``str.format`` template is stored with single braces.
* The call sites send their contract's default: each constant is the contract's text, and a builder's
  output is the filled default (plus the output format the code appends, where the parser reads one).

PURE: no database.
"""
from __future__ import annotations

import pytest

from core.services.prompt_contracts import CONTRACTS, fill_prompt, get_contract, placeholder_names
from core.services.prompt_contracts.contract import PromptContract, PromptRoute

# PRD-294 §4.2's table: each stored prompt and the names its call site fills in.
EXPECTED = {
    "chatbot-friendly": set(),
    "chatbot-professional": set(),
    "chatbot-technical": set(),
    "auto-base": {"assistant_name", "greeting", "personality_block", "comm_suffix"},
    "auto-tools": set(),
    "auto-platform-skill": set(),
    "auto-memory-rules": set(),
    "auto-what-i-avoid": {"owner_rules"},
    "auto-owner-rules": set(),
    "auto-how-i-respond": set(),
    "auto-execution-policy": set(),
    "auto-plan-mode": set(),
    "auto-short-reply": {"name", "greeting", "today", "identity", "description_block", "persona_block",
                         "facts_block", "owner_block", "memory_block"},
    "routing-classifier": {"message", "available_routes", "semantic_hint"},
    "complexity-analyzer": {"message", "conversation_turn", "platform_context"},
    "agent-identity": {"agent_name", "agent_type", "workspace_name", "description_block", "persona_block"},
    "task-decomposer": {"min_tasks", "max_tasks"},
    "mission-replanner": {"min_tasks", "max_tasks"},
    "clarification-answer": {"no_answer"},
    "task-plan-questions": set(),
    "task-plan-refine": set(),
    "quality-assessor": set(),
    "mission-consistency": set(),
    "run-judge": set(),
    "watch-diagnosis": set(),
    "watch-tweak": set(),
    "workspace-digest": set(),
    "conversation-summary": set(),
    "thread-checkpoint": {"prior_block", "answer_format"},
    "calibration": {"max_lines", "line_chars", "offers", "offer_chars", "language"},
    "check-in-rules": set(),
    "memory-distill": {"memory_profile"},
    "socials-compose": set(),
    # PRD-294 §4.7 (US-304): HARNESS's own prompt, how it writes a draft of a stored prompt.
    "harness-prompt-draft": set(),
}


def test_the_contracts_are_the_33_prompts_of_the_prd_and_harnesss_own():
    assert len(EXPECTED) == 34
    assert set(CONTRACTS) == set(EXPECTED)


@pytest.mark.parametrize("slug", sorted(EXPECTED))
def test_each_contract_declares_the_names_its_call_site_fills_in(slug):
    contract = get_contract(slug)
    assert contract.placeholders == frozenset(EXPECTED[slug])
    assert contract.placeholders == placeholder_names(contract.default)
    assert contract.default.strip(), "a contract's default is the text the call site sends"
    assert contract.slug == slug and contract.used_by and contract.call_site.endswith(".py")
    assert contract.route.service


def test_a_contract_whose_placeholders_differ_from_its_default_is_refused():
    with pytest.raises(ValueError, match="names"):
        PromptContract(slug="x", display_name="X", category="c", used_by="u", call_site="m.py",
                       placeholders=frozenset({"a"}), default="Hello {b}", route=PromptRoute("orchestrator"))


def test_an_unknown_slug_has_no_contract():
    with pytest.raises(KeyError, match="no-such-prompt"):
        get_contract("no-such-prompt")


def test_braces_that_are_not_a_declared_name_pass_through_unchanged():
    text = 'Reply {"a": 1} and {{ok}} for {no_answer}; keep {other} and {not a name}.'

    filled = fill_prompt("clarification-answer", text, no_answer="NO_ANSWER")

    assert filled == 'Reply {"a": 1} and {{ok}} for NO_ANSWER; keep {other} and {not a name}.'


def test_a_filled_in_value_is_never_read_again_for_names():
    filled = fill_prompt("thread-checkpoint", "{prior_block}|{answer_format}",
                         prior_block="{answer_format}", answer_format='{"k": "{prior_block}"}')

    assert filled == '{answer_format}|{"k": "{prior_block}"}'


def test_values_are_filled_in_as_text():
    filled = fill_prompt("task-decomposer", "between {min_tasks} and {max_tasks}", min_tasks=1, max_tasks=20)

    assert filled == "between 1 and 20"


@pytest.mark.parametrize("values", [{}, {"no_answer": "X", "extra": "Y"}, {"other": "X"}])
def test_a_call_must_give_exactly_the_declared_names(values):
    with pytest.raises(ValueError, match="clarification-answer"):
        fill_prompt("clarification-answer", "{no_answer}", **values)


def test_the_calibration_default_is_stored_with_single_braces():
    from services.calibration.prompt import _ANSWER_FORMAT

    default = get_contract("calibration").default

    assert "{{" not in default and "}}" not in default
    assert '{"lines": [{"text": "...", "sources": ["D1"]}]' in _ANSWER_FORMAT  # the shape is code, single braces
    assert "{{" not in _ANSWER_FORMAT and '{"lines"' not in default


def test_the_call_site_constants_are_the_contract_defaults():
    from consumers.chatbot import personality

    pairs = [
        (personality._personality_preset("friendly"), "chatbot-friendly"),
        (personality._personality_preset("professional"), "chatbot-professional"),
        (personality._personality_preset("technical"), "chatbot-technical"),
        (personality.AutomatosPersonality.get_tool_guidance_prompt(has_tools=True), "auto-tools"),
        (personality.AutomatosPersonality.get_platform_skill(), "auto-platform-skill"),
        (personality.AutomatosPersonality.get_self_learning_instruction(), "auto-memory-rules"),
        (personality.AutomatosPersonality.get_action_response_style(), "auto-how-i-respond"),
    ]
    for sent, slug in pairs:
        assert sent == get_contract(slug).default, slug


def test_the_builders_send_their_filled_default():
    from consumers.chatbot.auto import _ASSESSMENT_OUTPUT, build_assessment_prompt
    from consumers.chatbot.personality import AutomatosPersonality

    assessment = build_assessment_prompt(get_contract("complexity-analyzer").default, "Send an email to John", 3,
                                         "\n- Jim (dev)\n")
    assert assessment == fill_prompt("complexity-analyzer", get_contract("complexity-analyzer").default,
                                     message="Send an email to John", conversation_turn=3,
                                     platform_context="\n- Jim (dev)\n") + _ASSESSMENT_OUTPUT
    assert AutomatosPersonality.get_anti_patterns() == fill_prompt(
        "auto-what-i-avoid", get_contract("auto-what-i-avoid").default,
        owner_rules=get_contract("auto-owner-rules").default)


def test_the_router_appends_its_answer_format_after_the_stored_text():
    from core.routing.engine import UniversalRouter

    agents = [{"agent_id": 7, "name": "Jim", "description": "dev", "apps": [], "tags": []}]
    prompt = UniversalRouter._build_classification_prompt(
        get_contract("routing-classifier").default, 'Fix {"a": 1}', agents, None)

    assert prompt.startswith(get_contract("routing-classifier").default.split("{message}")[0])
    assert 'User request: "Fix {"a": 1}"' in prompt
    assert prompt.endswith('{"agent_id": <int>, "confidence": <float 0-1>}\n')
