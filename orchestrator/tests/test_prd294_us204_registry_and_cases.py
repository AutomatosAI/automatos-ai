"""PRD-294 §4.5 (US-204): one renderer per stored prompt, the case input it takes, and every starter case rendered.

* ``RENDERERS`` holds exactly one renderer per contract's slug: none missing, none extra.
* A case whose input names other keys than the prompt takes is refused with ``CaseInputError``, whose words name
  every key the prompt takes; a slug with no renderer is refused with ``RenderError``.
* Each whole prompt (rows 14-33), rendered with a draft: the draft is in the message the call site puts the stored
  text in, the live text is nowhere, and every case input is in the message the call site puts it in (a JSON input
  by its string leaves).
* Every starter case (``STARTER_CASES``) renders through ``render_case`` with a draft, which is in the call; the
  render calls no model and leaves every session it opened rolled back and closed, having made no other use of it.

PURE: the store, the session, the model and the workspace's reads are replaced (``tests/helpers_prd294_renderers.py``).
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Iterator, List, Mapping, Tuple

import pytest

from core.seeds.prompt_test_cases import STARTER_CASES
from core.services.prompt_contracts import CONTRACTS
from core.services.prompt_contracts.case_input import AUTO_SECTION_SLUGS, case_input_keys
from core.services.prompt_renderers import RENDERERS, CaseInputError, RenderedCall, RenderError, render_case
from core.services.prompt_renderers.registry import _WHOLE_PROMPTS
from tests.helpers_prd294_renderers import (  # noqa: F401 - fixtures used by name
    WORKSPACE,
    content,
    draft_text,
    offline,
    store,
)

SYSTEM, LAST = 0, -1


def _render(slug: str, text: str, case_input: Mapping[str, str]) -> RenderedCall:
    return asyncio.run(render_case(slug, text, case_input, workspace_id=WORKSPACE))


# ── the registry ──────────────────────────────────────────────────────────────

def test_every_contract_has_exactly_one_renderer_and_none_is_extra():
    assert set(RENDERERS) == set(CONTRACTS)
    assert len(RENDERERS) == len(CONTRACTS)
    assert not set(_WHOLE_PROMPTS) & AUTO_SECTION_SLUGS, "a slug is rendered as a section and as a whole prompt"
    assert set(_WHOLE_PROMPTS) | AUTO_SECTION_SLUGS == set(CONTRACTS)


@pytest.mark.parametrize("slug, case_input", [
    ("task-decomposer", {"goal": "g", "agent_roster": "r", "min_tasks": "1", "max_tasks": "20", "tone": "x"}),
    ("task-decomposer", {"goal": "g", "agent_roster": "r"}),
    ("auto-base", {"message": "Hello", "goal": "g"}),
    ("auto-base", {}),
])
def test_a_wrong_key_set_is_refused_naming_the_keys_the_prompt_takes(slug, case_input):
    with pytest.raises(CaseInputError) as refused:
        _render(slug, draft_text(slug), case_input)

    words = str(refused.value)
    assert slug in words
    assert f"It takes {', '.join(sorted(case_input_keys(slug)))}." in words


def test_a_slug_with_no_renderer_is_refused():
    with pytest.raises(RenderError) as refused:
        _render("no-such-prompt", "text", {})

    assert not isinstance(refused.value, CaseInputError)
    assert "no-such-prompt" in str(refused.value)


# ── the whole prompts: the draft and every input where the call site puts it ────

def _json(value: Any) -> str:
    return json.dumps(value)


# slug -> (case input, the message holding the stored text, the message each input goes in, the JSON inputs)
WHOLE: Dict[str, Tuple[Dict[str, str], int, Dict[str, int], Tuple[str, ...]]] = {
    "routing-classifier": (
        {"message": "Ship the October box", "available_routes": "  - ID: 7, Name: Jim, Description: Ships releases",
         "semantic_hint": "Consider Jim first."}, LAST, {}, ()),
    "complexity-analyzer": (
        {"message": "Get OPS to reorder the green stock", "conversation_turn": "17",
         "platform_context": "## Agents\n- OPS: stock"}, LAST, {}, ()),
    "agent-identity": (
        {"agent_name": "Nova", "agent_type": "researcher", "workspace_name": "Riverside Bakery",
         "description_block": "\n\nFinds suppliers.", "persona_block": "\n\n## Persona\nCalm and brief.",
         "task": "Find three flour suppliers."}, SYSTEM, {"task": LAST}, ()),
    "task-decomposer": (
        {"min_tasks": "2", "max_tasks": "9", "goal": "Launch the spring menu", "agent_roster": "- writer: menus"},
        SYSTEM, {"goal": LAST, "agent_roster": LAST}, ()),
    "mission-replanner": (
        {"min_tasks": "2", "max_tasks": "9", "goal": "Launch the spring menu", "agent_roster": "- writer: menus",
         "completed_tasks": "- **Menu copy**: done", "failed_task": "Price the menu",
         "failure_reason": "No cost sheet"},
        SYSTEM, {"goal": LAST, "agent_roster": LAST, "completed_tasks": LAST, "failed_task": LAST,
                 "failure_reason": LAST}, ()),
    "clarification-answer": (
        {"no_answer": "CANNOT_SAY", "question": "Which bucket do I write to?",
         "context": "[1] (Task: Upload)\nUse the staging bucket."}, SYSTEM, {"question": LAST, "context": LAST}, ()),
    "task-plan-questions": ({"raw_prompt": "Build a lead list"}, SYSTEM, {"raw_prompt": LAST}, ()),
    "task-plan-refine": (
        {"raw_prompt": "Build a lead list", "answers": "Q: Scope? -> A: UK"}, SYSTEM,
        {"raw_prompt": LAST, "answers": LAST}, ()),
    "quality-assessor": (
        {"task_title": "Write the summary", "task_description": "Summarise the quarterly report",
         "definition_of_done": "Three bullet points", "output": "Revenue rose 12% in the quarter."}, SYSTEM,
        {"task_title": LAST, "task_description": LAST, "definition_of_done": LAST, "output": LAST}, ()),
    "mission-consistency": (
        {"goal": "Plan the launch",
         "task_outputs": _json([{"task_id": "1", "title": "Dates", "output": "Launch on 3 March."},
                                {"task_id": "2", "title": "Press", "output": "Launch on 9 March."}])},
        SYSTEM, {"goal": LAST, "task_outputs": LAST}, ("task_outputs",)),
    "run-judge": (
        {"success_criteria": "The quarterly report", "run_inputs": _json({"customer": "Harbour Cafe"}),
         "run_kind": "playbook_execution", "terminal_state": "completed", "output": "Revenue rose 12%."}, SYSTEM,
        {"success_criteria": LAST, "run_inputs": LAST, "run_kind": LAST, "terminal_state": LAST, "output": LAST},
        ("run_inputs",)),
    "watch-diagnosis": (
        {"success_criteria": "Ship the report", "terminal_state": "failed", "verdict_reasoning": "Missing figures",
         "evidence": '{"error_message": "timeout"}', "allowed_actions": "['escalate', 'rerun']"}, SYSTEM,
        {"success_criteria": LAST, "terminal_state": LAST, "verdict_reasoning": LAST, "evidence": LAST,
         "allowed_actions": LAST}, ()),
    "watch-tweak": (
        {"diagnosed_problem": "The step never names the quarter.", "steps": "- s1: Write it"}, SYSTEM,
        {"diagnosed_problem": LAST, "steps": LAST}, ()),
    "workspace-digest": (
        {"snapshot": _json({"counts": {"blocked": 2}, "needs_attention": [{"title": "Invoice run"}], "active": [],
                            "recent_completions": [{"title": "Stock count"}]})}, SYSTEM, {"snapshot": LAST},
        ("snapshot",)),
    "conversation-summary": (
        {"conversation": "User: keep the March date\nAssistant: Noted."}, SYSTEM, {"conversation": LAST}, ()),
    "thread-checkpoint": (
        {"prior_block": "Before: the stall plan.\n\n", "answer_format": "Answer as one JSON object.",
         "transcript": "User: book the market stall"}, SYSTEM,
        {"prior_block": SYSTEM, "answer_format": SYSTEM, "transcript": SYSTEM}, ()),
    "memory-distill": (
        {"memory_profile": "Profile: a bakery.\n\n", "user_message": "We open at 7.",
         "assistant_response": "Noted: you open at 7 am."}, SYSTEM,
        {"memory_profile": SYSTEM, "user_message": SYSTEM, "assistant_response": SYSTEM}, ()),
    "calibration": (
        {"max_lines": "5", "line_chars": "120", "offers": "3", "offer_chars": "80", "language": "English",
         "sources": "## Deliverables\nD1 Spring menu"}, SYSTEM,
        {"max_lines": SYSTEM, "line_chars": SYSTEM, "offers": SYSTEM, "offer_chars": SYSTEM, "language": SYSTEM,
         "sources": LAST}, ()),
    "check-in-rules": (
        {"signals": '{"kind": "task_failed", "title": "Invoice run"}', "open_titles": '"Restock flour"',
         "hidden_titles": '"Old reminder"'}, SYSTEM,
        {"signals": SYSTEM, "open_titles": SYSTEM, "hidden_titles": SYSTEM}, ()),
    "socials-compose": (
        {"material": _json({"brief": "Launch day", "format": "image", "channels": [], "templates": []})}, SYSTEM,
        {"material": LAST}, ("material",)),
    # PRD-294 §4.7 (US-304): HARNESS's drafting call; the stored text is the system message, the rest the user's.
    "harness-prompt-draft": (
        {"prompt_name": "Agent: who it is", "used_by": "An agent's identity outside chat",
         "placeholders": "{agent_name}", "live_text": "You are {agent_name}. Answer in one paragraph.",
         "failing_cases": _json([{"name": "a list asked for", "input": {"task": "List three suppliers."},
                                  "why": "It answered in one paragraph."}])},
        SYSTEM, {"prompt_name": LAST, "used_by": LAST, "placeholders": LAST, "live_text": LAST,
                 "failing_cases": LAST}, ("failing_cases",)),
}


def _leaves(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield str(value)


def _expected_parts(case_input: Mapping[str, str], json_keys: Tuple[str, ...]) -> Dict[str, List[str]]:
    return {key: list(_leaves(json.loads(value))) if key in json_keys else [value] for key, value in case_input.items()}


def test_the_table_covers_every_whole_prompt():
    assert set(WHOLE) == set(_WHOLE_PROMPTS)


@pytest.mark.parametrize("slug", sorted(WHOLE))
def test_a_whole_prompt_sends_the_draft_not_the_live_text_and_every_input_where_its_call_site_does(slug, offline):  # noqa: F811
    case_input, stored_at, where, json_keys = WHOLE[slug]
    assert set(case_input) == case_input_keys(slug)

    rendered = _render(slug, draft_text(slug), case_input)

    messages = rendered.messages
    assert f"DRAFT[{slug}]" in messages[stored_at]["content"]
    assert f"LIVE[{slug}]" not in content(messages)
    for key, parts in _expected_parts(case_input, json_keys).items():
        at = where.get(key, stored_at)
        for part in parts:
            assert part in messages[at]["content"], f"{slug}: {key} ({part!r}) is not in message {at}"


# ── every starter case ────────────────────────────────────────────────────────

STARTER = [(slug, case) for slug, cases in sorted(STARTER_CASES.items()) for case in cases]


@pytest.mark.parametrize("slug, case", STARTER, ids=[f"{slug}:{case.name}" for slug, case in STARTER])
def test_every_starter_case_renders_through_render_case(slug, case, offline):  # noqa: F811
    rendered = _render(slug, draft_text(slug), case.input)

    assert isinstance(rendered, RenderedCall) and rendered.messages
    assert all(message["role"] in ("system", "user") and isinstance(message["content"], str)
               for message in rendered.messages)
    assert f"DRAFT[{slug}]" in content(rendered.messages)
    assert f"LIVE[{slug}]" not in content(rendered.messages)
    assert all(session.ended == ["rollback", "close"] for session in offline.sessions)


def test_every_contract_has_starter_cases_to_render():
    assert {slug for slug, _ in STARTER} == set(CONTRACTS)
