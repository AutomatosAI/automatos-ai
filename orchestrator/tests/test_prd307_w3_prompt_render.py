"""PRD-307 §4.3: the words of a workspace's prompt, what a test case of them gives, and the call a test makes of both.

A test must send what the agent is really sent, so the builders are the real ones: only what is outside them (the
database, the catalogue, the connected apps) is given (``tests/helpers_prd294_renderers.py``). No database, no model.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from core.services.playbook_placeholders import placeholder_names, step_prompt
from core.services.prompt_test_runner import CaseRefused
from modules.context.modes import ContextMode
from services.step_lessons import playbook_step_prompt
from services.workspace_prompts import render
from services.workspace_prompts.cases import names_read
from services.workspace_prompts.render import CASE_LEAVES_OUT, StepCall
from services.workspace_prompts.words import (
    DIGEST_CHARS, in_run_order, persona_words, read_step_target, same_words, step_key, steps_with_words, with_step_words,
)
from tests.helpers_prd294_renderers import TOOL, WORKSPACE, content, offline, store  # noqa: F401 - fixtures by name

ADA = NS(id=7, name="Ada", workspace_id=WORKSPACE, slug="ada", is_system_agent=False, use_custom_persona=True,
         custom_persona_prompt="You are Ada, the old one.", persona=None, persona_id=None, description="",
         agent_type="custom", configuration={})
PLAYBOOK_ID = 12
LESSON = "The owner's note: no emojis."
HINT = "Use GMAIL_SEND_EMAIL."
APP_ACTION = {"type": "function", "function": {"name": "GMAIL_SEND_EMAIL", "parameters": {}}}
GENERIC = {"type": "function", "function": {"name": render.GENERIC_APP_TOOL, "parameters": {}}}


# ── the words ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("use_custom, custom, persona, said", [
    (True, "Own words", "Persona's", "Own words"),
    (True, "  ", "Persona's", "Persona's"),
    (False, "Own words", "Persona's", "Persona's"),
    (False, "Own words", None, ""),
])
def test_an_agent_says_its_own_words_when_it_uses_them_else_its_personas(use_custom, custom, persona, said):
    assert persona_words(use_custom, custom, persona) == said


def test_a_step_is_named_by_its_id_where_that_can_stand_in_an_address():
    assert (step_key({"step_id": "s1"}, 4), step_key({}, 4)) == ("s1", "step-5")
    odd = step_key({"step_id": "write / send"}, 0)
    assert len(odd) == DIGEST_CHARS and odd.isalnum() and odd == step_key({"step_id": "write / send"}, 3)
    assert read_step_target("12:s1") == (12, "s1")
    assert [read_step_target(bad) for bad in ("s1", "12:", "x:s1", "99999999999:s1")] == [None] * 4


def test_only_steps_with_a_prompt_have_words_and_changing_one_leaves_the_stored_steps_alone():
    stored = [{"step_id": "s1", "prompt_template": "Read"}, {"step_id": "doc", "type": "document"},
              {"step_id": "s1", "prompt_template": "Twice"}]
    first, second = steps_with_words(stored)
    assert (first.key, first.index, first.prompt) == ("s1", 0, "Read")
    assert (second.index, second.prompt, len(second.key)) == (2, "Twice", DIGEST_CHARS), "one id, two steps: both seen"
    assert steps_with_words(None) == []
    changed = with_step_words(stored, 0, "Read them all")
    assert (changed[0]["prompt_template"], stored[0]["prompt_template"], changed[1:]) == ("Read them all", "Read", stored[1:])
    assert same_words(" Read\n", "Read") and same_words(None, "") and not same_words("Read", "read")


def test_the_steps_are_taken_in_the_order_a_run_takes_them():
    second, first = {"step_id": "b", "order": 2}, {"step_id": "a", "order": 1}
    assert in_run_order([second, first], 0) == ((first, second), 1)


# ── what a step's words read ────────────────────────────────────────────────

def test_the_names_a_step_reads_are_its_blanks_and_the_earlier_answers_it_names():
    words = 'For {{ client }} on {input.day}: use {answer_1}, all of {input}, as {"json": "{other}"}.'
    assert placeholder_names(words, ["answer_1", "answer_2"]) == {"client", "day", "answer_1"}
    first = NS(kind="playbook_step", place=0, steps=({"output_key": "answer_1"}, {"order": 2}, {"order": 3}))
    third = NS(kind="playbook_step", place=2, steps=first.steps)
    assert names_read(first, words) == {"client", "day", "input"}
    assert names_read(third, "{answer_1} and {step_2}") == {"answer_1", "step_2", "input", "previous_steps"}
    assert names_read(NS(kind="agent_persona", place=0, steps=()), words) == {"message"}


def test_a_step_that_names_nothing_is_told_what_the_run_was_given_ahead_of_its_task():
    assert step_prompt("Write it.", None) == "Write it."
    assert step_prompt("Write about {input}.", {"content": "tea"}) == "Write about tea."
    told = step_prompt("Write it.", {"content": "Two orders", "issue_key": "AB-1", "shop": "Larder"})
    assert told == ("## Ticket Reference\n- issue_key: AB-1\n\n## Trigger Context\nTwo orders\n\n"
                    "## Additional Metadata\n- shop: Larder\n\n## Your Task\nWrite it.")


# ── the call of a step ──────────────────────────────────────────────────────

def _call(place=1, **fields):
    steps = ({"step_id": "s1", "order": 1, "output_key": "answer_1"}, {"step_id": "s2", "order": 2, **fields})
    return StepCall(agent_id=ADA.id, playbook_id=PLAYBOOK_ID, playbook_name="Weekly", steps=steps, place=place,
                    output_keys=("answer_1",) if place else ())


def test_a_case_that_leaves_out_what_this_version_reads_is_refused_by_name():
    with pytest.raises(CaseRefused) as refused:
        render.step_values(_call(), "For {{client}} from {answer_1} on {input.day}", {"input": "x", "client": "Larder"})
    assert str(refused.value) == CASE_LEAVES_OUT.format(names="answer_1, day")
    with pytest.raises(CaseRefused):
        render._filled(_call(), "All of {input}", {"input": " ", "previous_steps": ""})


def test_what_the_run_was_given_and_what_the_steps_answered_are_told_apart():
    case = {"input": "Two orders", "previous_steps": "Read.", "client": "Larder", "answer_1": "Tea", "unread": "x"}
    assert render.step_values(_call(), "{{client}} {answer_1}", case) == (
        {"content": "Two orders", "client": "Larder"}, {"answer_1": "Tea"})
    assert render.step_values(_call(), "Go", {"input": "  "}) == ({}, {})


def test_a_review_steps_test_asks_for_the_verdict_its_run_asks_for():
    gated = _call(review_gate={"send_back_to": 1, "max_loops": 2})
    prompt, _ = render._filled(gated, "Review {answer_1}.", {"input": "", "previous_steps": "", "answer_1": "the note"})
    assert prompt.startswith("Review the note.\n\n## Your verdict") and "step 1" in prompt
    plain, _ = render._filled(_call(), "Review {answer_1}.", {"input": "", "previous_steps": "", "answer_1": "the note"})
    assert plain == "Review the note."


@pytest.fixture
def a_step(offline, monkeypatch):  # noqa: F811
    """The outside of a step's build: its agent, its lessons, its context and its connected apps."""
    state = NS(built=[], told=[], apps=NS(tools=[APP_ACTION], app_names=["gmail"]), hints=None, offline=offline)

    class _Context:
        def __init__(self, db):
            pass

        async def build_context(self, **asked):
            state.built.append(asked)
            return NS(system_prompt=f"You are {asked['agent'].name}.", tools=[TOOL, GENERIC])

    async def lookup(_search, step):
        return state.hints if step.endswith("action hints") else state.apps

    def lessons(bound):
        state.told.append(bound)
        return f"{bound['clean_prompt']}\n\n{LESSON}"

    monkeypatch.setattr(render, "_agent_row", lambda db, agent_id, workspace_id: ADA)
    monkeypatch.setattr("modules.context.ContextService", _Context)
    monkeypatch.setattr("services.step_lessons.playbook_step_prompt", lessons)
    monkeypatch.setattr("core.composio.gate.composio_allowed", lambda: True)
    monkeypatch.setattr("core.composio.off_loop.composio_lookup", lookup)
    return state


CASE = {"input": "Monday", "previous_steps": "Step 1: two orders.", "answer_1": "Two orders."}


def _names(call):
    return [tool["function"]["name"] for tool in call.tools]


def test_a_steps_call_is_its_runs_words_lessons_place_and_tools(a_step):
    call = asyncio.run(render.render_step(_call(), str(WORKSPACE), "Write the note from {answer_1}", CASE))

    system, apps, user = call.messages
    assert (system["content"], user["role"]) == ("You are Ada.", "user")
    assert "gmail" in apps["content"]
    assert user["content"] == f"Write the note from Two orders.\n\n{LESSON}"
    [asked] = a_step.built
    assert (asked["mode"], asked["skip_memory"], asked["agent"]) == (ContextMode.RECIPE, True, ADA)
    assert asked["recipe_step"] == {"name": "Weekly", "step_number": 2, "total_steps": 2,
                                    "instructions": user["content"], "previous_output": "Step 1: two orders."}
    assert _names(call) == ["platform_execute", "GMAIL_SEND_EMAIL", "scratchpad_write", "scratchpad_read"]
    [bound] = a_step.told
    assert (bound["step_order"], bound["total_steps"], bound["recipe_execution_id"]) == (2, 2, None)
    assert bound["playbook_id"] == PLAYBOOK_ID
    assert all(session.ended == ["rollback", "close"] for session in a_step.offline.sessions)


def test_a_first_step_with_no_connected_app_keeps_its_own_tools_and_reads_no_scratchpad(a_step):
    a_step.apps = None
    call = asyncio.run(render.render_step(_call(place=0), str(WORKSPACE), "Read the orders of {input}.", {"input": "Monday"}))
    assert [message["role"] for message in call.messages] == ["system", "user"]
    assert call.messages[1]["content"].startswith("Read the orders of Monday.")
    assert _names(call) == ["platform_execute", render.GENERIC_APP_TOOL, "scratchpad_write"]


def test_with_no_action_found_a_step_is_told_the_hints_its_run_falls_back_to(a_step):
    a_step.apps, a_step.hints = None, NS(hint_lines=["Your apps: gmail.", HINT])
    call = asyncio.run(render.render_step(_call(), str(WORKSPACE), "Write the note from {answer_1}", CASE))
    assert [message["role"] for message in call.messages] == ["system", "system", "user"]
    assert call.messages[1]["content"] == f"Your apps: gmail.\n{HINT}"
    assert render.GENERIC_APP_TOOL in _names(call)


def test_a_steps_test_is_told_the_playbooks_standing_notes_with_no_run_to_read_them_from(monkeypatch):
    asked = []

    def notes(db, workspace_id, playbook_id, *, but_not=None):
        asked.append(playbook_id)
        return ["Sign as Larder."]

    monkeypatch.setattr("services.ticket_redo.playbook_lessons", notes)
    monkeypatch.setattr("services.ticket_redo.lessons_block", lambda *args, **kwargs: None)
    told = playbook_step_prompt({"db": None, "workspace_id": WORKSPACE, "agent": ADA, "clean_prompt": "Write it.",
                                 "recipe_execution_id": None, "playbook_id": PLAYBOOK_ID, "step_order": 1,
                                 "total_steps": 2})
    assert asked == [PLAYBOOK_ID] and told.startswith("Write it.") and "- Sign as Larder." in told


# ── the call of a persona ───────────────────────────────────────────────────

def test_a_personas_call_is_the_agents_chat_turn_speaking_with_the_given_words(offline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(render, "_agent_row", lambda db, agent_id, workspace_id: ADA)
    call = asyncio.run(render.render_persona(ADA.id, str(WORKSPACE), "You are Ada, brief and kind.", {"message": "Hello Ada"}))

    assert call.messages[0]["role"] == "system" and "You are Ada, brief and kind." in call.messages[0]["content"]
    assert "the old one" not in content(call.messages)
    assert (call.messages[-1]["role"], call.messages[-1]["content"]) == ("user", "Hello Ada")
    assert _names(call) == ["platform_execute"]
    assert offline.tools_asked == [{"agent_id": ADA.id, "query": None}]
    assert (ADA.custom_persona_prompt, ADA.use_custom_persona) == ("You are Ada, the old one.", True)
