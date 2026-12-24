"""A mission's plan survives a long goal and checks written as sentences, and a redo keeps its brief.

* A template put the whole goal in every step's title. A goal longer than the title's column (500 characters) made
  the mission fail while it was planned.
* A check written as a sentence broke the step's prompt and its check, which both ask a check for its type.
* The required headings were never found when the plan wrote them with their marks ("## Findings"), nor at any
  heading level: the pattern's own braces were read as a value.
* A step sent back to be redone was given its old answer and the complaint, and not what it had been asked for.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.models.orchestration import OrchestrationTask
from modules.coordination.criteria import IN_WORDS, as_criteria
from modules.coordination.deterministic_checks import DeterministicChecker, DeterministicResult
from modules.coordination.dispatcher import MissionDispatcher
from modules.coordination.planner import MAX_TITLE_CHARS, _parse_plan
from modules.coordination.revision_prompt import revision_parts
from modules.coordination.templates import GOAL_IN_TITLE_CHARS, TEMPLATE_REGISTRY, render_template
from modules.coordination.verification import _build_judge_prompt

LONG_GOAL = "Compare the wholesale suppliers for the spring menu. " * 40
SENTENCE = "Names the three suppliers"


@pytest.mark.parametrize("template", TEMPLATE_REGISTRY, ids=lambda template: template.id)
def test_a_long_goal_fits_every_templates_titles_and_stays_whole_in_the_briefs(template):
    steps = render_template(template, LONG_GOAL)
    assert all(len(step["title"]) <= OrchestrationTask.title.type.length for step in steps)
    assert any(LONG_GOAL in step["description"] for step in steps)


def test_a_title_takes_the_goals_first_line():
    (first, *_rest) = render_template(TEMPLATE_REGISTRY[0], "\nCompare the suppliers\nand here is all I know…")
    assert first["title"].endswith("Compare the suppliers")
    (cut, *_rest) = render_template(TEMPLATE_REGISTRY[0], "x" * 900)
    assert cut["title"].endswith("x" * GOAL_IN_TITLE_CHARS + "…")


def test_a_plans_own_long_title_is_cut_to_the_column():
    errors = []
    (step,), _deps = _parse_plan({"tasks": [{"title": "t" * 900, "agent_role": "writer"}]}, errors)
    assert (errors, len(step.title), MAX_TITLE_CHARS) == ([], MAX_TITLE_CHARS, OrchestrationTask.title.type.length)


def test_checks_come_out_as_objects_in_their_order():
    check = {"type": "min_length", "value": 5}
    assert as_criteria([check, f" {SENTENCE} ", "", None, 7]) == [check, {"type": IN_WORDS, "value": SENTENCE}]
    assert as_criteria("not a list") == as_criteria(None) == []


def test_a_planned_steps_sentence_is_kept_as_a_check():
    (step,), _deps = _parse_plan({"tasks": [{"title": "Compare", "agent_role": "writer",
                                             "verification_criteria": [SENTENCE, 3]}]}, [])
    assert step.verification_criteria == [{"type": IN_WORDS, "value": SENTENCE}]


def test_an_imported_plan_keeps_its_sentences_and_cuts_its_titles(db_session, seed_workspace):
    from services.coordinator_service import CoordinatorService

    run = CoordinatorService().import_plan(
        db=db_session, workspace_id=UUID(seed_workspace()), goal="g", created_by="user_test",
        plan={"tasks": [{"title": "t" * 900, "verification_criteria": [SENTENCE]}]})
    step = db_session.query(OrchestrationTask).filter(OrchestrationTask.run_id == run.id).one()
    assert step.verification_criteria == [{"type": IN_WORDS, "value": SENTENCE}]
    assert len(step.title) == MAX_TITLE_CHARS


def test_the_judge_reads_the_sentence_and_the_fixed_checks_leave_it():
    criteria = as_criteria([SENTENCE])
    assert DeterministicChecker().check("Anything at all.", criteria).passed
    prompt = _build_judge_prompt(task_title="t", task_description="d", output="o", verification_criteria=criteria,
                                 deterministic_result=DeterministicResult(passed=True))
    assert SENTENCE in prompt


def test_a_step_stored_with_a_sentence_still_gets_its_prompt():
    task = NS(title="Compare", description="Do it.", input_context={}, id="t", run_id=None, assigned_agent_id=None,
              verification_criteria=[SENTENCE, {"type": "required_sections", "value": ["Findings"]}])
    prompt = MissionDispatcher.build_task_prompt(task)
    assert "- Findings" in prompt


@pytest.mark.parametrize("heading", ["# Findings", "### findings", "###### Findings  "])
@pytest.mark.parametrize("asked", ["Findings", "## Findings"])
def test_a_required_heading_is_found_at_any_level(heading, asked):
    criteria = [{"type": "required_sections", "value": [asked]}]
    assert DeterministicChecker().check(f"Intro\n\n{heading}\n\nText.", criteria).passed


def test_a_heading_that_is_not_there_is_still_missing():
    result = DeterministicChecker().check("Intro only.", [{"type": "required_sections", "value": ["Findings", 7]}])
    assert not result.passed and "Findings, 7" in result.failures[0].description


def _redo(**context):
    return NS(title="Compare", description="Compare the three suppliers on price.", input_context={
        "previous_output": "The old answer.", "verification_feedback": {
            "reasoning": "No prices.", "attempt": 1, "failures": ["min_length"]}, **context})


def test_a_redo_is_given_its_brief_again():
    prompt = "\n".join(revision_parts(_redo()))
    for said in ("# Revision Request: Compare", "Compare the three suppliers on price.", "No prices.",
                 "Failed checks: min_length", "The old answer.", "previous output (attempt 1)"):
        assert said in prompt
    assert revision_parts(NS(title="t", description="d", input_context=None)) is None


def test_a_redone_summary_is_told_to_keep_what_was_good():
    prompt = "\n".join(revision_parts(_redo(), what="synthesis", keep=" while preserving everything that was good"))
    assert "previous synthesis (attempt 1)" in prompt
    assert "address the feedback while preserving everything that was good." in prompt
