"""PRD-298 US-103, US-107, US-108 — a review's request_changes sends the work back.

A review step with a gate ends its answer with a verdict. request_changes sends
the run back to the ``send_back_to`` step, whose prompt then ends with the
review's feedback and the round, and every step after it runs again up to the
review. approve lets the run go on. Each run of a step is one result in
``step_results``, in the order they ran: the review's result carries ``review``,
a redone step's carries ``review_round``.

These run the real step loop, faking only the edges
(tests/helpers_prd298_review_gate.py).
"""
from __future__ import annotations

from tests.helpers_prd298_review_gate import (
    BUILD, PUBLISH, REVIEW, TEST, build_then_review, gate, run_gated, said, step, verdict)

FIX = "Add the missing test for the empty basket."
SENT_BACK = "## The review sent this work back"
ASKS_A_VERDICT = "## Your verdict"
PREVIOUS = "### Your previous answer"
REVIEWED_BEFORE = "## You reviewed this work before"


def test_request_changes_once_then_approve_runs_build_and_review_twice_and_completes(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again, with the test."),
        said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW]
    assert run.execution.status == "completed" and run.card.status == "done"
    assert [r["order"] for r in run.execution.step_results] == [1, 2, 1, 2]
    assert all(r["status"] == "completed" for r in run.execution.step_results)


def test_the_redone_steps_prompt_carries_the_feedback_and_the_round(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(max_loops=3), outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve"))])

    redo = run.prompts[2]
    assert redo.startswith(BUILD)
    assert f"{SENT_BACK} (round 1 of at most 3)" in redo and f"{FIX}\n\n{PREVIOUS}" in redo
    assert SENT_BACK not in run.prompts[0] and FIX not in run.prompts[0]
    assert SENT_BACK not in run.prompts[1] and SENT_BACK not in run.prompts[3]


def test_only_the_review_step_is_asked_for_a_verdict(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve"))])

    assert [ASKS_A_VERDICT in prompt for prompt in run.prompts] == [False, True, False, True]
    assert '{"verdict": "request_changes", "feedback": "What must change, point by point."}' in run.prompts[1]
    assert "send it back to step 1 to be redone, at most 2 times" in run.prompts[1]


def test_the_record_has_the_review_and_the_redone_steps_round(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve"))])

    first, review, redo, approved = run.execution.step_results
    assert "review" not in first and "review_round" not in first and "review_round" not in review
    assert review["review"] == {"verdict": "request_changes", "feedback": FIX, "round": 1, "max_loops": 2,
                                "sent_back_to": 1, "outcome": "sent_back"}
    assert redo["review_round"] == 1 and "review" not in redo
    assert approved["review_round"] == 1
    assert approved["review"] == {"verdict": "approve", "feedback": "I reviewed the work.", "round": 2,
                                  "max_loops": 2, "sent_back_to": None, "outcome": "continued"}


def test_the_steps_between_run_again_before_the_review(monkeypatch):
    steps = [step(1, BUILD), step(2, TEST), step(3, REVIEW, review_gate=gate(1))]
    run = run_gated(monkeypatch, steps=steps, outcomes=[
        said("Built it."), said("12 passed."), said(verdict("request_changes", FIX)),
        said("Built it again."), said("13 passed."), said(verdict("approve"))])

    assert run.templates == [BUILD, TEST, REVIEW, BUILD, TEST, REVIEW]
    assert [r.get("review_round") for r in run.execution.step_results] == [None, None, None, 1, 1, 1]
    assert SENT_BACK in run.prompts[3] and SENT_BACK not in run.prompts[4]
    assert run.execution.status == "completed"


def test_a_gate_on_the_last_step_ends_the_run_when_it_approves(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[said("Built it."), said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW]
    assert run.execution.status == "completed" and run.card.status == "done"
    assert run.execution.step_results[1]["review"]["outcome"] == "continued"


def test_after_an_approve_the_run_goes_on_to_the_next_step(monkeypatch):
    steps = [step(1, BUILD), step(2, REVIEW, review_gate=gate(1)), step(3, PUBLISH)]
    run = run_gated(monkeypatch, steps=steps, outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve")),
        said("Published.")])

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW, PUBLISH]
    assert run.execution.status == "completed"
    assert "review_round" not in run.execution.step_results[4]


def test_two_gates_each_count_their_own_rounds(monkeypatch):
    """Review A (max 1) sends back once and approves; review B (max 1) then may still send back once."""
    polish, review_b = "Polish the copy.", "Review the copy."
    steps = [step(1, BUILD), step(2, REVIEW, review_gate=gate(1, 1)),
             step(3, polish), step(4, review_b, review_gate=gate(3, 1))]
    run = run_gated(monkeypatch, steps=steps, outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve")),
        said("Polished."), said(verdict("request_changes", "Shorter headline.")), said("Polished again."),
        said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW, polish, review_b, polish, review_b]
    assert run.execution.status == "completed" and run.questions == []
    reviews = [r["review"] for r in run.execution.step_results if "review" in r]
    assert [(r["outcome"], r["round"]) for r in reviews] == [
        ("sent_back", 1), ("continued", 2), ("sent_back", 1), ("continued", 2)]
    assert "Shorter headline." in run.prompts[6] and FIX not in run.prompts[6]


def test_the_redone_step_is_given_its_own_previous_answer(monkeypatch):
    draft = "Paragraph 1: the plan. Paragraph 2: the costs, which leave out delivery."
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said(draft), said(verdict("request_changes", "Fix paragraph 2.")), said("Fixed."), said(verdict("approve"))])

    assert run.prompts[2].endswith(f"{PREVIOUS}\n{draft}")
    assert PREVIOUS not in run.prompts[0] and PREVIOUS not in run.prompts[1]


def test_a_long_previous_answer_is_cut(monkeypatch):
    from core.playbook_review_gate import PREVIOUS_ANSWER_MAX_CHARS

    long_draft = "x" * (PREVIOUS_ANSWER_MAX_CHARS + 50)
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said(long_draft), said(verdict("request_changes", FIX)), said("Fixed."), said(verdict("approve"))])

    assert run.prompts[2].endswith(f"[Cut at {PREVIOUS_ANSWER_MAX_CHARS:,} characters.]")
    assert long_draft not in run.prompts[2]


def test_a_review_that_sent_the_work_back_is_told_what_it_asked_for(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(verdict("request_changes", FIX)), said("Built it again."), said(verdict("approve"))])

    second_review = run.prompts[3]
    assert f"{REVIEWED_BEFORE}\nThis is review 2 of this work at this step." in second_review
    assert f"Last time you asked for these changes:\n\n{FIX}\n\nCheck that they were made" in second_review
    assert second_review.index(REVIEWED_BEFORE) < second_review.index(ASKS_A_VERDICT)
    assert REVIEWED_BEFORE not in run.prompts[1]            # a first review


def test_a_review_whose_last_verdict_was_approve_is_not_told_it_reviewed_before(monkeypatch):
    """Review A approves; review B sends the work back to before A, so A reviews again after its approve."""
    review_b = "Review the release."
    steps = [step(1, BUILD), step(2, REVIEW, review_gate=gate(1)), step(3, review_b, review_gate=gate(1))]
    run = run_gated(monkeypatch, steps=steps, outcomes=[
        said("Built it."), said(verdict("approve")), said(verdict("request_changes", FIX)),
        said("Built it again."), said(verdict("approve")), said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW, review_b, BUILD, REVIEW, review_b]
    assert REVIEWED_BEFORE not in run.prompts[4]            # review A: its last verdict was approve
    assert REVIEWED_BEFORE in run.prompts[5]                # review B: its last review sent the work back
