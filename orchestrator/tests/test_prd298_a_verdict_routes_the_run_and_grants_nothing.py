"""PRD-298 US-106, US-109 — a verdict routes the run and nothing else.

An approve changes no approval, grant, card state or review path: the run's card
ends where the same run with no gate leaves it. A reviewer's findings read like
requests ("please provide…"), so on a review step with a readable verdict the
owner-question wording checks are not applied and the verdict routes the run; a
review step that calls the ask tool still stops for the owner.
"""
from __future__ import annotations

import json

from tests.helpers_prd298_review_gate import BUILD, REVIEW, build_then_review, run_gated, said, step, verdict

# Its last line asks for something, as F140's wording check reads an answer.
WORDED_AS_A_REQUEST = ("Two problems block this change.\n"
                       + json.dumps({"verdict": "request_changes",
                                     "feedback": "Please provide the missing test and confirm the import path."}))


def test_an_approve_leaves_the_card_where_a_run_with_no_gate_leaves_it(monkeypatch):
    outcomes = [said("Built it."), said(verdict("approve"))]
    gated = run_gated(monkeypatch, steps=build_then_review(), outcomes=list(outcomes))
    plain = run_gated(monkeypatch, steps=[step(1, BUILD), step(2, REVIEW)], outcomes=list(outcomes))

    def card(run):
        return {k: v for k, v in vars(run.card).items() if k != "completed_at"}   # the clock's own time

    assert gated.execution.step_results[1]["review"]["verdict"] == "approve"   # the gate ran
    assert card(gated) == card(plain) and gated.card.status == "done"
    assert gated.execution.status == plain.execution.status == "completed"
    assert gated.execution.output_data == plain.execution.output_data
    assert gated.questions == plain.questions == []
    assert gated.progress == plain.progress
    without_review = [{k: v for k, v in r.items() if k != "review"} for r in gated.execution.step_results]
    assert [{k: v for k, v in r.items() if k not in ("started_at", "completed_at")} for r in without_review] == [
        {k: v for k, v in r.items() if k not in ("started_at", "completed_at")} for r in plain.execution.step_results]


def test_findings_worded_as_a_request_are_routed_by_the_verdict(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(WORDED_AS_A_REQUEST), said("Built it again."), said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW]
    assert run.questions == [] and run.execution.status == "completed"
    assert "Please provide the missing test" in run.prompts[2]


def test_a_review_step_that_calls_the_ask_tool_still_stops_for_the_owner(monkeypatch):
    asked = {"question": "Which branch should I review?", "options": None}
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built it."), said(verdict("request_changes", "Fix it."), owner_ask=asked), said("Built it again.")])

    assert run.templates == [BUILD, REVIEW] and "## Your verdict" in run.prompts[1]   # a review step
    assert run.execution.error_message == "Needs you: Which branch should I review?"
    assert run.questions[0]["details"]["playbook_ask"]["question"] == "Which branch should I review?"
    assert run.execution.step_results[-1]["status"] == "failed"   # F140's stop, as before
