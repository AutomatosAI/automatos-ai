"""PRD-298 US-104, US-105 — the review loop is bounded, then a person decides.

A gate sends the work back at most ``max_loops`` times. When the review still
asks for changes after that, says escalate, or gives no verdict that can be
read, the run stops the way a step's own question stops it (F140): failed with
"Needs you: …", its card blocked, the question in the owner's Questions with the
review's last feedback. The review step itself completed; the run stopped. A run
that may not ask the owner fails with the same text.
"""
from __future__ import annotations

import pytest

from api import recipe_executor as rex
from tests.helpers_prd298_review_gate import BUILD, REVIEW, build_then_review, run_gated, said, verdict

RERUN = "\n\nAnswering runs the whole playbook again from step 1."


def test_the_loop_stops_after_max_loops_and_asks_the_owner_with_the_last_feedback(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(max_loops=2), outcomes=[
        said("Built v1."), said(verdict("request_changes", "Fix one.")),
        said("Built v2."), said(verdict("request_changes", "Fix two.")),
        said("Built v3."), said(verdict("request_changes", "Fix three.")),
        said("Built v4."), said(verdict("approve"))])          # never reached: no fourth round

    assert run.templates == [BUILD, REVIEW] * 3
    question = ("The review at step 2 sent the work back 2 times, the most it may, and still asks for changes. "
                "Tell the run how to go on.\n\nThe review said: Fix three.")
    assert (run.execution.status, run.execution.error_message) == ("failed", f"Needs you: {question}")
    assert run.card.status == "blocked"
    (asked,) = run.questions
    assert asked["question"] == question + RERUN
    assert asked["details"]["playbook_ask"]["step"] == 2
    last = run.execution.step_results[-1]
    assert len(run.execution.step_results) == 6
    assert last["status"] == "completed"                      # the review ran; the run stopped
    assert last["review"]["outcome"] == "asked_owner" and last["review"]["round"] == 3


def test_one_round_allowed_is_said_as_once(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(max_loops=1), outcomes=[
        said("Built v1."), said(verdict("request_changes", "Fix one.")),
        said("Built v2."), said(verdict("request_changes", "Fix two."))])

    assert len(run.calls) == 4
    assert run.questions[0]["question"].startswith("The review at step 2 sent the work back once, the most it may")


@pytest.mark.parametrize("answer, said_first", [
    (verdict("escalate", "This changes the refund policy; a person must decide."),
     "The review at step 2 asked for a person to decide. Tell the run how to go on.\n\nThe review said: "
     "This changes the refund policy; a person must decide."),
    ("The change looks fine to me.",
     "The review at step 2 gave no verdict that could be read (approve, request_changes or escalate), so nothing "
     "was assumed. Tell the run how to go on.\n\nThe review said: The change looks fine to me."),
])
def test_escalate_or_an_unreadable_verdict_stops_on_the_first_review(monkeypatch, answer, said_first):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built v1."), said(answer), said("Built v2."), said(verdict("approve"))])

    assert run.templates == [BUILD, REVIEW]                   # neither carries on
    assert run.execution.error_message == f"Needs you: {said_first}"
    assert run.card.status == "blocked"
    assert run.questions[0]["question"] == said_first + RERUN


def test_a_run_that_may_not_ask_the_owner_fails_with_the_same_text(monkeypatch):
    """A run a website visitor started never reaches the owner's Questions (F155)."""
    import core.security.surface as surface

    failures = []

    async def _fail(db, execution_id, error_message, step_results=None, review_card=None):
        failures.append(error_message)

    monkeypatch.setattr(surface, "widget_turn", lambda: True)
    monkeypatch.setattr(rex, "_fail_execution", _fail)
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built v1."), said(verdict("escalate", "A person must decide."))])

    assert run.questions == []
    assert failures == ["Needs you: The review at step 2 asked for a person to decide. Tell the run how to go on."
                        "\n\nThe review said: A person must decide."]
