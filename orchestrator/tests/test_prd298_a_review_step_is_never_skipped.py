"""PRD-298 US-110 — a review step that fails ends the run, whatever error_handling it stores.

``error_handling: skip`` on a review step would let a run walk past a review that
never ran. It is refused on save (test_prd298_a_review_gate_is_checked_when_saved),
and the run treats a review step as ``stop`` whatever is stored.
"""
from __future__ import annotations

from tests.helpers_prd298_review_gate import BUILD, PUBLISH, REVIEW, gate, run_gated, said, step


def test_a_failed_review_step_stored_as_skip_ends_the_run(monkeypatch):
    steps = [step(1, BUILD), step(2, REVIEW, review_gate=gate(1), error_handling="skip"), step(3, PUBLISH)]
    run = run_gated(monkeypatch, steps=steps, outcomes=[
        said("Built it."), {"status": "error", "error": "the model refused"}, said("Published.")])

    assert run.templates == [BUILD, REVIEW]                   # never published past the review
    assert run.execution.status == "failed" and run.card.status == "failed"
    assert "Step 2 failed" in run.execution.error_message
    assert run.execution.step_results[-1]["status"] == "failed"


def test_a_step_without_a_gate_still_skips_as_it_says(monkeypatch):
    steps = [step(1, BUILD, error_handling="skip"), step(2, PUBLISH)]
    run = run_gated(monkeypatch, steps=steps, outcomes=[{"status": "error", "error": "no access"}, said("Published.")])

    assert run.templates == [BUILD, PUBLISH] and run.execution.status == "completed"
