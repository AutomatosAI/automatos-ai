"""PRD-298 US-111 — a Playbook with no gate runs exactly as before.

The step loop now walks the steps through a cursor a gate can send back. With no
gate it must give the same ``step_results`` (the same keys, in the same order,
with the same values), the same board-card progress and the same ending, and
every step's prompt must be the step's own text with nothing added. This pins
today's record so a change to the gate cannot alter a run that has none.
"""
from __future__ import annotations

from tests.helpers_prd298_review_gate import BUILD, PUBLISH, REVIEW, TOKENS, run_gated, said, step

# The compact result's keys, in order, as _build_compact_step_result wrote them before PRD-298.
KEYS = ["step_id", "order", "agent_id", "agent_name", "prompt_template", "status", "duration_ms", "tokens_used",
        "tool_calls_summary", "output_preview", "error", "retries", "started_at", "completed_at", "log_url"]
LOG = "https://logs.example/exec-120/step-{}"


def _expected(order, prompt, output):
    return {"step_id": f"s{order}", "order": order, "agent_id": 7, "agent_name": "BUILDER", "prompt_template": prompt,
            "status": "completed", "duration_ms": 5000, "tokens_used": TOKENS, "tool_calls_summary": [],
            "output_preview": output, "error": None, "retries": 0, "log_url": LOG.format(order)}


def test_three_steps_with_no_gate_give_the_same_record_progress_and_ending(monkeypatch):
    steps = [step(1, BUILD), step(2, REVIEW), step(3, PUBLISH)]
    run = run_gated(monkeypatch, steps=steps, outcomes=[said("Built it."), said("Looks right."), said("Published.")])

    results = run.execution.step_results
    assert [list(r) for r in results] == [KEYS] * 3
    assert [{k: v for k, v in r.items() if k not in ("started_at", "completed_at")} for r in results] == [
        _expected(1, BUILD, "Built it."), _expected(2, REVIEW, "Looks right."), _expected(3, PUBLISH, "Published.")]
    assert run.progress == [(1, 3), (2, 3), (3, 3)]
    assert run.prompts == [BUILD, REVIEW, PUBLISH]
    assert run.templates == [BUILD, REVIEW, PUBLISH]
    assert (run.execution.status, run.execution.current_step) == ("completed", 3)
    assert run.execution.output_data == {"final_output": "Published.", "total_duration_ms": 15000,
                                         "total_tokens": 3 * TOKENS, "steps_completed": 3}
    assert (run.card.status, run.card.result) == ("done", "Published.")
