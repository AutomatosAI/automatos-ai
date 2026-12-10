"""PRD-298 US-113 and §4.7 — a run that loops is counted by each step it ran.

The dollar ceiling sums every result in ``step_results``, so a repeated step is
paid for, and its estimate of the next step is the average per step run, so it
stays right when steps repeat. A Playbook that loops stops at the ceiling. The
board card's progress is the step's place in the list, so it never passes the
total. Each run of a step keeps its own log.
"""
from __future__ import annotations

from types import SimpleNamespace

from api import recipe_executor as rex
from tests.helpers_prd298_review_gate import BUILD, REVIEW, build_then_review, run_gated, said, verdict

BIG = 100_000      # tokens per step: enough that the flat price makes each step cost something


def _one_step_usd():
    usd = rex._tokens_to_usd(BIG, None)
    assert usd > 0, "the flat price must make a step cost something"
    return usd


def _changes(n):
    return [said(verdict("request_changes", f"Fix {n}."), tokens=BIG)]


def test_a_looping_run_stops_at_the_dollar_ceiling(monkeypatch):
    ceiling = _one_step_usd() * 4.5        # four step runs fit; a fifth would not
    outcomes = ([said("Built v1.", tokens=BIG)] + _changes(1) + [said("Built v2.", tokens=BIG)] + _changes(2)
                + [said("Built v3.", tokens=BIG)] + _changes(3))
    run = run_gated(monkeypatch, steps=build_then_review(max_loops=5), outcomes=outcomes,
                    exec_config={"cost_ceiling": ceiling})

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW]
    assert run.execution.status == "failed" and run.card.status == "review"   # F123: the work is kept
    assert run.execution.error_message.startswith(f"Budget ceiling ${ceiling:.2f} reached after step 2 of 2 (")
    assert len(run.execution.step_results) == 4


def test_a_looped_budget_stop_names_each_step_once_and_says_the_next_did_not_run_again(monkeypatch):
    """Not "Step 1 never started" (it ran twice), nor "Steps 1, 2, 1 and 2 completed"."""
    one = _one_step_usd()
    ceiling = one * 4.5
    outcomes = ([said("Built v1.", tokens=BIG)] + _changes(1) + [said("Built v2.", tokens=BIG)] + _changes(2)
                + [said("Built v3.", tokens=BIG)])
    run = run_gated(monkeypatch, steps=build_then_review(max_loops=5), outcomes=outcomes,
                    exec_config={"cost_ceiling": ceiling})

    spent = rex._tokens_to_usd(4 * BIG, None)
    assert run.execution.error_message == (
        f"Budget ceiling ${ceiling:.2f} reached after step 2 of 2 (${spent:.4f} spent). "
        "Step 1 did not run again. Steps 1–2 completed; the last one's output is below.")
    assert run.card.result.count("- Step 1 (") == 1 and run.card.result.count("- Step 2 (") == 1


def test_the_next_step_is_estimated_at_the_average_per_step_run(monkeypatch):
    """Before the second review 3 step runs cost 3 units: the estimate is 1 (3 / 3 runs), not 3 (3 / place 1)."""
    ceiling = _one_step_usd() * 4.5
    run = run_gated(monkeypatch, steps=build_then_review(), exec_config={"cost_ceiling": ceiling}, outcomes=[
        said("Built v1.", tokens=BIG), *_changes(1), said("Built v2.", tokens=BIG),
        said(verdict("approve"), tokens=BIG)])

    assert run.templates == [BUILD, REVIEW, BUILD, REVIEW]
    assert run.execution.status == "completed"


def test_the_cards_progress_never_passes_the_total(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built v1."), *_changes(1), said("Built v2."), said(verdict("approve"))])

    assert run.progress == [(1, 2), (2, 2), (1, 2), (2, 2)]
    assert run.execution.current_step == 2


def test_each_run_of_a_step_keeps_its_own_log(monkeypatch):
    run = run_gated(monkeypatch, steps=build_then_review(), outcomes=[
        said("Built v1."), *_changes(1), said("Built v2."), said(verdict("approve"))])

    assert run.logs == [(1, 1), (2, 1), (1, 2), (2, 2)]


def test_a_steps_second_run_is_stored_under_its_own_name(monkeypatch):
    import config as config_module
    import core.storage as storage

    stored = []
    monkeypatch.setattr(config_module.config, "RECIPE_LOG_S3_BUCKET", "logs")
    monkeypatch.setattr(storage, "ensure_bucket", lambda bucket: None)
    s3 = SimpleNamespace(put_object=lambda **kw: stored.append(kw["Key"]))
    monkeypatch.setattr(storage, "get_s3_client", lambda: s3)

    first = rex._upload_step_log_to_s3("ws-1", "exec-298", 2, {})
    second = rex._upload_step_log_to_s3("ws-1", "exec-298", 2, {}, run=2)

    assert stored == ["workspaces/ws-1/logs/executions/exec-298/step_2.json",
                      "workspaces/ws-1/logs/executions/exec-298/step_2_run_2.json"]
    assert (first, second) == ("s3://logs/" + stored[0], "s3://logs/" + stored[1])
