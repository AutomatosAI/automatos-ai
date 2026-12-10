"""PRD-298 §4.7 — the readers of a run's ``step_results`` read a looped run once per step.

A review gate that sends the work back runs steps again, and each run of a step
is one result in ``step_results``. A reader that counts steps, numbers them by
their place or shows one result per step takes each step's latest result
(``core.playbook_review_gate.latest_per_step``); a run where no step repeated
reads exactly as before, a Playbook whose steps share an order included.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

SENT_BACK = {"verdict": "request_changes", "feedback": "Fix.", "round": 1, "max_loops": 2, "sent_back_to": 1,
             "outcome": "sent_back"}
APPROVED = {"verdict": "approve", "feedback": "Fine.", "round": 2, "max_loops": 2, "sent_back_to": None,
            "outcome": "continued"}


def _ran(order, agent, preview, **extra):
    return {"order": order, "agent_name": agent, "status": "completed", "output": preview, "output_preview": preview,
            "duration_ms": 10 + order, "retries": 0, **extra}


# A 2-step Playbook (build, then a review) whose review sent the work back once.
LOOPED = [_ran(1, "BUILDER", "v1"), _ran(2, "REVIEWER", "rc", review=SENT_BACK),
          _ran(1, "BUILDER", "v2", review_round=1), _ran(2, "REVIEWER", "ok", review_round=1, review=APPROVED)]
# No step repeated, two steps share an order: read as it always was.
SHARED_ORDER = [_ran(1, "A", "first"), _ran(1, "B", "second")]


# ── the result a reader shows for a step ─────────────────────────────────────

def test_a_looped_step_shows_its_latest_run_and_a_shared_order_still_its_first():
    from core.playbook_review_gate import result_shown

    assert result_shown(LOOPED, lambda order: order == 1)["output_preview"] == "v2"
    assert result_shown(SHARED_ORDER, lambda order: order == 1)["output_preview"] == "first"
    assert result_shown(LOOPED, lambda order: order == 3) is None


def test_autos_step_output_reads_the_same_result():
    from modules.tools.discovery.playbook_run_results import step_output

    assert step_output(LOOPED, 1)["output_preview"] == "v2"
    assert step_output(SHARED_ORDER, 1)["output_preview"] == "first"


# ── the Playbook report ─────────────────────────────────────────────────────

def _steps_section(step_results, per_step):
    from services.playbook_report import playbook_report_content

    content = playbook_report_content("Build and review", "exec-298", True, {}, step_results, per_step, None)
    return content.split("- Steps: ", 1)[1]


def test_a_looped_run_has_one_line_per_step_with_its_runs_tokens():
    assert _steps_section(LOOPED, {1: 300, 2: 200}) == (
        "2 (4 step runs)\n\n## Steps\n"
        "- **Step 1: BUILDER** — completed · 300 tokens across its 2 runs · 11 ms\n"
        "- **Step 2: REVIEWER** — completed · 200 tokens across its 2 runs · 12 ms")


def test_a_run_with_no_repeats_reports_as_before_even_with_a_shared_order():
    assert _steps_section(SHARED_ORDER, {1: 50}) == (
        "2\n\n## Steps\n"
        "- **Step 1: A** — completed · 50 tokens · 11 ms\n"
        "- **Step 1: B** — completed · 50 tokens · 11 ms")


def test_the_report_summary_counts_steps_not_runs():
    from services.playbook_report import _summary

    assert _summary({}, LOOPED) == "2 steps · cost not recorded · 0 ms · v1"
    assert _summary({}, SHARED_ORDER) == "2 steps · cost not recorded · 0 ms · first"


# ── the quality, memory and learning services ───────────────────────────────

def test_completeness_of_a_looped_run_is_never_above_one():
    from core.services.playbook_quality_service import PlaybookQualityService

    execution = NS(step_results=LOOPED, status="completed")
    score = PlaybookQualityService(db=MagicMock())._assess_completeness(execution, NS(steps=[{}, {}]))

    assert score == pytest.approx(1.0)        # 1.8 when each run counted as a step


class _Rows:
    def __init__(self, row):
        self._row = row

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._row


def test_the_remembered_fact_counts_the_playbooks_steps():
    from core.models.core import RecipeExecution
    from core.services.playbook_memory_service import PlaybookMemoryService

    execution = NS(execution_id="exec-298", recipe_id=298, workspace_id="ws-298", status="completed",
                   error_message=None, step_results=LOOPED)
    playbook = NS(id=298, template_id="tpl-298", steps=[{"agent_id": 7}, {"agent_id": 8}])
    service = PlaybookMemoryService.__new__(PlaybookMemoryService)
    service.db = NS(query=lambda model: _Rows(execution if model is RecipeExecution else playbook))
    written = []

    async def _write(records, **kwargs):
        written.extend(records)
        return {"stored_memories": len(records)}

    service.write_records = _write
    asyncio.run(service.store_execution_memory("exec-298"))

    assert "Out of 2 steps, 2 completed and 0 failed" in written[0]["fact"]


def test_a_failed_redo_is_named_by_its_step_not_its_run():
    from core.services.playbook_learning_service import PlaybookLearningService

    failed_redo = {**_ran(1, "BUILDER", ""), "status": "failed", "error": "boom", "review_round": 1}
    execution = NS(status="failed", error_message="boom", current_step=1, current_stage=None, recipe_id=298,
                   input_data={},
                   step_results=[_ran(1, "BUILDER", "v1"), _ran(2, "REVIEWER", "rc", review=SENT_BACK), failed_redo])
    patterns = PlaybookLearningService(db=MagicMock())._extract_patterns(execution)

    assert [p["description"] for p in patterns if p["type"] == "step_failure"] == ["Step 1 failed: boom"]


def test_the_performance_metrics_count_steps_not_runs():
    from core.services.playbook_learning_service import PlaybookLearningService

    metrics = PlaybookLearningService(db=MagicMock())._calculate_performance_metrics(
        NS(step_results=LOOPED, started_at=None, completed_at=None))

    assert (metrics["total_steps"], metrics["successful_steps"], metrics["success_rate"]) == (2, 2, 1.0)


# ── the run verdict's step record ───────────────────────────────────────────

def test_the_judge_sees_a_send_back_not_a_duplicate_step():
    from modules.coordination.run_verdict import RunVerdictService

    execution = NS(execution_id="exec-298", workspace_id="ws-298", status="completed", output_data={},
                   step_results=LOOPED, error_message=None, input_data={})
    bundle = RunVerdictService._collect_playbook(NS(query=lambda *a: _Rows(execution)), NS(target_id="exec-298"))

    assert '"review": {"verdict": "request_changes", "outcome": "sent_back"}' in bundle.text
    assert '"review": {"verdict": "approve", "outcome": "continued"}, "review_round": 1' in bundle.text
    assert bundle.text.count('"review_round": 1') == 2
